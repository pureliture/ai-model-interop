"""Provider-neutral LiteLLM HTTP transport harness.

요청별 client 생성/종료, 비용 admission, 인증 헤더 정리, streaming usage 관찰을
LiteLLM endpoint implementation 밖으로 분리한다.
"""

from __future__ import annotations

import codecs
import copy
import json
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import suppress
from typing import Any

import httpx
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
    NormalizedUsage,
)
from openai_compatible_bridge.core.metered_http import _StreamUsage

AUTH_HEADER_NAMES = frozenset({"authorization", "x-api-key", "x-goog-api-key"})
OBSERVATION_BUFFER_LIMIT = 16 * 1024 * 1024


def strip_headers(headers: Any, names: Iterable[str] = AUTH_HEADER_NAMES) -> None:
    """대소문자 무시로 wire headers에서 지정한 인증 헤더를 제거한다."""
    targets = {str(name).lower() for name in names}
    if not targets:
        return
    for key in list(headers.keys()):
        if str(key).lower() not in targets:
            continue
        try:
            del headers[key]
        except (KeyError, TypeError):
            with suppress(AttributeError, KeyError, TypeError):
                headers.pop(key, None)


async def before_metered_attempt(accounting: Any, provider: str) -> Any:
    before_attempt = getattr(accounting, "before_attempt", None)
    if before_attempt is None:
        return None
    return await before_attempt(provider)


class _ObservedStreamingResponse:
    """httpx.Response proxy that observes SSE bytes while passing them through unchanged."""

    def __init__(
        self,
        response: httpx.Response,
        record_usage: Callable[[NormalizedUsage | None], None],
        *,
        endpoint: str,
        provider: str | None,
        terminal_event_types: Iterable[str] = ("response.completed", "response.incomplete", "response.failed"),
        observation_buffer_limit: int = OBSERVATION_BUFFER_LIMIT,
    ) -> None:
        self._response = response
        self._observer = _StreamUsage(endpoint, provider)
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._line_buffer = ""
        self._exhausted = False
        self._failed = False
        self._observation_failed = False
        self._recorded = False
        self._record_usage = record_usage
        self._event_data: list[str] = []
        self._event_bytes = 0
        self._terminal_event_types = frozenset(terminal_event_types)
        self._observation_buffer_limit = observation_buffer_limit
        self.terminal_response: dict[str, Any] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)

    def _fail_observation(self) -> None:
        self._observation_failed = True
        self._observer._discard()
        self._line_buffer = ""
        self._event_data.clear()
        self._event_bytes = 0

    def _finish_sse_event(self) -> None:
        if self._observation_failed or not self._event_data:
            return
        data = "\n".join(self._event_data)
        self._event_data.clear()
        self._event_bytes = 0
        try:
            payload = json.loads(data)
        except (ValueError, TypeError, RecursionError):
            return
        if not isinstance(payload, dict) or payload.get("type") not in self._terminal_event_types:
            return
        response = payload.get("response")
        if isinstance(response, dict):
            self.terminal_response = copy.deepcopy(response)

    def _feed_observation_line(self, line: str) -> None:
        if self._observation_failed:
            return
        self._observer.feed_line(line)
        if not line:
            self._finish_sse_event()
        elif line.startswith("data:"):
            data = line[5:].removeprefix(" ")
            size = len(data.encode("utf-8")) + 1
            if self._event_bytes + size <= self._observation_buffer_limit:
                self._event_data.append(data)
                self._event_bytes += size
            else:
                self._fail_observation()

    def _finish_observation(self, *, final: bool = False) -> None:
        if self._observation_failed:
            return
        try:
            if final:
                self._line_buffer += self._decoder.decode(b"", final=True)
            while "\n" in self._line_buffer:
                line, self._line_buffer = self._line_buffer.split("\n", 1)
                self._feed_observation_line(line.rstrip("\r"))
                if self._observation_failed:
                    return
            if len(self._line_buffer.encode("utf-8")) > self._observation_buffer_limit:
                self._fail_observation()
                return
            if final and self._line_buffer:
                self._feed_observation_line(self._line_buffer.rstrip("\r"))
                self._line_buffer = ""
            if final and not self._observation_failed:
                self._observer.finish()
                self._finish_sse_event()
        except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
            self._fail_observation()

    def _record_once(self) -> None:
        if self._recorded:
            return
        self._recorded = True
        usage = None
        if self._response.status_code < 400:
            terminal_usage_valid = self.terminal_response is not None and self._observer.usage is not None
            if terminal_usage_valid:
                usage = self._observer.usage
            elif not self._failed and not self._observation_failed and (self._exhausted or self._observer.done):
                usage = self._observer.usage
        self._record_usage(usage)

    async def aiter_bytes(self, chunk_size: int | None = None) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._response.aiter_bytes(chunk_size=chunk_size):
                if not self._observation_failed:
                    try:
                        self._line_buffer += self._decoder.decode(chunk)
                        self._finish_observation()
                    except UnicodeDecodeError:
                        self._fail_observation()
                yield chunk
            self._finish_observation(final=True)
            self._exhausted = True
        except GeneratorExit:
            if not self._observer.done:
                self._failed = True
            raise
        except BaseException:
            self._failed = True
            raise
        finally:
            self._record_once()

    async def aclose(self) -> None:
        try:
            self._record_once()
        finally:
            if not getattr(self._response, "is_closed", False):
                await self._response.aclose()


class UpstreamStreamProvenance:
    """Raw upstream SSE evidence observed at the transport byte-stream level.

    LiteLLM's protocol transformations fabricate response skeleton events (e.g.
    `message_start`, `response.created`) when a stream opens — before or without
    any upstream byte — so transformed events alone cannot prove upstream
    acceptance. This tracker watches the actual upstream response bytes. Only a
    complete SSE event whose data is a *protocol-shaped* payload (Anthropic or
    Responses event types, or an OpenAI chat-completion chunk shape) is positive
    evidence; empty/whitespace/non-JSON/non-dict data, keep-alive pings, and
    unknown types stay inconclusive, and error-named or error-shaped events are
    negative evidence. Dynamic-model observation on transformed paths must consult
    this before committing, so empty, garbage, or error-only upstreams never
    observe a model.

    Bytes are fed either incrementally (live streaming responses, through
    `_ProvenanceByteStream`) or in one shot (buffered responses whose content is
    already materialized, e.g. mock transports) — both end up in `feed_bytes`.
    Line endings are normalized (CRLF/bare CR → LF) exactly like the observation
    gate: CR emits immediately and a split CRLF drops the LF at the next chunk's
    head. The line buffer and per-event data accumulation are bounded at 64 KiB
    of UTF-8 bytes; overflow latches fail-closed (provenance can never validate
    afterwards) while the underlying bytes still pass through untouched.
    """

    _ERROR_EVENT_NAMES = frozenset({"error", "response.failed", "response.error"})
    _ANTHROPIC_VALID_EVENTS = frozenset({
        "message_start", "content_block_start", "content_block_delta",
        "content_block_stop", "message_delta", "message_stop",
    })
    _RESPONSES_VALID_EVENTS = frozenset({
        "response.created", "response.in_progress", "response.output_item.added",
        "response.content_part.added", "response.output_text.delta", "response.output_text.done",
        "response.completed", "response.incomplete",
    })
    BUFFER_LIMIT = 64 * 1024

    def __init__(self) -> None:
        self.saw_valid_event = False
        self.saw_error_event = False
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._line_buffer = ""
        self._line_buffer_bytes = 0
        self._event_name: str | None = None
        self._event_data: list[str] = []
        self._event_data_bytes = 0
        self._crlf_pending_lf = False
        self._overflowed = False

    def feed_bytes(self, chunk: bytes, *, final: bool = False) -> None:
        if self._overflowed:
            return
        try:
            text = self._decoder.decode(chunk) if chunk else ""
            if final:
                text += self._decoder.decode(b"", final=True)
        except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
            return
        if self._crlf_pending_lf and text:
            if text.startswith("\n"):
                text = text[1:]
            self._crlf_pending_lf = False
        if text.endswith("\r"):
            self._crlf_pending_lf = True
        if text:
            segment = text.replace("\r\n", "\n").replace("\r", "\n")
            self._line_buffer += segment
            self._line_buffer_bytes += len(segment.encode("utf-8"))
        try:
            while "\n" in self._line_buffer:
                line, self._line_buffer = self._line_buffer.split("\n", 1)
                self._line_buffer_bytes -= len(line.encode("utf-8")) + 1
                self._feed_line(line)
                if self._overflowed:
                    return
            if final and self._line_buffer:
                line, self._line_buffer = self._line_buffer, ""
                self._line_buffer_bytes = 0
                self._feed_line(line)
            pending_bytes = len(self._decoder.getstate()[0])
            if self._line_buffer_bytes + pending_bytes > self.BUFFER_LIMIT:
                self._overflow()
        except (UnicodeDecodeError, ValueError, TypeError, RecursionError):
            return

    def _overflow(self) -> None:
        # Fail-closed: unbounded input must neither grow memory nor ever validate
        # provenance. Passthrough is unaffected — this is only a mirror.
        self._overflowed = True
        self._line_buffer = ""
        self._line_buffer_bytes = 0
        self._event_name = None
        self._event_data = []
        self._event_data_bytes = 0

    def _feed_line(self, line: str) -> None:
        if self._overflowed:
            return
        if line.startswith("event:"):
            self._event_name = line[len("event:"):].strip() or None
        elif line.startswith("data:"):
            data = line[len("data:"):].strip()
            separator_size = 1 if self._event_data else 0
            data_size = separator_size + len(data.encode("utf-8"))
            if self._event_data_bytes + data_size > self.BUFFER_LIMIT:
                self._overflow()
                return
            self._event_data.append(data)
            self._event_data_bytes += data_size
        elif line == "":
            self._complete_event()

    def _complete_event(self) -> None:
        event_name, data_lines = self._event_name, self._event_data
        self._event_name = None
        self._event_data = []
        self._event_data_bytes = 0
        if not data_lines:
            return
        if event_name in self._ERROR_EVENT_NAMES:
            self.saw_error_event = True
            return
        data = "\n".join(data_lines).strip()
        if not data or data == "[DONE]":
            return  # empty / whitespace-only / stream terminator — inconclusive
        try:
            payload = json.loads(data)
        except (ValueError, TypeError, RecursionError):
            return  # non-JSON — inconclusive
        if not isinstance(payload, dict) or not payload:
            return  # non-dict or empty object — inconclusive
        if payload.get("type") in self._ERROR_EVENT_NAMES or bool(payload.get("error")):
            self.saw_error_event = True
            return
        response = payload.get("response")
        if isinstance(response, dict) and response.get("status") in {"failed", "cancelled", "error"}:
            self.saw_error_event = True
            return
        if payload.get("status") in {"failed", "cancelled", "error"}:
            self.saw_error_event = True
            return
        # Positive evidence requires a protocol-shaped payload — never a ping,
        # an unknown type, or a shapeless object.
        event_type = payload.get("type")
        if event_type in self._ANTHROPIC_VALID_EVENTS or event_type in self._RESPONSES_VALID_EVENTS:
            self.saw_valid_event = True
            return
        if event_type is None:
            # OpenAI chat-completion chunks carry no `type` — recognize the wire shape.
            if payload.get("object") == "chat.completion.chunk":
                self.saw_valid_event = True
                return
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                self.saw_valid_event = True
                return


class _ProvenanceByteStream(httpx.AsyncByteStream):
    """Wraps a live upstream response byte stream, mirroring bytes into the
    provenance tracker while passing them through unaltered."""

    def __init__(self, inner: httpx.AsyncByteStream, provenance: UpstreamStreamProvenance) -> None:
        self._inner = inner
        self._provenance = provenance

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            self._provenance.feed_bytes(chunk)
            yield chunk
        self._provenance.feed_bytes(b"", final=True)

    async def aclose(self) -> None:
        await self._inner.aclose()


class MeteredLiteLLMHTTPHandler(AsyncHTTPHandler):
    """SDK handler whose request hook owns admission and whose response hook retains wire bytes."""

    def __init__(
        self,
        *,
        accounting: Any,
        provider: str,
        strip_header_names: Iterable[str] = (),
        inject_headers: Mapping[str, str] | None = None,
        timeout: float | httpx.Timeout | None = None,
        ssl_verify: Any = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._accounting = accounting
        self._provider = provider
        self._strip_header_names = tuple(str(name) for name in strip_header_names)
        self._inject_headers = dict(inject_headers or {})
        self._reservation = None
        self.admission_error: CostBudgetExceeded | CostConfigError | CostSubsystemUnhealthy | None = None
        self.last_response: httpx.Response | None = None
        self.upstream_provenance: UpstreamStreamProvenance | None = None
        super().__init__(
            timeout=timeout,
            ssl_verify=ssl_verify,
            follow_redirects=False,
            transport=transport,
            event_hooks={"request": [self._before_send], "response": [self._capture_response]},
        )

    async def _before_send(self, request: httpx.Request) -> None:
        self.record_usage(None)  # Holds an earlier failed wire attempt if the SDK reconnects.
        self.last_response = None
        self.upstream_provenance = None
        strip_headers(request.headers, self._strip_header_names)
        for name, value in self._inject_headers.items():
            request.headers[name] = value
        try:
            self._reservation = await before_metered_attempt(self._accounting, self._provider)
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            self.admission_error = exc
            raise

    async def _capture_response(self, response: httpx.Response) -> None:
        self.last_response = response
        content_type = response.headers.get("content-type", "").lower()
        if not content_type.startswith("text/event-stream"):
            return
        self.upstream_provenance = UpstreamStreamProvenance()
        buffered = getattr(response, "_content", None)
        if isinstance(buffered, (bytes, bytearray)) and buffered:
            # Pre-materialized bodies (mock transports, buffered reads) never flow
            # through the byte stream — parse them directly instead.
            self.upstream_provenance.feed_bytes(bytes(buffered), final=True)
        elif hasattr(response, "stream"):
            response.stream = _ProvenanceByteStream(response.stream, self.upstream_provenance)

    def record_usage(self, usage: NormalizedUsage | None) -> None:
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            with suppress(Exception):
                self._accounting.record_attempt(reservation, usage)


async def close_litellm_handler(handler: MeteredLiteLLMHTTPHandler) -> None:
    """요청별로 생성한 upstream response와 LiteLLM client를 순서대로 닫는다."""
    response = handler.last_response
    if response is not None and not getattr(response, "is_closed", False):
        with suppress(Exception):
            await response.aclose()
    with suppress(Exception):
        await handler.close()
    handler.record_usage(None)
