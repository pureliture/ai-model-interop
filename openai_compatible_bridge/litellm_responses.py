"""LiteLLM native Responses passthrough for the JetBrains OpenAI protocol path."""

from __future__ import annotations

import codecs
import copy
import json
import threading
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
    NormalizedUsage,
)
from openai_compatible_bridge.core.images import normalize_content
from openai_compatible_bridge.core.metered_http import _observe_usage, _StreamUsage
from openai_compatible_bridge.core.provider_adapter import map_http_error_for_provider
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.core.transforms import STANDARD_REASONING_EFFORTS
from openai_compatible_bridge.providers.jetbrains import (
    HTTP_TIMEOUT_SECONDS,
    _grazie_headers,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError
from openai_compatible_bridge.responses_ingress import (
    ResponsesBadRequest,
    _parse_responses_format,
)

_NATIVE_PROVIDER = "jetbrains"
_LITELLM_PROVIDER = "openai_like"
_LITELLM_DISPATCH_MODEL = "bridge-grazie-responses"
_MODEL_INFO = {"supported_endpoints": ["/v1/responses"]}

_CONTROL_FIELDS = {"model", "input", "stream", "previous_response_id"}


@dataclass
class PreparedNativeResponsesRequest:
    model: str
    stream: bool
    wire_input: Any
    transcript_input: list[dict[str, Any] | str]
    instructions: str | None
    response_format: dict[str, Any] | None
    reasoning_effort: str | None
    max_tokens: int | None
    extra_body: dict[str, Any]


def _merge_instructions(prior: str | None, current: Any) -> str | None:
    current_text = current if isinstance(current, str) and current else None
    if not prior:
        return current_text
    if not current_text or current_text == prior:
        return prior
    return f"{prior}\n\n{current_text}"


def _input_items(raw_input: Any) -> list[dict[str, Any] | str]:
    if isinstance(raw_input, str):
        return [{"type": "message", "role": "user", "content": raw_input}]
    if isinstance(raw_input, list):
        return copy.deepcopy(raw_input)
    raise ResponsesBadRequest("input must be a string or an array.", param="input")


def _native_transcript(entry: dict[str, Any], response_id: str, *, param: str) -> list[dict[str, Any] | str]:
    items = entry.get("responses_items")
    if isinstance(items, list):
        return copy.deepcopy(items)
    raise ResponsesBadRequest(
        f"Previous response '{response_id}' does not contain native passthrough state.",
        param=param,
    )


def prepare_native_responses_request(
    payload: Any,
    *,
    state_cache: ConversationStateCache | None,
) -> PreparedNativeResponsesRequest:
    """Validate Responses input minimally and expand continuation using raw wire items.

    This intentionally does not scan or validate `additional_tools`, does not build
    ToolBindingSet entries, and does not flatten namespace tools.
    """
    if not isinstance(payload, dict):
        raise ResponsesBadRequest("Request body must be a JSON object.")

    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ResponsesBadRequest("model must be a non-empty string.", param="model")
    model = model.strip()

    previous_response_id = payload.get("previous_response_id")
    prior_items: list[dict[str, Any] | str] = []
    prior_instructions: str | None = None
    if previous_response_id is not None:
        if not isinstance(previous_response_id, str) or not previous_response_id.strip():
            raise ResponsesBadRequest(
                "previous_response_id must be a non-empty string when provided.",
                param="previous_response_id",
            )
        previous_response_id = previous_response_id.strip()
        cached = state_cache.get_response(previous_response_id) if state_cache is not None else None
        if cached is None:
            raise ResponsesBadRequest(
                f"Previous response '{previous_response_id}' was not found or has expired.",
                param="previous_response_id",
            )
        prior_items = _native_transcript(cached, previous_response_id, param="previous_response_id")
        cached_instructions = cached.get("instructions")
        if isinstance(cached_instructions, str) and cached_instructions:
            prior_instructions = cached_instructions

    raw_input = payload.get("input")
    if raw_input is None:
        raise ResponsesBadRequest("input is required.", param="input")
    input_items = _input_items(raw_input)

    used_references = False
    expanded_current: list[dict[str, Any] | str] = []
    for index, item in enumerate(input_items):
        if isinstance(item, str):
            expanded_current.append(item)
            continue
        if not isinstance(item, dict):
            raise ResponsesBadRequest(f"input[{index}] must be an object or string.", param="input")
        if item.get("type") != "item_reference":
            expanded_current.append(copy.deepcopy(item))
            continue
        ref_id = item.get("id")
        if not isinstance(ref_id, str) or not ref_id.strip():
            raise ResponsesBadRequest(
                f"input[{index}] (item_reference) requires a non-empty id.",
                param="input",
            )
        resolved = state_cache.get_response(ref_id.strip()) if state_cache is not None else None
        if resolved is None:
            raise ResponsesBadRequest(
                f"input[{index}] references unknown response '{ref_id.strip()}'.",
                param="input",
            )
        used_references = True
        expanded_current.extend(_native_transcript(resolved, ref_id.strip(), param="input"))

    transcript_input = [*prior_items, *expanded_current]
    if not transcript_input:
        raise ResponsesBadRequest("input produced no messages.", param="input")
    wire_input = copy.deepcopy(raw_input) if not prior_items and not used_references else copy.deepcopy(transcript_input)

    max_tokens = payload.get("max_output_tokens")
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ResponsesBadRequest(
                "max_output_tokens must be a positive integer.",
                param="max_output_tokens",
            )

    temperature = payload.get("temperature")
    if temperature is not None and (isinstance(temperature, bool) or not isinstance(temperature, (int, float))):
        raise ResponsesBadRequest("temperature must be a number.", param="temperature")
    top_p = payload.get("top_p")
    if top_p is not None and (isinstance(top_p, bool) or not isinstance(top_p, (int, float))):
        raise ResponsesBadRequest("top_p must be a number.", param="top_p")

    reasoning_effort: str | None = None
    raw_reasoning = payload.get("reasoning")
    if raw_reasoning is not None:
        if not isinstance(raw_reasoning, dict):
            raise ResponsesBadRequest("reasoning must be an object.", param="reasoning")
        if "effort" in raw_reasoning and raw_reasoning.get("effort") is not None:
            effort = raw_reasoning.get("effort")
            if not isinstance(effort, str) or effort.strip().lower() not in STANDARD_REASONING_EFFORTS:
                raise ResponsesBadRequest(
                    f"Unsupported reasoning.effort: {effort!r}. Allowed: {sorted(STANDARD_REASONING_EFFORTS)}",
                    param="reasoning.effort",
                    code="unsupported_parameter",
                )
            reasoning_effort = effort.strip().lower()

    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise ResponsesBadRequest("stream must be a boolean.", param="stream")
    parallel_tool_calls = payload.get("parallel_tool_calls")
    if parallel_tool_calls is not None and not isinstance(parallel_tool_calls, bool):
        raise ResponsesBadRequest("parallel_tool_calls must be a boolean.", param="parallel_tool_calls")

    instructions = _merge_instructions(prior_instructions, payload.get("instructions"))
    extra_body = {key: copy.deepcopy(value) for key, value in payload.items() if key not in _CONTROL_FIELDS}
    if instructions is not None:
        extra_body["instructions"] = instructions
    extra_body.setdefault("include", ["reasoning.encrypted_content"])

    # Validate only image blocks before replaying or sending a native transcript. Tool
    # declarations (including additional_tools) are intentionally outside this scan.
    normalize_content([
        {"type": "input_image", "image_url": block.get("image_url")}
        for item in transcript_input
        if isinstance(item, dict)
        for content in (item.get("content"), item.get("output"))
        if isinstance(content, list)
        for block in content
        if isinstance(block, dict) and block.get("type") == "input_image"
    ])

    return PreparedNativeResponsesRequest(
        model=model,
        stream=stream,
        wire_input=wire_input,
        transcript_input=transcript_input,
        instructions=instructions,
        response_format=_parse_responses_format(payload),
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        extra_body=extra_body,
    )


def native_forecast_usage(prepared: PreparedNativeResponsesRequest) -> NormalizedUsage:
    """Conservative pre-send estimate for raw Responses items plus tool declarations."""
    try:
        encoded = json.dumps(
            {
                "input": prepared.transcript_input,
                "instructions": prepared.instructions,
                "tools": prepared.extra_body.get("tools"),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        encoded = str(prepared.transcript_input)
    prompt_tokens = max(1, (len(encoded) + 3) // 4)
    completion_tokens = prepared.max_tokens or 4096
    return NormalizedUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


_OBSERVATION_BUFFER_LIMIT = 16 * 1024 * 1024


class _ObservedStreamingResponse:
    """httpx.Response proxy that observes SSE bytes while passing them through unchanged."""

    def __init__(self, response: httpx.Response, record_usage: Any) -> None:
        self._response = response
        self._observer = _StreamUsage("chat", _NATIVE_PROVIDER)
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._line_buffer = ""
        self._exhausted = False
        self._failed = False
        self._observation_failed = False
        self._recorded = False
        self._record_usage = record_usage
        self._event_data: list[str] = []
        self._event_bytes = 0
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
        if not isinstance(payload, dict) or payload.get("type") not in {"response.completed", "response.incomplete", "response.failed"}:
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
            if self._event_bytes + size <= _OBSERVATION_BUFFER_LIMIT:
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
            if len(self._line_buffer.encode("utf-8")) > _OBSERVATION_BUFFER_LIMIT:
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


class _MeteredLiteLLMHTTPHandler(AsyncHTTPHandler):
    """SDK handler whose request hook owns admission and whose response hook retains wire bytes."""

    def __init__(
        self,
        *,
        accounting: Any,
        bearer: bool,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._accounting = accounting
        self._bearer = bearer
        self._reservation = None
        self.admission_error: CostBudgetExceeded | CostConfigError | CostSubsystemUnhealthy | None = None
        self.last_response: httpx.Response | None = None
        super().__init__(
            timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            ssl_verify=build_tls_verify(),
            follow_redirects=False,
            transport=transport,
            event_hooks={"request": [self._before_send], "response": [self._capture_response]},
        )

    async def _before_send(self, request: httpx.Request) -> None:
        self.record_usage(None)  # Holds an earlier failed wire attempt if the SDK reconnects.
        self.last_response = None
        if not self._bearer:
            request.headers.pop("Authorization", None)
        try:
            self._reservation = await _before_attempt(self._accounting)
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            self.admission_error = exc
            raise

    async def _capture_response(self, response: httpx.Response) -> None:
        self.last_response = response

    def record_usage(self, usage: NormalizedUsage | None) -> None:
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            with suppress(Exception):
                self._accounting.record_attempt(reservation, usage)


_STREAMING_MODEL_REGISTRATION_LOCK = threading.Lock()


def _ensure_native_streaming_model_registration() -> None:
    # Use one SDK model entry; public JetBrains model names are not bounded.
    with _STREAMING_MODEL_REGISTRATION_LOCK:
        if litellm.utils.supports_native_streaming(model=_LITELLM_DISPATCH_MODEL, custom_llm_provider=_LITELLM_PROVIDER):
            return
        litellm.register_model(
            {
                f"{_LITELLM_PROVIDER}/{_LITELLM_DISPATCH_MODEL}": {
                    "litellm_provider": _LITELLM_PROVIDER,
                    "mode": "responses",
                    "supports_native_streaming": True,
                }
            },
            persist_across_reloads=False,
            custom_llm_provider=_LITELLM_PROVIDER,
            add_to_provider_model_sets=False,
        )


def _grazie_api_base(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


async def _effective_token(chat_client: Any, resolved_config: dict[str, Any] | None) -> str:
    cfg = resolved_config or {}
    token = str(cfg.get("api_key") or getattr(chat_client, "token", "") or "").strip()
    if token:
        return token
    request_token = getattr(chat_client, "_request_token", None)
    if request_token is None:
        raise VertexAPIError(503, "JETBRAINS_AI_TOKEN is not configured.", code="provider_config_error")
    return await request_token()


def _redact_token(text: Any, token: str) -> str | None:
    if text is None:
        return None
    value = str(text)
    return value.replace(token, "[redacted]") if token else value


def _response_bytes_consumed(response: httpx.Response) -> bool:
    try:
        response.content
    except httpx.ResponseNotRead:
        return False
    return True


def _map_litellm_error(exc: Exception, *, token: str, handler: _MeteredLiteLLMHTTPHandler) -> Exception:
    if handler.admission_error is not None:
        return handler.admission_error

    response = handler.last_response
    if (
        response is not None
        and not 200 <= response.status_code < 300
        and _response_bytes_consumed(response)
    ):
        try:
            mapped = map_http_error_for_provider("jetbrains", response)
        except (AttributeError, TypeError, ValueError):
            return VertexAPIError(
                response.status_code,
                "JetBrains returned a malformed error response.",
                code=str(response.status_code),
            )
        return VertexAPIError(
            mapped.status_code,
            _redact_token(mapped.message, token) or "JetBrains request failed",
            code=_redact_token(mapped.code, token),
        )
    if response is not None and 200 <= response.status_code < 300:
        message = getattr(exc, "message", None) or str(exc) or "JetBrains returned a malformed successful response."
        return VertexAPIError(
            502,
            _redact_token(message, token) or "JetBrains returned a malformed successful response.",
            code="bad_gateway",
        )

    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        if isinstance(exc, httpx.TimeoutException) or "timeout" in type(exc).__name__.lower():
            status = 504
        elif isinstance(exc, httpx.RequestError) or "connection" in type(exc).__name__.lower():
            status = 502
        else:
            status = 500
    if not 400 <= status <= 599:
        status = 502

    body = getattr(exc, "body", None)
    upstream_error: dict[str, Any] = {}
    if isinstance(body, dict):
        candidate = body.get("error")
        if isinstance(candidate, dict):
            upstream_error = candidate
        elif isinstance(candidate, str):
            upstream_error = {"message": candidate}
    message = upstream_error.get("message") or getattr(exc, "message", None) or str(exc)
    code = upstream_error.get("code") or upstream_error.get("type") or getattr(exc, "code", None)
    if code is None:
        code = {
            400: "invalid_request_error",
            401: "provider_auth_error",
            403: "permission_error",
            404: "not_found",
            408: "timeout",
            409: "conflict",
            429: "rate_limit_error",
            500: "upstream_error",
            502: "connection_error",
            503: "service_unavailable",
            504: "timeout",
        }.get(status, str(status))
    return VertexAPIError(
        status,
        _redact_token(message, token) or "JetBrains request failed",
        code=_redact_token(code, token),
    )


async def _before_attempt(accounting: Any) -> Any:
    before_attempt = getattr(accounting, "before_attempt", None)
    if before_attempt is None:
        return None
    return await before_attempt(_NATIVE_PROVIDER)


def _litellm_call_kwargs(
    *,
    prepared: PreparedNativeResponsesRequest,
    provider_model: str,
    api_base: str,
    api_key: str | None,
    headers: dict[str, str],
    handler: AsyncHTTPHandler,
) -> dict[str, Any]:
    # LiteLLM's Responses transformer may strip valid nested schema/content keys. It applies
    # extra_body only after that transform, so this overlay restores the exact client wire input
    # and tool declarations without monkey-patching or forking the SDK.
    raw_wire_overlay = {
        **prepared.extra_body,
        "input": prepared.wire_input,
        "model": provider_model,
    }
    return {
        "input": prepared.wire_input,
        "model": _LITELLM_DISPATCH_MODEL,
        "stream": prepared.stream,
        "custom_llm_provider": _LITELLM_PROVIDER,
        "api_base": api_base,
        "api_key": api_key,
        "extra_headers": headers,
        "extra_body": raw_wire_overlay,
        "model_info": copy.deepcopy(_MODEL_INFO),
        "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        "client": handler,
        "num_retries": 0,
        "_skip_mcp_handler": True,
    }


def _save_native_state(
    state_cache: ConversationStateCache,
    *,
    response_payload: dict[str, Any],
    prepared: PreparedNativeResponsesRequest,
) -> None:
    response_id = response_payload.get("id")
    output = response_payload.get("output")
    if not isinstance(response_id, str) or not response_id or not isinstance(output, list):
        return
    state_cache.save_response(
        response_id,
        messages=[],
        custom_tool_names=set(),
        responses_items=[*copy.deepcopy(prepared.transcript_input), *copy.deepcopy(output)],
        instructions=prepared.instructions,
    )


async def _handler_close(handler: _MeteredLiteLLMHTTPHandler) -> None:
    response = handler.last_response
    if response is not None and not getattr(response, "is_closed", False):
        with suppress(Exception):
            await response.aclose()
    with suppress(Exception):
        await handler.close()
    handler.record_usage(None)


def _native_headers_and_token(chat_client: Any, resolved_config: dict[str, Any] | None, token: str) -> tuple[dict[str, str], bool]:
    cfg = resolved_config or {}
    headers = _grazie_headers(
        "openai",
        token,
        auth_mode=cfg.get("auth_mode") or getattr(chat_client, "auth_mode", None),
        grazie_agent=cfg.get("grazie_agent") or getattr(chat_client, "grazie_agent", None),
    )
    return headers, "Authorization" in headers


async def run_native_responses(
    *,
    prepared: PreparedNativeResponsesRequest,
    chat_client: Any,
    resolved_config: dict[str, Any] | None,
    provider_model: str,
    accounting: Any,
    state_cache: ConversationStateCache,
    _transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    token = await _effective_token(chat_client, resolved_config)
    headers, bearer = _native_headers_and_token(chat_client, resolved_config, token)
    handler = _MeteredLiteLLMHTTPHandler(
        accounting=accounting,
        bearer=bearer,
        transport=_transport or getattr(chat_client, "litellm_transport", None),
    )
    try:
        await litellm.aresponses(
            **_litellm_call_kwargs(
                prepared=prepared,
                provider_model=provider_model,
                api_base=_grazie_api_base(getattr(chat_client, "base_url", "")),
                api_key=token if bearer else None,
                headers=headers,
                handler=handler,
            )
        )
        raw_response = handler.last_response
        if raw_response is None or not 200 <= raw_response.status_code < 300:
            raise VertexAPIError(502, "JetBrains returned no successful Responses payload.", code="bad_gateway")
        try:
            response_payload = raw_response.json()
        except Exception:
            raise VertexAPIError(502, "JetBrains returned malformed Responses JSON.", code="bad_gateway") from None
        if not isinstance(response_payload, dict):
            raise VertexAPIError(502, "JetBrains returned a non-object Responses payload.", code="bad_gateway")
        usage = None
        try:
            usage = _observe_usage("jetbrains", response_payload, "chat")
        except Exception:
            usage = None
        handler.record_usage(usage)
        _save_native_state(state_cache, response_payload=response_payload, prepared=prepared)
        return response_payload
    except VertexAPIError:
        raise
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        raise _map_litellm_error(exc, token=token, handler=handler) from exc
    finally:
        await _handler_close(handler)


async def iter_native_responses_sse(
    *,
    prepared: PreparedNativeResponsesRequest,
    chat_client: Any,
    resolved_config: dict[str, Any] | None,
    provider_model: str,
    accounting: Any,
    state_cache: ConversationStateCache,
    _transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[bytes]:
    token = await _effective_token(chat_client, resolved_config)
    headers, bearer = _native_headers_and_token(chat_client, resolved_config, token)
    _ensure_native_streaming_model_registration()
    handler = _MeteredLiteLLMHTTPHandler(
        accounting=accounting,
        bearer=bearer,
        transport=_transport or getattr(chat_client, "litellm_transport", None),
    )
    stream = None
    observed: _ObservedStreamingResponse | None = None
    raw_response: httpx.Response | None = None
    try:
        stream = await litellm.aresponses(
            **_litellm_call_kwargs(
                prepared=prepared,
                provider_model=provider_model,
                api_base=_grazie_api_base(getattr(chat_client, "base_url", "")),
                api_key=token if bearer else None,
                headers=headers,
                handler=handler,
            )
        )
        raw_response = handler.last_response
        content_type = raw_response.headers.get("content-type", "") if raw_response is not None else ""
        if raw_response is None or not 200 <= raw_response.status_code < 300 or not content_type.lower().startswith("text/event-stream"):
            raise VertexAPIError(502, "JetBrains did not return a native Responses event stream.", code="bad_gateway")
        observed = _ObservedStreamingResponse(raw_response, handler.record_usage)
        saved_terminal_state = False
        async for chunk in observed.aiter_bytes():
            if observed.terminal_response is not None and not saved_terminal_state:
                _save_native_state(state_cache, response_payload=observed.terminal_response, prepared=prepared)
                saved_terminal_state = True
            yield chunk
        if observed.terminal_response is not None and not saved_terminal_state:
            _save_native_state(state_cache, response_payload=observed.terminal_response, prepared=prepared)
    except VertexAPIError:
        raise
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        raise _map_litellm_error(exc, token=token, handler=handler) from exc
    finally:
        if stream is not None:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()
        if observed is not None:
            with suppress(Exception):
                await observed.aclose()
        await _handler_close(handler)
