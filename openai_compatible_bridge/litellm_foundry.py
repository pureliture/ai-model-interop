"""LiteLLM native Chat Completions path for Foundry protocol targets."""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import litellm
from openai import AsyncOpenAI

from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
    NormalizedUsage,
)
from openai_compatible_bridge.core.features import reasoning_replay_enabled
from openai_compatible_bridge.core.litellm_errors import map_litellm_error
from openai_compatible_bridge.core.litellm_http import MeteredLiteLLMHTTPHandler, close_litellm_handler
from openai_compatible_bridge.core.litellm_registry import (
    LiteLLMAuthMaterial,
    LiteLLMProviderRegistration,
    LiteLLMRequestContext,
    ensure_litellm_model_registered,
    get_litellm_provider_registration,
    namespaced_dispatch_model,
    register_litellm_provider,
)
from openai_compatible_bridge.core.protocol_stream import ProtocolStream, _reasoning_item
from openai_compatible_bridge.core.provider_adapter import parse_protocol_usage
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.core.transforms import (
    _anthropic_usage,
    _google_json_object,
    _google_response_result,
    _google_usage,
    _map_finish_reason,
    _openai_error_from_payload,
    _xai_usage,
)
from openai_compatible_bridge.litellm_anthropic import _anthropic_call_kwargs, ensure_anthropic_adaptive_model_registered
from openai_compatible_bridge.providers.foundry import (
    FOUNDRY_ANTHROPIC_PROTOCOL,
    FOUNDRY_GOOGLE_GENERATE_CONTENT_PROTOCOL,
    FOUNDRY_OPENAI_PROTOCOL,
    FOUNDRY_OPENAI_RESPONSES_PROTOCOL,
    FOUNDRY_XAI_RESPONSES_PROTOCOL,
    HTTP_TIMEOUT_SECONDS,
    FoundryChatClient,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError, _coerce_openai_usage, _extract_message_text

_NATIVE_PROVIDER = "foundry"
_OPENAI_CHAT_TARGET = FOUNDRY_OPENAI_PROTOCOL
_OPENAI_RESPONSES_TARGET = FOUNDRY_OPENAI_RESPONSES_PROTOCOL
_XAI_RESPONSES_TARGET = FOUNDRY_XAI_RESPONSES_PROTOCOL
_ANTHROPIC_TARGET = FOUNDRY_ANTHROPIC_PROTOCOL
_GOOGLE_TARGET = FOUNDRY_GOOGLE_GENERATE_CONTENT_PROTOCOL
_CHAT_ENDPOINT = "/v1/chat/completions"
_RESPONSES_ENDPOINT = "/v1/responses"
_ANTHROPIC_ENDPOINT = "/v1/messages"
_AUTH_STRIP_HEADERS = ("authorization", "x-api-key", "x-goog-api-key")
_PLACEHOLDER_API_KEY = "foundry-litellm-placeholder"
_PROTOCOLS = frozenset({
    _OPENAI_CHAT_TARGET,
    _OPENAI_RESPONSES_TARGET,
    _XAI_RESPONSES_TARGET,
    _ANTHROPIC_TARGET,
    _GOOGLE_TARGET,
})


def _config_error(message: str) -> VertexAPIError:
    return VertexAPIError(503, message, code="provider_config_error")


def _wire_url(context: LiteLLMRequestContext, target: str) -> str:
    url_for_protocol = getattr(context.upstream_client, "_url_for_protocol", None)
    if not callable(url_for_protocol):
        raise _config_error("Foundry native chat requires a FoundryChatClient upstream.")
    return url_for_protocol(target, model=context.provider_model, stream=context.stream)


def _litellm_api_base(context: LiteLLMRequestContext, target: str) -> str:
    """Convert Foundry's fixed full endpoint into the base expected by LiteLLM."""
    wire_url = _wire_url(context, target)
    parsed = urlsplit(wire_url)
    path = parsed.path
    if target == _GOOGLE_TARGET:
        marker = "/models/"
        index = path.find(marker)
        if index < 0:
            raise _config_error("FOUNDRY_BASE_URL did not resolve to a Google /models/ endpoint.")
        root_path = path[:index]
    else:
        suffix = {
            _OPENAI_CHAT_TARGET: "/chat/completions",
            _OPENAI_RESPONSES_TARGET: "/responses",
            _XAI_RESPONSES_TARGET: "/responses",
            _ANTHROPIC_TARGET: "/messages",
        }[target]
        if path.endswith(suffix):
            root_path = path[: -len(suffix)]
        elif target == _OPENAI_CHAT_TARGET:
            root_path = path.rsplit("/", 1)[0]
        else:
            raise _config_error(f"FOUNDRY_BASE_URL must end with {suffix} for LiteLLM native chat.")
        if target == _ANTHROPIC_TARGET and root_path.endswith("/v1"):
            root_path = root_path[:-3]
    return urlunsplit((parsed.scheme, parsed.netloc, root_path, "", ""))


def _api_base_factory(target: str):
    def factory(context: LiteLLMRequestContext) -> str:
        return _litellm_api_base(context, target)

    return factory


def _auth_hook(target: str):
    async def hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
        headers_method = getattr(context.upstream_client, "_headers", None)
        if not callable(headers_method):
            raise _config_error("Foundry native chat requires a FoundryChatClient upstream.")
        headers = dict(headers_method(target))
        token = str(getattr(context.upstream_client, "token", "") or "")
        return LiteLLMAuthMaterial(
            headers=headers,
            api_key=_PLACEHOLDER_API_KEY,
            secret=token,
            strip_header_names=_AUTH_STRIP_HEADERS,
        )

    return hook


class _FoundryMeteredLiteLLMHTTPHandler(MeteredLiteLLMHTTPHandler):
    """Metered harness with Foundry's exact fixed-endpoint URL contract."""

    def __init__(self, *args: Any, exact_wire_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._exact_wire_url = exact_wire_url

    async def _before_send(self, request: httpx.Request) -> None:
        if self._exact_wire_url:
            request.url = httpx.URL(self._exact_wire_url)
        await super()._before_send(request)


def _foundry_client_factory(
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
) -> MeteredLiteLLMHTTPHandler:
    protocol = (context.resolved_config or {}).get("protocol", _OPENAI_CHAT_TARGET) or _OPENAI_CHAT_TARGET
    exact_wire_url = _wire_url(context, protocol) if protocol == _OPENAI_CHAT_TARGET else None
    return _FoundryMeteredLiteLLMHTTPHandler(
        accounting=context.accounting,
        provider=_NATIVE_PROVIDER,
        strip_header_names=auth.strip_header_names,
        inject_headers=auth.headers,
        timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        ssl_verify=build_tls_verify(),
        transport=context.transport,
        exact_wire_url=exact_wire_url,
    )


def _foundry_error_mapper(
    exc: Exception,
    token: str,
    handler: MeteredLiteLLMHTTPHandler,
) -> Exception:
    return map_litellm_error(
        exc,
        provider=_NATIVE_PROVIDER,
        token=token,
        handler=handler,
        error_factory=VertexAPIError,
        provider_label="Foundry",
    )


def _build_registration(
    *,
    target: str,
    litellm_provider: str,
    supported_endpoint: str,
    litellm_mode: str,
    state_policy: str,
) -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_NATIVE_PROVIDER,
        transport_target=target,
        litellm_provider=litellm_provider,
        dispatch_model=namespaced_dispatch_model(_NATIVE_PROVIDER, target),
        supported_endpoints=(supported_endpoint,),
        native_streaming=True,
        api_base_factory=_api_base_factory(target),
        auth_hook=_auth_hook(target),
        client_factory=_foundry_client_factory,
        cost_classification="metered",
        state_policy=state_policy,
        error_mapper=_foundry_error_mapper,
        litellm_mode=litellm_mode,
    )


def _register_target(
    *,
    target: str,
    litellm_provider: str,
    supported_endpoint: str,
    litellm_mode: str,
    state_policy: str,
) -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_NATIVE_PROVIDER, target)
    except KeyError:
        return register_litellm_provider(
            _build_registration(
                target=target,
                litellm_provider=litellm_provider,
                supported_endpoint=supported_endpoint,
                litellm_mode=litellm_mode,
                state_policy=state_policy,
            )
        )


FOUNDRY_OPENAI_CHAT_REGISTRATION = _register_target(
    target=_OPENAI_CHAT_TARGET,
    litellm_provider="custom_openai",
    supported_endpoint=_CHAT_ENDPOINT,
    litellm_mode="chat",
    state_policy="chat_completions_wire_compatible",
)
FOUNDRY_OPENAI_RESPONSES_REGISTRATION = _register_target(
    target=_OPENAI_RESPONSES_TARGET,
    litellm_provider="openai_like",
    supported_endpoint=_RESPONSES_ENDPOINT,
    litellm_mode="responses",
    state_policy="responses_wire_compatible",
)
FOUNDRY_XAI_RESPONSES_REGISTRATION = _register_target(
    target=_XAI_RESPONSES_TARGET,
    litellm_provider="openai_like",
    supported_endpoint=_RESPONSES_ENDPOINT,
    litellm_mode="responses",
    state_policy="responses_wire_compatible",
)
FOUNDRY_ANTHROPIC_MESSAGES_REGISTRATION = _register_target(
    target=_ANTHROPIC_TARGET,
    litellm_provider="anthropic",
    supported_endpoint=_ANTHROPIC_ENDPOINT,
    litellm_mode="chat",
    state_policy="anthropic_messages_wire_compatible",
)
FOUNDRY_GOOGLE_GENERATE_CONTENT_REGISTRATION = _register_target(
    target=_GOOGLE_TARGET,
    litellm_provider="gemini",
    supported_endpoint=_CHAT_ENDPOINT,
    litellm_mode="chat",
    state_policy="google_generate_content_stateless",
)


def foundry_request_context(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    stream: bool,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LiteLLMRequestContext:
    return LiteLLMRequestContext(
        upstream_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=stream,
        transport=transport if transport is not None else getattr(chat_client, "litellm_transport", None),
    )


def _protocol(context: LiteLLMRequestContext) -> str:
    protocol = (context.resolved_config or {}).get("protocol", _OPENAI_CHAT_TARGET) or _OPENAI_CHAT_TARGET
    if protocol not in _PROTOCOLS:
        raise VertexAPIError(503, f"Unsupported Foundry protocol: {protocol}.", code="provider_config_error")
    return str(protocol)


def _registration_for(protocol: str) -> LiteLLMProviderRegistration:
    if protocol == _OPENAI_CHAT_TARGET:
        return FOUNDRY_OPENAI_CHAT_REGISTRATION
    if protocol == _OPENAI_RESPONSES_TARGET:
        return FOUNDRY_OPENAI_RESPONSES_REGISTRATION
    if protocol == _XAI_RESPONSES_TARGET:
        return FOUNDRY_XAI_RESPONSES_REGISTRATION
    if protocol == _ANTHROPIC_TARGET:
        return FOUNDRY_ANTHROPIC_MESSAGES_REGISTRATION
    if protocol == _GOOGLE_TARGET:
        return FOUNDRY_GOOGLE_GENERATE_CONTENT_REGISTRATION
    raise VertexAPIError(503, f"Unsupported Foundry protocol: {protocol}.", code="provider_config_error")


def _legacy_body(
    context: LiteLLMRequestContext,
    protocol: str,
    messages: list[dict[str, Any]],
    stream: bool,
    optional_params: Mapping[str, Any],
) -> dict[str, Any]:
    return FoundryChatClient._build_request_body(
        context.upstream_client,
        protocol=protocol,
        model=context.provider_model,
        messages=copy.deepcopy(messages),
        max_tokens=optional_params.get("max_tokens"),
        temperature=optional_params.get("temperature"),
        top_p=optional_params.get("top_p"),
        stop=optional_params.get("stop"),
        response_format=optional_params.get("response_format"),
        reasoning_effort=optional_params.get("reasoning_effort"),
        tools=optional_params.get("tools"),
        tool_choice=optional_params.get("tool_choice"),
        parallel_tool_calls=optional_params.get("parallel_tool_calls"),
        stream=stream,
    )


def _openai_sdk_client(
    *,
    api_base: str,
    auth: LiteLLMAuthMaterial,
    handler: MeteredLiteLLMHTTPHandler,
) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=auth.api_key or _PLACEHOLDER_API_KEY,
        base_url=api_base,
        http_client=handler.client,
        timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        max_retries=0,
    )


def _openai_chat_call_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    client: AsyncOpenAI,
    body: Mapping[str, Any],
) -> dict[str, Any]:
    extra_headers = {
        name: value for name, value in dict(auth.headers).items()
        if name.lower() != "authorization"
    }
    return {
        "model": registration.dispatch_model,
        "messages": copy.deepcopy(body.get("messages", [])),
        "stream": bool(body.get("stream")),
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "extra_headers": extra_headers,
        "extra_body": copy.deepcopy(dict(body)),
        "model_info": {"supported_endpoints": list(registration.supported_endpoints)},
        "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        "client": client,
        "num_retries": 0,
    }


def _responses_call_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    handler: MeteredLiteLLMHTTPHandler,
    body: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "input": copy.deepcopy(body.get("input", [])),
        "model": registration.dispatch_model,
        "stream": bool(body.get("stream")),
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "extra_headers": dict(auth.headers),
        "extra_body": copy.deepcopy(dict(body)),
        "model_info": {"supported_endpoints": list(registration.supported_endpoints)},
        "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        "client": handler,
        "num_retries": 0,
        "_skip_mcp_handler": True,
    }


def _anthropic_request_parts(body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    controlled = {"model", "messages", "max_tokens", "stream"}
    optional = {key: copy.deepcopy(value) for key, value in body.items() if key not in controlled}
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        max_tokens = 4096
    messages = body.get("messages")
    return copy.deepcopy(messages if isinstance(messages, list) else []), max_tokens, optional


def _google_call_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    handler: MeteredLiteLLMHTTPHandler,
    body: Mapping[str, Any],
    stream: bool,
) -> dict[str, Any]:
    return {
        "model": context.provider_model,
        "messages": [{"role": "user", "content": "."}],
        "stream": stream,
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "extra_body": copy.deepcopy(dict(body)),
        "model_info": {"supported_endpoints": list(registration.supported_endpoints)},
        "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        "client": handler,
        "num_retries": 0,
    }


_WIRE_PAYLOAD_MISSING = object()


def _successful_wire_payload(handler: MeteredLiteLLMHTTPHandler) -> Any:
    raw_response = handler.last_response
    if raw_response is None or not 200 <= raw_response.status_code < 300:
        return _WIRE_PAYLOAD_MISSING
    try:
        payload = raw_response.json()
    except Exception:
        return _WIRE_PAYLOAD_MISSING
    return payload if isinstance(payload, dict) else _WIRE_PAYLOAD_MISSING


def _payload_is_error(payload: Any) -> bool:
    return not isinstance(payload, dict) or bool(payload.get("error")) or payload.get("type") == "error" or payload.get("status") in {"failed", "cancelled"}


def _normalize_payload(
    payload: Any,
    *,
    protocol: str,
    messages: list[dict[str, Any]],
    max_tokens: int | None,
) -> dict[str, Any]:
    return ProtocolStream._parse_protocol_response(payload, protocol, messages, max_tokens)


async def _prepare_context(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    stream: bool,
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[LiteLLMRequestContext, str, LiteLLMProviderRegistration, LiteLLMAuthMaterial, MeteredLiteLLMHTTPHandler]:
    context = foundry_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=stream,
        transport=transport,
    )
    protocol = _protocol(context)
    registration = _registration_for(protocol)
    if protocol in {_OPENAI_CHAT_TARGET, _OPENAI_RESPONSES_TARGET, _XAI_RESPONSES_TARGET}:
        ensure_litellm_model_registered(registration)
    if protocol == _ANTHROPIC_TARGET:
        ensure_anthropic_adaptive_model_registered(context.provider_model)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    return context, protocol, registration, auth, handler


async def run_foundry_chat(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    **optional_params: Any,
) -> dict[str, Any]:
    context, protocol, registration, auth, handler = await _prepare_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=False,
        transport=transport,
    )
    try:
        body = _legacy_body(context, protocol, messages, False, optional_params)
        if protocol == _OPENAI_CHAT_TARGET:
            client = _openai_sdk_client(
                api_base=registration.api_base_factory(context),
                auth=auth,
                handler=handler,
            )
            await litellm.acompletion(
                **_openai_chat_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    client=client,
                    body=body,
                )
            )
        elif protocol in {_OPENAI_RESPONSES_TARGET, _XAI_RESPONSES_TARGET}:
            await litellm.aresponses(
                **_responses_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    handler=handler,
                    body=body,
                )
            )
        elif protocol == _ANTHROPIC_TARGET:
            anthropic_messages, max_tokens, anthropic_optional = _anthropic_request_parts(body)
            await litellm.anthropic_messages(
                **_anthropic_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    handler=handler,
                    messages=anthropic_messages,
                    max_tokens=max_tokens,
                    stream=False,
                    optional_params=anthropic_optional,
                )
            )
        else:
            await litellm.acompletion(
                **_google_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    handler=handler,
                    body=body,
                    stream=False,
                )
            )
        payload = _successful_wire_payload(handler)
        if payload is _WIRE_PAYLOAD_MISSING:
            raise VertexAPIError(502, "Foundry returned a malformed successful response.", code="bad_gateway")
        if _payload_is_error(payload):
            raise VertexAPIError(502, "Foundry returned an upstream error.", code="bad_gateway")
        normalized = _normalize_payload(
            payload,
            protocol=protocol,
            messages=messages,
            max_tokens=optional_params.get("max_tokens"),
        )
        handler.record_usage(parse_protocol_usage(payload, "chat"))
        return normalized
    except VertexAPIError:
        raise
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        payload = _successful_wire_payload(handler)
        if payload is not _WIRE_PAYLOAD_MISSING and not _payload_is_error(payload):
            try:
                normalized = _normalize_payload(
                    payload,
                    protocol=protocol,
                    messages=messages,
                    max_tokens=optional_params.get("max_tokens"),
                )
            except VertexAPIError:
                pass
            else:
                handler.record_usage(parse_protocol_usage(payload, "chat"))
                return normalized
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        await close_litellm_handler(handler)


class _FoundryStreamNormalizer:
    def __init__(
        self,
        *,
        protocol: str,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        upstream_status: int | None = None,
    ) -> None:
        self.protocol = protocol
        self.max_tokens = max_tokens
        self.upstream_status = upstream_status
        self.anthropic_tool_call_map: dict[int, int] = {}
        self.anthropic_input_usage: dict[str, Any] = {}
        self.xai_tool_call_map: dict[str, int] = {}
        self.google_parts: dict[str, dict[str, Any]] = {}
        self.google_used_ids = {
            str(call.get("id"))
            for message in messages
            for call in message.get("tool_calls") or []
            if isinstance(call, dict) and call.get("id")
        }
        self.tool_calls_initialized: set[int] = set()
        self.xai_args_seen: set[int] = set()
        self.stream_usage: dict[str, int] | None = None
        self.stream_finish_reason: str | None = None
        self.saw_tool_calls = False
        self.terminal_response = False

    @staticmethod
    def _event_dict(
        *,
        delta_text: str = "",
        finish_reason: str | None = None,
        usage: dict[str, int] | None = None,
        delta_tool_calls: list[dict[str, Any]] | None = None,
        delta_thinking_blocks: list[dict[str, Any]] | None = None,
        delta_reasoning_items: list[dict[str, Any]] | None = None,
        google_native_parts: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not (
            delta_text
            or delta_tool_calls
            or delta_thinking_blocks
            or delta_reasoning_items
            or finish_reason is not None
            or usage is not None
        ):
            return None
        event: dict[str, Any] = {"delta_text": delta_text, "finish_reason": finish_reason, "usage": usage}
        if delta_tool_calls:
            event["delta_tool_calls"] = delta_tool_calls
        if delta_thinking_blocks:
            event["thinking_blocks"] = delta_thinking_blocks
        if delta_reasoning_items:
            event["reasoning_items"] = delta_reasoning_items
        if google_native_parts:
            event["_google_call_parts"] = google_native_parts
        return event

    def feed(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        if self.protocol == _OPENAI_CHAT_TARGET:
            return self._feed_openai(event)
        if self.protocol == _GOOGLE_TARGET:
            return self._feed_google(event)
        if self.protocol == _ANTHROPIC_TARGET:
            return self._feed_anthropic(event)
        return self._feed_responses(event)

    def finish(self) -> list[dict[str, Any]]:
        if self.saw_tool_calls and self.stream_finish_reason is None:
            return [{
                "delta_text": "",
                "delta_tool_calls": None,
                "finish_reason": "tool_calls",
                "usage": self.stream_usage,
            }]
        return []

    def _feed_openai(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        stream_error = _openai_error_from_payload(event)
        if stream_error is not None and "choices" not in event:
            message, code = stream_error
            raise VertexAPIError(502, message, code=code, raw=event, stage="provider_sse_error", upstream_status=self.upstream_status)
        choices = event.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else {}
        delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
        delta = delta if isinstance(delta, dict) else {}
        delta_text = _extract_message_text(delta.get("content", ""))
        raw_tool_calls = delta.get("tool_calls")
        delta_tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) and raw_tool_calls else None
        if delta_tool_calls:
            self.saw_tool_calls = True
        finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        if finish_reason is not None:
            self.stream_finish_reason = finish_reason
            self.terminal_response = True
        usage = event.get("usage")
        normalized_usage = _coerce_openai_usage(usage) if isinstance(usage, dict) else None
        if normalized_usage is not None:
            self.stream_usage = normalized_usage
            if finish_reason is None and self.stream_finish_reason is not None:
                finish_reason = self.stream_finish_reason
        parsed = self._event_dict(
            delta_text=delta_text,
            finish_reason=finish_reason,
            usage=normalized_usage,
            delta_tool_calls=delta_tool_calls,
        )
        return [parsed] if parsed is not None else []

    def _feed_google(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        stream_error = _openai_error_from_payload(event)
        if stream_error is not None and "candidates" not in event:
            message, code = stream_error
            raise VertexAPIError(502, message, code=code, raw=event, stage="provider_sse_error", upstream_status=self.upstream_status)
        candidates = event.get("candidates") or []
        candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
        blocked = (event.get("promptFeedback") or {}).get("blockReason")
        native_finish = candidate.get("finishReason")
        if blocked or native_finish in {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MALFORMED_FUNCTION_CALL", "OTHER"}:
            raise VertexAPIError(502, "Foundry Google stream was blocked.", code="content_filter", stage="provider_sse_error", upstream_status=self.upstream_status)
        texts: list[str] = []
        for position, part in enumerate((candidate.get("content") or {}).get("parts") or []):
            if not isinstance(part, dict) or part.get("thought") is True:
                continue
            if part.get("text") is not None:
                texts.append(str(part["text"]))
            call = part.get("functionCall")
            if not isinstance(call, dict):
                continue
            key = "id:" + str(call["id"]) if call.get("id") else f"slot:{position}:{call.get('name', '')}"
            previous = self.google_parts.get(key, {})
            previous_call = previous.get("functionCall", {})
            args = {**previous_call.get("args", {}), **_google_json_object(call.get("args", {}), string_key="value")}
            self.google_parts[key] = {**previous, **part, "functionCall": {**previous_call, **call, "args": args}}
        delta_text = "".join(texts)
        google_size = len(json.dumps(list(self.google_parts.values()), ensure_ascii=False).encode("utf-8"))
        if google_size > max(65536, (self.max_tokens or 4096) * 64):
            raise VertexAPIError(502, "Context compaction stream exceeded its buffer limit.", code="context_compaction_stream_limit")
        native_usage = event.get("usageMetadata")
        normalized_usage = None
        finish_reason = None
        delta_tool_calls = None
        google_native_parts = None
        if isinstance(native_usage, dict):
            normalized_usage = _google_usage(native_usage) if all(
                type(native_usage.get(key)) is int and native_usage[key] >= 0
                for key in ("promptTokenCount", "candidatesTokenCount", "totalTokenCount")
            ) else None
            self.stream_usage = normalized_usage
            if not native_finish and not self.terminal_response:
                normalized_usage = None
        if native_finish and not self.terminal_response:
            if not isinstance(native_usage, dict):
                self.stream_usage = None
            self.terminal_response = True
            result = _google_response_result(
                {"candidates": [{"content": {"parts": list(self.google_parts.values())}, "finishReason": native_finish}]},
                used_call_ids=self.google_used_ids,
                max_tokens=self.max_tokens,
            )
            delta_tool_calls = [{"index": index, **call} for index, call in enumerate(result["tool_calls"] or [])]
            self.saw_tool_calls = bool(delta_tool_calls)
            google_native_parts = result.get("_google_call_parts")
            finish_reason = result["finish_reason"]
            self.stream_finish_reason = finish_reason
            normalized_usage = self.stream_usage
        parsed = self._event_dict(
            delta_text=delta_text,
            finish_reason=finish_reason,
            usage=normalized_usage,
            delta_tool_calls=delta_tool_calls,
            google_native_parts=google_native_parts,
        )
        return [parsed] if parsed is not None else []

    def _feed_anthropic(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        event_type = event.get("type")
        delta_text = ""
        delta_tool_calls = None
        delta_thinking_blocks = None
        finish_reason = None
        normalized_usage = None
        if event_type == "message_start":
            message = event.get("message", {}) or {}
            usage = message.get("usage", {}) or {}
            self.anthropic_input_usage = {
                key: usage[key]
                for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
                if key in usage
            }
        elif event_type == "content_block_start":
            block = event.get("content_block", {}) or {}
            if block.get("type") == "redacted_thinking" and isinstance(block.get("data"), str):
                delta_thinking_blocks = [{"type": "redacted_thinking", "data": block["data"]}]
            if block.get("type") == "tool_use":
                block_idx = event.get("index", 0)
                tool_idx = len(self.anthropic_tool_call_map)
                self.anthropic_tool_call_map[block_idx] = tool_idx
                delta_tool_calls = [{
                    "index": tool_idx,
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {"name": block.get("name", ""), "arguments": ""},
                }]
                self.saw_tool_calls = True
        elif event_type == "content_block_delta":
            delta = event.get("delta", {}) or {}
            delta_type = delta.get("type")
            if delta_type == "text_delta":
                delta_text = str(delta.get("text", ""))
            elif delta_type == "thinking_delta":
                thinking = delta.get("thinking", "")
                if isinstance(thinking, str) and thinking:
                    delta_thinking_blocks = [{"type": "thinking", "thinking": thinking, "signature": ""}]
            elif delta_type == "signature_delta":
                signature = delta.get("signature", "")
                if isinstance(signature, str) and signature:
                    delta_thinking_blocks = [{"type": "thinking", "thinking": "", "signature": signature}]
            elif delta_type == "input_json_delta":
                block_idx = event.get("index", 0)
                tool_idx = self.anthropic_tool_call_map.get(block_idx, 0)
                delta_tool_calls = [{"index": tool_idx, "function": {"arguments": delta.get("partial_json", "")}}]
                self.saw_tool_calls = True
        elif event_type == "message_delta":
            delta = event.get("delta", {}) or {}
            usage = event.get("usage", {}) or {}
            native_usage = {**self.anthropic_input_usage, "output_tokens": usage.get("output_tokens")}
            if all(type(native_usage.get(key)) is int and native_usage[key] >= 0 for key in ("input_tokens", "output_tokens")):
                self.stream_usage = _anthropic_usage({"usage": native_usage})
            else:
                self.stream_usage = None
            stop_reason = delta.get("stop_reason")
            finish_reason = "tool_calls" if stop_reason == "tool_use" else _map_finish_reason(stop_reason)
            if finish_reason is not None:
                self.stream_finish_reason = finish_reason
            normalized_usage = self.stream_usage
        elif event_type == "message_stop":
            self.terminal_response = True
        elif event_type == "error":
            error = event.get("error", {}) or {}
            message = error.get("message") or "Anthropic stream failed"
            raise VertexAPIError(502, str(message), code=error.get("type"), raw=event, stage="provider_sse_error", upstream_status=self.upstream_status)
        parsed = self._event_dict(
            delta_text=delta_text,
            finish_reason=finish_reason,
            usage=normalized_usage,
            delta_tool_calls=delta_tool_calls,
            delta_thinking_blocks=delta_thinking_blocks,
        )
        return [parsed] if parsed is not None else []

    def _feed_responses(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        event_type = event.get("type")
        delta_text = ""
        delta_tool_calls = None
        delta_reasoning_items: list[dict[str, Any]] = []
        finish_reason = None
        normalized_usage = None
        if event_type == "response.output_item.added":
            item = event.get("item", {}) or {}
            if item.get("type") == "function_call":
                call_id = item.get("call_id") or item.get("id") or ""
                tool_idx = len(set(self.xai_tool_call_map.values()))
                if call_id:
                    self.xai_tool_call_map[call_id] = tool_idx
                if item.get("id"):
                    self.xai_tool_call_map[item["id"]] = tool_idx
                if "output_index" in event:
                    self.xai_tool_call_map[f"idx_{event['output_index']}"] = tool_idx
                delta_tool_calls = [{
                    "index": tool_idx,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": item.get("name", ""), "arguments": ""},
                }]
                self.saw_tool_calls = True
                self.tool_calls_initialized.add(tool_idx)
        elif event_type == "response.function_call_arguments.delta":
            call_id = event.get("call_id") or event.get("id") or event.get("item_id")
            output_index = event.get("output_index")
            tool_idx = None
            if call_id and call_id in self.xai_tool_call_map:
                tool_idx = self.xai_tool_call_map[call_id]
            elif output_index is not None and f"idx_{output_index}" in self.xai_tool_call_map:
                tool_idx = self.xai_tool_call_map[f"idx_{output_index}"]
            elif output_index is not None and self.xai_tool_call_map:
                tool_idx = len(set(self.xai_tool_call_map.values()))
            elif self.xai_tool_call_map:
                tool_idx = list(self.xai_tool_call_map.values())[-1]
            else:
                tool_idx = 0
            if call_id:
                self.xai_tool_call_map.setdefault(call_id, tool_idx)
            if output_index is not None:
                self.xai_tool_call_map.setdefault(f"idx_{output_index}", tool_idx)
            delta_arg = str(event.get("delta", ""))
            if delta_arg:
                self.xai_args_seen.add(tool_idx)
            delta_tool_calls = [{"index": tool_idx, "function": {"arguments": delta_arg}}]
            self.saw_tool_calls = True
        elif event_type == "response.output_item.done":
            item = event.get("item", {}) or {}
            if reasoning_replay_enabled() and item.get("type") == "reasoning":
                normalized = _reasoning_item(item)
                if normalized.get("id") or normalized.get("encrypted_content"):
                    delta_reasoning_items.append(normalized)
            elif item.get("type") == "function_call":
                call_id = item.get("call_id") or item.get("id") or ""
                item_id = item.get("id") or ""
                output_index = event.get("output_index")
                if call_id and call_id in self.xai_tool_call_map:
                    tool_idx = self.xai_tool_call_map[call_id]
                elif item_id and item_id in self.xai_tool_call_map:
                    tool_idx = self.xai_tool_call_map[item_id]
                elif output_index is not None and f"idx_{output_index}" in self.xai_tool_call_map:
                    tool_idx = self.xai_tool_call_map[f"idx_{output_index}"]
                else:
                    tool_idx = len(set(self.xai_tool_call_map.values()))
                if call_id:
                    self.xai_tool_call_map.setdefault(call_id, tool_idx)
                if item_id:
                    self.xai_tool_call_map.setdefault(item_id, tool_idx)
                if tool_idx in self.tool_calls_initialized and tool_idx not in self.xai_args_seen and item.get("arguments"):
                    delta_tool_calls = [{"index": tool_idx, "function": {"arguments": str(item["arguments"])}}]
                    self.xai_args_seen.add(tool_idx)
                if tool_idx not in self.tool_calls_initialized:
                    arguments = "" if tool_idx in self.xai_args_seen else str(item.get("arguments") or "")
                    delta_tool_calls = [{
                        "index": tool_idx,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": item.get("name", ""), "arguments": arguments},
                    }]
                    self.tool_calls_initialized.add(tool_idx)
                    self.saw_tool_calls = True
        elif event_type == "response.output_text.delta":
            delta_text = str(event.get("delta", ""))
        elif event_type in {"response.completed", "response.incomplete"}:
            self.terminal_response = True
            completed = event.get("response", {}) or {}
            normalized_usage = _xai_usage(completed) if isinstance(completed.get("usage"), dict) else None
            if normalized_usage is not None:
                native_usage = completed["usage"]
                if not all(type(native_usage.get(key)) is int and native_usage[key] >= 0 for key in ("input_tokens", "output_tokens")):
                    normalized_usage = None
                else:
                    details = native_usage.get("input_tokens_details")
                    if not (isinstance(details, dict) and type(details.get("cached_tokens")) is int and details["cached_tokens"] >= 0):
                        details = None
                    normalized_usage = _coerce_openai_usage({**normalized_usage, "prompt_tokens_details": details})
            self.stream_usage = normalized_usage
            if self.saw_tool_calls:
                finish_reason = "tool_calls"
            else:
                status = completed.get("status")
                finish_reason = "stop" if status == "completed" else None
                incomplete = completed.get("incomplete_details")
                if isinstance(incomplete, dict):
                    finish_reason = _map_finish_reason(incomplete.get("reason")) or finish_reason
                finish_reason = finish_reason or "stop"
            self.stream_finish_reason = finish_reason
        elif event_type in {"response.failed", "error"}:
            error = event.get("error") or (event.get("response") or {}).get("error") or {}
            message = error.get("message") or "xAI Responses stream failed"
            raise VertexAPIError(502, str(message), code=error.get("code"), raw=event, stage="provider_sse_error", upstream_status=self.upstream_status)
        parsed = self._event_dict(
            delta_text=delta_text,
            finish_reason=finish_reason,
            usage=normalized_usage,
            delta_tool_calls=delta_tool_calls,
            delta_reasoning_items=delta_reasoning_items,
        )
        return [parsed] if parsed is not None else []


async def _iter_sse_payloads(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    data_lines: list[str] = []
    async for line in response.aiter_lines():
        if line == "":
            if not data_lines:
                continue
            raw = "\n".join(data_lines)
            data_lines.clear()
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict):
                yield payload
            continue
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].removeprefix(" ")
        if data == "[DONE]":
            data_lines.clear()
            break
        data_lines.append(data)
    if data_lines:
        try:
            payload = json.loads("\n".join(data_lines))
        except (TypeError, ValueError):
            return
        if isinstance(payload, dict):
            yield payload


def _usage_from_shape(usage: Any) -> NormalizedUsage | None:
    if not isinstance(usage, dict):
        return None
    try:
        return NormalizedUsage(
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            total_tokens=int(usage.get("total_tokens", 0) or 0),
        )
    except (TypeError, ValueError):
        return None


async def iter_foundry_chat_events(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    **optional_params: Any,
) -> AsyncIterator[dict[str, Any]]:
    context, protocol, registration, auth, handler = await _prepare_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=True,
        transport=transport,
    )
    stream = None
    completion_stream = None
    try:
        body = _legacy_body(context, protocol, messages, True, optional_params)
        if protocol == _OPENAI_CHAT_TARGET:
            client = _openai_sdk_client(
                api_base=registration.api_base_factory(context),
                auth=auth,
                handler=handler,
            )
            stream = await litellm.acompletion(
                **_openai_chat_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    client=client,
                    body=body,
                )
            )
        elif protocol in {_OPENAI_RESPONSES_TARGET, _XAI_RESPONSES_TARGET}:
            stream = await litellm.aresponses(
                **_responses_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    handler=handler,
                    body=body,
                )
            )
        elif protocol == _ANTHROPIC_TARGET:
            anthropic_messages, max_tokens, anthropic_optional = _anthropic_request_parts(body)
            stream = await litellm.anthropic_messages(
                **_anthropic_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    handler=handler,
                    messages=anthropic_messages,
                    max_tokens=max_tokens,
                    stream=True,
                    optional_params=anthropic_optional,
                )
            )
        else:
            stream = await litellm.acompletion(
                **_google_call_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    handler=handler,
                    body=body,
                    stream=True,
                )
            )
            make_call = getattr(stream, "make_call", None)
            if make_call is None:
                raise VertexAPIError(502, "Foundry Google streaming did not return a stream factory.", code="bad_gateway")
            completion_stream = await make_call(client=handler)
        response = handler.last_response
        content_type = response.headers.get("content-type", "") if response is not None else ""
        if response is None or not 200 <= response.status_code < 300 or not content_type.lower().startswith("text/event-stream"):
            raise VertexAPIError(502, "Foundry did not return a native event stream.", code="bad_gateway")
        normalizer = _FoundryStreamNormalizer(
            protocol=protocol,
            messages=messages,
            max_tokens=optional_params.get("max_tokens"),
            upstream_status=response.status_code,
        )
        usage_recorded = False
        async for payload in _iter_sse_payloads(response):
            for event in normalizer.feed(payload):
                usage = _usage_from_shape(event.get("usage"))
                if usage is not None and not usage_recorded:
                    handler.record_usage(usage)
                    usage_recorded = True
                yield event
        for event in normalizer.finish():
            usage = _usage_from_shape(event.get("usage"))
            if usage is not None and not usage_recorded:
                handler.record_usage(usage)
                usage_recorded = True
            yield event
    except VertexAPIError:
        raise
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        if completion_stream is not None:
            aclose = getattr(completion_stream, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()
        if stream is not None:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()
        await close_litellm_handler(handler)


class NativeFoundryChatClient:
    """Legacy Foundry chat-client interface backed by LiteLLM native protocol dispatch."""

    provider_name = "foundry"

    def __init__(
        self,
        *,
        upstream_client: Any,
        accounting: Any,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.upstream_client = upstream_client
        self.accounting = accounting
        self.transport = transport

    async def generate(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        resolved_config: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        return await run_foundry_chat(
            chat_client=self.upstream_client,
            resolved_config=resolved_config,
            provider_model=model,
            accounting=self.accounting,
            messages=messages,
            transport=self.transport,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            reasoning_effort=reasoning_effort,
        )

    def stream_chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        resolved_config: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        **_: Any,
    ) -> AsyncIterator[dict[str, Any]]:
        return iter_foundry_chat_events(
            chat_client=self.upstream_client,
            resolved_config=resolved_config,
            provider_model=model,
            accounting=self.accounting,
            messages=messages,
            transport=self.transport,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            reasoning_effort=reasoning_effort,
        )
