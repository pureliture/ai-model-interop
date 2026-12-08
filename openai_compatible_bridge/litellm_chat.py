"""LiteLLM native Chat Completions path for generic OpenAI-compatible upstreams."""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from typing import Any

import httpx
import litellm
from openai import AsyncOpenAI

from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
)
from openai_compatible_bridge.core.litellm_errors import map_litellm_error
from openai_compatible_bridge.core.litellm_http import (
    MeteredLiteLLMHTTPHandler,
    close_litellm_handler,
)
from openai_compatible_bridge.core.litellm_registry import (
    LiteLLMAuthMaterial,
    LiteLLMProviderRegistration,
    LiteLLMRequestContext,
    ensure_litellm_model_registered,
    get_litellm_provider_registration,
    namespaced_dispatch_model,
    register_litellm_provider,
)
from openai_compatible_bridge.core.provider_adapter import parse_openai_compat_usage
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers.openai_compatible import (
    HTTP_TIMEOUT_SECONDS,
    _resolve_api_key,
    _resolve_base_url,
    _resolve_extra_headers,
)
from openai_compatible_bridge.providers.vertex import (
    VertexAPIError,
    _coerce_openai_usage,
    _extract_message_text,
)

_NATIVE_PROVIDER = "openai_compat"
_TRANSPORT_TARGET = "openai_chat_completions"
_CHAT_ENDPOINT = "/v1/chat/completions"

# LiteLLM 1.111.1 reserves exact `openai_like` chat routing for embeddings;
# `custom_openai` is its generic OpenAI-compatible Chat Completions route.
_LITELLM_PROVIDER = "custom_openai"
_PLACEHOLDER_API_KEY = "openai-compatible-no-key"
_OPTIONAL_PARAM_KEYS = (
    "max_tokens",
    "temperature",
    "top_p",
    "stop",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
)


def _openai_compatible_api_base_factory(context: LiteLLMRequestContext) -> str:
    return _resolve_base_url(context.resolved_config)


async def _openai_compatible_auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
    cfg = dict(context.resolved_config or {})
    api_key = _resolve_api_key(cfg)
    headers = _resolve_extra_headers(cfg)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return LiteLLMAuthMaterial(
        headers=headers,
        api_key=_PLACEHOLDER_API_KEY,
        secret=api_key or "",
        strip_header_names=("authorization", "x-api-key", "x-goog-api-key"),
    )


def _openai_compatible_client_factory(
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
) -> MeteredLiteLLMHTTPHandler:
    return MeteredLiteLLMHTTPHandler(
        accounting=context.accounting,
        provider=_NATIVE_PROVIDER,
        strip_header_names=auth.strip_header_names,
        inject_headers=auth.headers,
        timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        ssl_verify=build_tls_verify(),
        transport=context.transport,
    )


def _openai_compatible_error_mapper(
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
        provider_label="OpenAI-compat",
    )


def _build_openai_compatible_chat_registration() -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_NATIVE_PROVIDER,
        transport_target=_TRANSPORT_TARGET,
        litellm_provider=_LITELLM_PROVIDER,
        dispatch_model=namespaced_dispatch_model(_NATIVE_PROVIDER, _TRANSPORT_TARGET),
        supported_endpoints=(_CHAT_ENDPOINT,),
        native_streaming=True,
        api_base_factory=_openai_compatible_api_base_factory,
        auth_hook=_openai_compatible_auth_hook,
        client_factory=_openai_compatible_client_factory,
        cost_classification="metered",
        state_policy="chat_completions_wire_compatible",
        error_mapper=_openai_compatible_error_mapper,
        litellm_mode="chat",
    )


def _register_openai_compatible_chat() -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_NATIVE_PROVIDER, _TRANSPORT_TARGET)
    except KeyError:
        return register_litellm_provider(_build_openai_compatible_chat_registration())


OPENAI_COMPATIBLE_CHAT_REGISTRATION = _register_openai_compatible_chat()


def openai_compatible_request_context(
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


def _plain_model_data(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="python", exclude_none=True)
    if isinstance(value, dict):
        return {key: _plain_model_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_model_data(item) for item in value]
    return value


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


def _completion_call_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    client: AsyncOpenAI,
    messages: list[dict[str, Any]],
    stream: bool,
    optional_params: Mapping[str, Any],
) -> dict[str, Any]:
    extra_body: dict[str, Any] = {"model": context.provider_model}
    if not stream:
        extra_body["stream"] = False
    if optional_params.get("reasoning_effort") is not None:
        extra_body["reasoning_effort"] = optional_params["reasoning_effort"]
    extra_headers = {
        name: value for name, value in dict(auth.headers).items()
        if name.lower() != "authorization"
    }
    kwargs: dict[str, Any] = {
        "model": registration.dispatch_model,
        "messages": copy.deepcopy(messages),
        "stream": stream,
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "extra_headers": extra_headers,
        "extra_body": extra_body,
        "model_info": {"supported_endpoints": list(registration.supported_endpoints)},
        "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        "client": client,
        "num_retries": 0,
    }
    if stream:
        kwargs["stream_options"] = {"include_usage": True}
    for key in _OPTIONAL_PARAM_KEYS:
        value = optional_params.get(key)
        if value is not None:
            kwargs[key] = copy.deepcopy(value)
    return kwargs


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


def _legacy_usage_shape(payload: Mapping[str, Any]) -> dict[str, int]:
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    normalized = _coerce_openai_usage(usage)
    return {
        "prompt_tokens": normalized["prompt_tokens"],
        "completion_tokens": normalized["completion_tokens"],
        "total_tokens": normalized["total_tokens"],
    }


def _normalize_completion_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise VertexAPIError(502, "Malformed OpenAI-compat response: non-object payload", code="bad_gateway")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise VertexAPIError(502, "Malformed OpenAI-compat response: missing choices[]", code="bad_gateway")
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else None
    content = message.get("content")
    if tool_calls:
        text = _extract_message_text(content) if content is not None else ""
        finish_reason = choice.get("finish_reason") or "tool_calls"
        text = text if text else None
    else:
        text = _extract_message_text(content or "")
        finish_reason = choice.get("finish_reason") or "stop"
    return {
        "text": text,
        "tool_calls": tool_calls if tool_calls else None,
        "finish_reason": finish_reason,
        "usage": _legacy_usage_shape(payload),
    }


def _normalize_stream_chunk(payload: Any) -> dict[str, Any]:
    payload = payload if isinstance(payload, dict) else {}
    choices = payload.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
    content = delta.get("content")
    raw_tool_calls = delta.get("tool_calls")
    usage = payload.get("usage")
    normalized_usage = None
    if isinstance(usage, dict):
        coerced = _coerce_openai_usage(usage)
        normalized_usage = {
            "prompt_tokens": coerced["prompt_tokens"],
            "completion_tokens": coerced["completion_tokens"],
            "total_tokens": coerced["total_tokens"],
        }
    return {
        "delta_text": _extract_message_text(content) if content is not None else "",
        "delta_tool_calls": raw_tool_calls if isinstance(raw_tool_calls, list) and raw_tool_calls else None,
        "finish_reason": choice.get("finish_reason"),
        "usage": normalized_usage,
    }


async def run_openai_compatible_chat(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    **optional_params: Any,
) -> dict[str, Any]:
    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _TRANSPORT_TARGET)
    context = openai_compatible_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=False,
        transport=transport,
    )
    ensure_litellm_model_registered(registration)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    try:
        client = _openai_sdk_client(
            api_base=registration.api_base_factory(context),
            auth=auth,
            handler=handler,
        )
        await litellm.acompletion(
            **_completion_call_kwargs(
                registration=registration,
                context=context,
                auth=auth,
                client=client,
                messages=messages,
                stream=False,
                optional_params=optional_params,
            )
        )
        payload = _successful_wire_payload(handler)
        if payload is _WIRE_PAYLOAD_MISSING:
            raise VertexAPIError(502, "OpenAI-compat returned a malformed successful response.", code="bad_gateway")
        normalized = _normalize_completion_payload(payload)
        handler.record_usage(parse_openai_compat_usage(payload, "chat"))
        return normalized
    except VertexAPIError:
        raise
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        payload = _successful_wire_payload(handler)
        if payload is not _WIRE_PAYLOAD_MISSING:
            try:
                normalized = _normalize_completion_payload(payload)
            except VertexAPIError:
                pass
            else:
                handler.record_usage(parse_openai_compat_usage(payload, "chat"))
                return normalized
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        await close_litellm_handler(handler)


async def iter_openai_compatible_chat_events(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    **optional_params: Any,
) -> AsyncIterator[dict[str, Any]]:
    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _TRANSPORT_TARGET)
    context = openai_compatible_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=True,
        transport=transport,
    )
    ensure_litellm_model_registered(registration)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    stream = None
    try:
        client = _openai_sdk_client(
            api_base=registration.api_base_factory(context),
            auth=auth,
            handler=handler,
        )
        stream = await litellm.acompletion(
            **_completion_call_kwargs(
                registration=registration,
                context=context,
                auth=auth,
                client=client,
                messages=messages,
                stream=True,
                optional_params=optional_params,
            )
        )
        terminal_usage = None
        async for chunk in stream:
            payload = _plain_model_data(chunk)
            usage = parse_openai_compat_usage(payload, "chat") if isinstance(payload, dict) else None
            if usage is not None:
                terminal_usage = usage
            yield _normalize_stream_chunk(payload)
        if terminal_usage is not None:
            handler.record_usage(terminal_usage)
    except VertexAPIError:
        raise
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        if stream is not None:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()
        await close_litellm_handler(handler)


class NativeOpenAICompatibleChatClient:
    """Legacy chat-client interface backed by LiteLLM native acompletion."""

    provider_name = "openai_compatible"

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
        return await run_openai_compatible_chat(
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
        return iter_openai_compatible_chat_events(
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
