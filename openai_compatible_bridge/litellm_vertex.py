"""LiteLLM native Chat Completions path for Vertex generateContent and MaaS models."""

from __future__ import annotations

import copy
import json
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
    NormalizedUsage,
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
from openai_compatible_bridge.core.provider_adapter import parse_vertex_usage
import openai_compatible_bridge.providers.vertex as vertex_provider
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers.vertex import (
    HTTP_TIMEOUT_SECONDS,
    GoogleAccessTokenProvider,
    VertexAPIError,
    VertexChatClient,
    _coerce_openai_usage,
    _extract_message_text,
    _map_finish_reason,
    _parse_stream_chunk,
    _prompt_feedback_block_reason,
)

_NATIVE_PROVIDER = "vertex"
_GENERATE_TRANSPORT_TARGET = "google_generate_content"
_OPENAPI_TRANSPORT_TARGET = "openai_chat_completions"
_CHAT_ENDPOINT = "/v1/chat/completions"
_GENERATE_LITELLM_PROVIDER = "vertex_ai"
_OPENAPI_LITELLM_PROVIDER = "custom_openai"
_PLACEHOLDER_API_KEY = "vertex-maas-adc"
_AUTH_STRIP_HEADERS = ("authorization", "x-api-key", "x-goog-api-key")


def _token_provider(context: LiteLLMRequestContext) -> GoogleAccessTokenProvider:
    provider = getattr(context.upstream_client, "token_provider", None)
    return provider if provider is not None else GoogleAccessTokenProvider()


def _cfg(context: LiteLLMRequestContext) -> dict[str, Any]:
    return dict(context.resolved_config or {})


def _location(context: LiteLLMRequestContext) -> str:
    return str(_cfg(context).get("location") or vertex_provider.VERTEX_LOCATION)


def _generate_wire_model(context: LiteLLMRequestContext) -> str:
    return str(_cfg(context).get("vertex_model", context.provider_model))


def _generate_base_model(context: LiteLLMRequestContext) -> str:
    wire_model = _generate_wire_model(context)
    return wire_model if "gemini" in wire_model.lower() else "gemini"


def _openapi_wire_model(context: LiteLLMRequestContext) -> str:
    cfg = _cfg(context)
    return str(cfg.get("openapi_model") or cfg.get("vertex_model") or context.provider_model)


def _generate_api_base_factory(context: LiteLLMRequestContext) -> str:
    location = _location(context)
    project = _token_provider(context).project_id
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return (
        f"https://{host}/"
        f"v1/projects/{project}/locations/{location}/"
        f"publishers/google/models/{_generate_wire_model(context)}"
    )


def _openapi_api_base_factory(context: LiteLLMRequestContext) -> str:
    location = _location(context)
    project = _token_provider(context).project_id
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return (
        f"https://{host}/"
        f"v1/projects/{project}/locations/{location}/endpoints/openapi"
    )


async def _generate_auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
    token = await _token_provider(context).get_token()
    return LiteLLMAuthMaterial(
        headers={"Authorization": f"Bearer {token}"},
        api_key=None,
        secret=token,
        strip_header_names=_AUTH_STRIP_HEADERS,
    )


async def _openapi_auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
    token = await _token_provider(context).get_token()
    return LiteLLMAuthMaterial(
        headers={"Authorization": f"Bearer {token}"},
        api_key=_PLACEHOLDER_API_KEY,
        secret=token,
        strip_header_names=_AUTH_STRIP_HEADERS,
    )


def _vertex_client_factory(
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


def _find_httpx_transport_error(exc: Exception) -> httpx.RequestError | None:
    pending: list[BaseException] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, httpx.RequestError):
            return current
        for nested in (current.__cause__, current.__context__):
            if nested is not None:
                pending.append(nested)
    return None


def _vertex_error_mapper(
    exc: Exception,
    token: str,
    handler: MeteredLiteLLMHTTPHandler,
) -> Exception:
    transport_error = _find_httpx_transport_error(exc)
    if isinstance(transport_error, httpx.TimeoutException):
        return VertexAPIError(504, f"Vertex AI request timed out: {transport_error}", code="timeout")
    if transport_error is not None:
        return VertexAPIError(502, f"Vertex AI connection error: {transport_error}", code="connection_error")
    return map_litellm_error(
        exc,
        provider=_NATIVE_PROVIDER,
        token=token,
        handler=handler,
        error_factory=VertexAPIError,
        provider_label="Vertex AI",
    )


def _build_generate_registration() -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_NATIVE_PROVIDER,
        transport_target=_GENERATE_TRANSPORT_TARGET,
        litellm_provider=_GENERATE_LITELLM_PROVIDER,
        dispatch_model=namespaced_dispatch_model(_NATIVE_PROVIDER, _GENERATE_TRANSPORT_TARGET),
        supported_endpoints=(_CHAT_ENDPOINT,),
        native_streaming=True,
        api_base_factory=_generate_api_base_factory,
        auth_hook=_generate_auth_hook,
        client_factory=_vertex_client_factory,
        cost_classification="metered",
        state_policy="vertex_generate_content_wire_compatible",
        error_mapper=_vertex_error_mapper,
        litellm_mode="chat",
    )


def _build_openapi_registration() -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_NATIVE_PROVIDER,
        transport_target=_OPENAPI_TRANSPORT_TARGET,
        litellm_provider=_OPENAPI_LITELLM_PROVIDER,
        dispatch_model=namespaced_dispatch_model(_NATIVE_PROVIDER, _OPENAPI_TRANSPORT_TARGET),
        supported_endpoints=(_CHAT_ENDPOINT,),
        native_streaming=False,
        api_base_factory=_openapi_api_base_factory,
        auth_hook=_openapi_auth_hook,
        client_factory=_vertex_client_factory,
        cost_classification="metered",
        state_policy="vertex_openapi_chat_completions_wire_compatible",
        error_mapper=_vertex_error_mapper,
        litellm_mode="chat",
    )


def _register_generate_chat() -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_NATIVE_PROVIDER, _GENERATE_TRANSPORT_TARGET)
    except KeyError:
        return register_litellm_provider(_build_generate_registration())


def _register_openapi_chat() -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_NATIVE_PROVIDER, _OPENAPI_TRANSPORT_TARGET)
    except KeyError:
        return register_litellm_provider(_build_openapi_registration())


VERTEX_GENERATE_CHAT_REGISTRATION = _register_generate_chat()
VERTEX_OPENAPI_CHAT_REGISTRATION = _register_openapi_chat()


def vertex_request_context(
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


def _registration_for(context: LiteLLMRequestContext) -> LiteLLMProviderRegistration:
    target = (
        _OPENAPI_TRANSPORT_TARGET
        if _cfg(context).get("api") == "openapiChatCompletions"
        else _GENERATE_TRANSPORT_TARGET
    )
    return get_litellm_provider_registration(_NATIVE_PROVIDER, target)


def _generate_content_body(
    context: LiteLLMRequestContext,
    messages: list[dict[str, Any]],
    optional_params: Mapping[str, Any],
) -> dict[str, Any]:
    cfg = _cfg(context)
    return VertexChatClient._build_request_body(
        messages=copy.deepcopy(messages),
        max_tokens=optional_params.get("max_tokens"),
        temperature=optional_params.get("temperature"),
        top_p=optional_params.get("top_p"),
        stop=optional_params.get("stop"),
        thinking_budget=cfg.get("thinking_budget"),
        response_format=optional_params.get("response_format"),
        tools=optional_params.get("tools"),
        tool_choice=optional_params.get("tool_choice"),
    )


def _openapi_body(
    context: LiteLLMRequestContext,
    messages: list[dict[str, Any]],
    optional_params: Mapping[str, Any],
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": _openapi_wire_model(context),
        "messages": copy.deepcopy(messages),
        "stream": False,
    }
    for key in ("max_tokens", "temperature", "top_p", "stop", "response_format", "tools", "tool_choice"):
        value = optional_params.get(key)
        if value is not None:
            body[key] = copy.deepcopy(value)
    return body


def _generate_completion_kwargs(
    *,
    context: LiteLLMRequestContext,
    handler: MeteredLiteLLMHTTPHandler,
    messages: list[dict[str, Any]],
    stream: bool,
    optional_params: Mapping[str, Any],
) -> dict[str, Any]:
    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _GENERATE_TRANSPORT_TARGET)
    return {
        "model": registration.dispatch_model,
        "messages": [{"role": "user", "content": "."}],
        "stream": stream,
        "custom_llm_provider": _GENERATE_LITELLM_PROVIDER,
        "base_model": _generate_base_model(context),
        "vertex_project": _token_provider(context).project_id,
        "vertex_location": _location(context),
        "api_base": registration.api_base_factory(context),
        "extra_body": _generate_content_body(context, messages, optional_params),
        "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        "client": handler,
        "num_retries": 0,
    }


def _openapi_sdk_client(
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


def _openapi_completion_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    client: AsyncOpenAI,
    messages: list[dict[str, Any]],
    optional_params: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "model": registration.dispatch_model,
        "messages": copy.deepcopy(messages),
        "stream": False,
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "extra_body": _openapi_body(context, messages, optional_params),
        "model_info": {"supported_endpoints": list(registration.supported_endpoints)},
        "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        "client": client,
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


def _generate_usage_shape(payload: Mapping[str, Any]) -> dict[str, int]:
    usage_meta = payload.get("usageMetadata") if isinstance(payload.get("usageMetadata"), dict) else {}
    return {
        "prompt_tokens": int(usage_meta.get("promptTokenCount", 0) or 0),
        "completion_tokens": int(usage_meta.get("candidatesTokenCount", 0) or 0),
        "total_tokens": int(usage_meta.get("totalTokenCount", 0) or 0),
    }


def _normalize_generate_payload(payload: Any, messages: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise VertexAPIError(502, "Invalid JSON from Vertex AI: non-object payload", code="bad_gateway")
    candidates = payload.get("candidates", [])
    if not isinstance(candidates, list) or not candidates:
        if _prompt_feedback_block_reason(payload):
            return {
                "text": "",
                "finish_reason": "content_filter",
                "usage": _generate_usage_shape(payload),
            }
        raise VertexAPIError(502, "Malformed Vertex AI response: no candidates", code="bad_gateway")
    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    content_obj = candidate.get("content", {}) if isinstance(candidate.get("content"), dict) else {}
    parts_list = content_obj.get("parts", []) or []
    used_call_ids = {
        str(call["id"])
        for message in messages
        for call in message.get("tool_calls") or []
        if isinstance(call, dict) and call.get("id")
    }
    text_out, tool_calls, tool_finish = VertexChatClient._parse_candidate_parts(
        parts_list,
        used_call_ids=used_call_ids,
    )
    finish_reason = tool_finish or _map_finish_reason(candidate.get("finishReason", "STOP"))
    result: dict[str, Any] = {
        "text": text_out,
        "finish_reason": finish_reason,
        "usage": _generate_usage_shape(payload),
    }
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def _normalize_openapi_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise VertexAPIError(502, "Invalid JSON from Vertex AI: non-object payload", code="bad_gateway")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise VertexAPIError(502, "Malformed Vertex AI response: missing choices[]", code="bad_gateway")
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message", {}) if isinstance(choice.get("message"), dict) else {}
    content = message.get("content", "")
    text_out = _extract_message_text(content)
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else None
    finish_reason = choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
    result: dict[str, Any] = {
        "text": text_out if text_out or not tool_calls else None,
        "finish_reason": finish_reason,
        "usage": _coerce_openai_usage(payload.get("usage") if isinstance(payload, dict) else None),
    }
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


async def run_vertex_chat(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    **optional_params: Any,
) -> dict[str, Any]:
    context = vertex_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=False,
        transport=transport,
    )
    registration = _registration_for(context)
    ensure_litellm_model_registered(registration)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    try:
        if registration.transport_target == _OPENAPI_TRANSPORT_TARGET:
            client = _openapi_sdk_client(
                api_base=registration.api_base_factory(context),
                auth=auth,
                handler=handler,
            )
            await litellm.acompletion(
                **_openapi_completion_kwargs(
                    registration=registration,
                    context=context,
                    auth=auth,
                    client=client,
                    messages=messages,
                    optional_params=optional_params,
                )
            )
        else:
            await litellm.acompletion(
                **_generate_completion_kwargs(
                    context=context,
                    handler=handler,
                    messages=messages,
                    stream=False,
                    optional_params=optional_params,
                )
            )
        payload = _successful_wire_payload(handler)
        if payload is _WIRE_PAYLOAD_MISSING:
            raise VertexAPIError(502, "Vertex AI returned a malformed successful response.", code="bad_gateway")
        if registration.transport_target == _OPENAPI_TRANSPORT_TARGET:
            normalized = _normalize_openapi_payload(payload)
        else:
            normalized = _normalize_generate_payload(payload, messages)
        handler.record_usage(parse_vertex_usage(payload, "chat"))
        return normalized
    except VertexAPIError:
        raise
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        payload = _successful_wire_payload(handler)
        if payload is not _WIRE_PAYLOAD_MISSING:
            try:
                normalized = (
                    _normalize_openapi_payload(payload)
                    if registration.transport_target == _OPENAPI_TRANSPORT_TARGET
                    else _normalize_generate_payload(payload, messages)
                )
            except VertexAPIError:
                pass
            else:
                handler.record_usage(parse_vertex_usage(payload, "chat"))
                return normalized
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        await close_litellm_handler(handler)


async def iter_vertex_chat_events(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    **optional_params: Any,
) -> AsyncIterator[dict[str, Any]]:
    probe_context = vertex_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=True,
        transport=transport,
    )
    if _cfg(probe_context).get("api") == "openapiChatCompletions" or optional_params.get("tools") is not None:
        result = await run_vertex_chat(
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            messages=messages,
            transport=transport,
            **optional_params,
        )
        buffered: dict[str, Any] = {
            "delta_text": result.get("text") or "",
            "finish_reason": result.get("finish_reason", "stop"),
            "usage": result.get("usage"),
        }
        if result.get("tool_calls"):
            buffered["delta_tool_calls"] = result["tool_calls"]
        yield buffered
        return

    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _GENERATE_TRANSPORT_TARGET)
    context = probe_context
    ensure_litellm_model_registered(registration)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    stream_wrapper = None
    completion_stream = None
    try:
        stream_wrapper = await litellm.acompletion(
            **_generate_completion_kwargs(
                context=context,
                handler=handler,
                messages=messages,
                stream=True,
                optional_params=optional_params,
            )
        )
        make_call = getattr(stream_wrapper, "make_call", None)
        if make_call is None:
            raise VertexAPIError(502, "Vertex AI streaming did not return a stream factory.", code="bad_gateway")
        completion_stream = await make_call(client=handler)
        response = handler.last_response
        if response is None:
            raise VertexAPIError(502, "Vertex AI streaming did not expose a wire response.", code="bad_gateway")
        terminal_usage: NormalizedUsage | None = None
        async for line in response.aiter_lines():
            if not line:
                continue
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload = stripped[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                chunk = json.loads(payload)
            except (ValueError, TypeError):
                continue
            delta_text, finish_reason, usage = _parse_stream_chunk(chunk)
            chunk_usage = parse_vertex_usage(chunk, "chat")
            if chunk_usage is not None:
                terminal_usage = chunk_usage
            yield {
                "delta_text": delta_text,
                "finish_reason": finish_reason,
                "usage": usage,
            }
        if terminal_usage is not None:
            handler.record_usage(terminal_usage)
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
        if stream_wrapper is not None:
            aclose = getattr(stream_wrapper, "aclose", None)
            if aclose is not None:
                with suppress(Exception):
                    await aclose()
        await close_litellm_handler(handler)


class NativeVertexChatClient:
    """Legacy Vertex chat-client interface backed by LiteLLM native dispatch."""

    provider_name = "vertex"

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
        return await run_vertex_chat(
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
        return iter_vertex_chat_events(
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
