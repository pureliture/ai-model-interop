"""LiteLLM native Chat Completions transport for Ollama `/api/chat`."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from typing import Any

import httpx
import litellm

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
from openai_compatible_bridge.core.provider_adapter import parse_ollama_usage
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers import ollama as ollama_provider
from openai_compatible_bridge.providers.ollama import (
    OllamaStreamPostprocessor,
    _json_schema_from_response_format,
    _ollama_format_from_response_format,
    _ollama_think_from_reasoning,
    _postprocess_ollama_completion_payload,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError

_NATIVE_PROVIDER = "ollama"
_TRANSPORT_TARGET = "ollama_chat"
_CHAT_ENDPOINT = "/v1/chat/completions"
_LITELLM_PROVIDER = "ollama_chat"
_AUTH_STRIP_HEADERS = ("authorization", "x-api-key", "x-goog-api-key")


_WIRE_TIMEOUT_UNSET = object()


class OllamaMeteredLiteLLMHTTPHandler(MeteredLiteLLMHTTPHandler):
    """Metered handler that preserves the bridge timeout object past LiteLLM coercion."""

    wire_timeout: httpx.Timeout | object = _WIRE_TIMEOUT_UNSET

    async def post(
        self,
        url: str,
        data: dict | str | bytes | None = None,
        json: dict | None = None,
        params: dict | None = None,
        headers: dict | None = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
        logging_obj: Any | None = None,
        files: Any | None = None,
        content: Any | None = None,
    ) -> httpx.Response:
        if self.wire_timeout is not _WIRE_TIMEOUT_UNSET:
            timeout = self.wire_timeout
        return await super().post(
            url,
            data=data,
            json=json,
            params=params,
            headers=headers,
            timeout=timeout,
            stream=stream,
            logging_obj=logging_obj,
            files=files,
            content=content,
        )


def _ollama_api_base_factory(context: LiteLLMRequestContext) -> str:
    base_url = getattr(context.upstream_client, "base_url", None) or ollama_provider.OLLAMA_BASE_URL
    return str(base_url).rstrip("/")


async def _ollama_auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
    return LiteLLMAuthMaterial(headers={}, api_key=None, secret="", strip_header_names=_AUTH_STRIP_HEADERS)


def _ollama_client_factory(
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
) -> MeteredLiteLLMHTTPHandler:
    return OllamaMeteredLiteLLMHTTPHandler(
        accounting=context.accounting,
        provider=_NATIVE_PROVIDER,
        strip_header_names=auth.strip_header_names,
        inject_headers=auth.headers,
        timeout=httpx.Timeout(ollama_provider.HTTP_TIMEOUT_SECONDS),
        ssl_verify=build_tls_verify(),
        transport=context.transport,
    )


def _find_httpx_transport_error(exc: Exception) -> httpx.RequestError | None:
    """Unwrap LiteLLM/Ollama exception nesting to the originating httpx request error."""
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


def _ollama_error_mapper(
    exc: Exception,
    token: str,
    handler: MeteredLiteLLMHTTPHandler,
) -> Exception:
    transport_error = _find_httpx_transport_error(exc)
    if isinstance(transport_error, httpx.TimeoutException):
        return VertexAPIError(504, f"Ollama request timed out: {transport_error}", code="timeout")
    if transport_error is not None:
        return VertexAPIError(502, f"Ollama connection error: {transport_error}", code="connection_error")
    return map_litellm_error(
        exc,
        provider=_NATIVE_PROVIDER,
        token=token,
        handler=handler,
        error_factory=VertexAPIError,
        provider_label="Ollama",
    )


def _build_ollama_chat_registration() -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_NATIVE_PROVIDER,
        transport_target=_TRANSPORT_TARGET,
        litellm_provider=_LITELLM_PROVIDER,
        dispatch_model=namespaced_dispatch_model(_NATIVE_PROVIDER, _TRANSPORT_TARGET),
        supported_endpoints=(_CHAT_ENDPOINT,),
        native_streaming=True,
        api_base_factory=_ollama_api_base_factory,
        auth_hook=_ollama_auth_hook,
        client_factory=_ollama_client_factory,
        cost_classification="metered",
        state_policy="ollama_native_postprocessed",
        error_mapper=_ollama_error_mapper,
        litellm_mode="chat",
    )


def _register_ollama_chat() -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_NATIVE_PROVIDER, _TRANSPORT_TARGET)
    except KeyError:
        return register_litellm_provider(_build_ollama_chat_registration())


OLLAMA_CHAT_REGISTRATION = _register_ollama_chat()


def ollama_request_context(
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


def _validated_think(
    *,
    reasoning_effort: str | None,
    reasoning: dict[str, Any] | None,
) -> bool | str | None:
    return _ollama_think_from_reasoning(
        reasoning_effort=reasoning_effort,
        reasoning=reasoning,
    )


def _request_timeout(timeout_seconds: float | None) -> httpx.Timeout:
    if timeout_seconds is None:
        return httpx.Timeout(ollama_provider.HTTP_TIMEOUT_SECONDS)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise VertexAPIError(400, "timeout_seconds must be finite and positive", code="invalid_request")
    return httpx.Timeout(timeout_seconds)


def _completion_call_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    handler: MeteredLiteLLMHTTPHandler,
    messages: list[dict[str, Any]],
    stream: bool,
    think: bool | str | None,
    request_timeout: httpx.Timeout,
    optional_params: Mapping[str, Any],
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": registration.dispatch_model,
        "messages": copy.deepcopy(messages),
        "stream": stream,
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "extra_headers": dict(auth.headers),
        "extra_body": {"model": context.provider_model},
        "model_info": {"supported_endpoints": list(registration.supported_endpoints)},
        "timeout": request_timeout,
        "client": handler,
        "num_retries": 0,
    }
    if think is not None:
        kwargs["think"] = think
    response_format = optional_params.get("response_format")
    if response_format is not None:
        kwargs["response_format"] = copy.deepcopy(response_format)
    for key in ("max_tokens", "temperature", "top_p"):
        value = optional_params.get(key)
        if value is not None:
            kwargs[key] = value
    stop = optional_params.get("stop")
    if stop is not None:
        kwargs["stop"] = [stop] if isinstance(stop, str) else copy.deepcopy(stop)
    return kwargs


_WIRE_PAYLOAD_MISSING = object()


def _wire_json_payload(handler: MeteredLiteLLMHTTPHandler) -> Any:
    response = handler.last_response
    if response is None or not 200 <= response.status_code < 300:
        return _WIRE_PAYLOAD_MISSING
    try:
        return response.json()
    except Exception as exc:
        raise VertexAPIError(502, f"Invalid JSON from Ollama: {exc}", code="bad_gateway") from exc


def _completion_result_from_wire(
    handler: MeteredLiteLLMHTTPHandler,
    *,
    output_schema: dict[str, Any] | None,
) -> Any:
    payload = _wire_json_payload(handler)
    if payload is _WIRE_PAYLOAD_MISSING:
        return _WIRE_PAYLOAD_MISSING
    if not isinstance(payload, dict):
        raise VertexAPIError(502, "Invalid JSON from Ollama: top-level payload is not an object", code="bad_gateway")
    handler.record_usage(parse_ollama_usage(payload, "chat"))
    return _postprocess_ollama_completion_payload(payload, output_schema=output_schema)


async def run_ollama_chat(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    timeout_seconds: float | None = None,
    **optional_params: Any,
) -> dict[str, Any]:
    response_format = optional_params.get("response_format")
    _ollama_format_from_response_format(response_format)
    output_schema = _json_schema_from_response_format(response_format)
    think = _validated_think(
        reasoning_effort=optional_params.get("reasoning_effort"),
        reasoning=optional_params.get("reasoning"),
    )
    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _TRANSPORT_TARGET)
    context = ollama_request_context(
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
        kwargs = _completion_call_kwargs(
            registration=registration,
            context=context,
            auth=auth,
            handler=handler,
            messages=messages,
            stream=False,
            think=think,
            request_timeout=_request_timeout(timeout_seconds),
            optional_params=optional_params,
        )
        handler.wire_timeout = kwargs["timeout"]
        try:
            await litellm.acompletion(**kwargs)
        except VertexAPIError:
            raise
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
            raise
        except Exception as exc:
            result = _completion_result_from_wire(handler, output_schema=output_schema)
            if result is not _WIRE_PAYLOAD_MISSING:
                return result
            raise registration.error_mapper(exc, auth.secret, handler) from exc
        result = _completion_result_from_wire(handler, output_schema=output_schema)
        if result is _WIRE_PAYLOAD_MISSING:
            raise VertexAPIError(502, "Ollama returned a malformed successful response.", code="bad_gateway")
        return result
    finally:
        await close_litellm_handler(handler)


async def iter_ollama_chat_events(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    messages: list[dict[str, Any]],
    transport: httpx.AsyncBaseTransport | None = None,
    **optional_params: Any,
) -> AsyncIterator[dict[str, Any]]:
    response_format = optional_params.get("response_format")
    _ollama_format_from_response_format(response_format)
    output_schema = _json_schema_from_response_format(response_format)
    think = _validated_think(
        reasoning_effort=optional_params.get("reasoning_effort"),
        reasoning=optional_params.get("reasoning"),
    )
    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _TRANSPORT_TARGET)
    context = ollama_request_context(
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
        kwargs = _completion_call_kwargs(
            registration=registration,
            context=context,
            auth=auth,
            handler=handler,
            messages=messages,
            stream=True,
            think=think,
            request_timeout=_request_timeout(None),
            optional_params=optional_params,
        )
        handler.wire_timeout = kwargs["timeout"]
        stream = await litellm.acompletion(**kwargs)
        raw_response = handler.last_response
        if raw_response is None or not 200 <= raw_response.status_code < 300:
            raise VertexAPIError(502, "Ollama did not return a native chat stream.", code="bad_gateway")
        postprocessor = OllamaStreamPostprocessor(output_schema)
        async for line in raw_response.aiter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("done"):
                usage = parse_ollama_usage(data, "chat")
                if usage is not None:
                    handler.record_usage(usage)
            event = postprocessor.feed(data)
            if event is not None:
                yield event
        postprocessor.ensure_complete()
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


class NativeOllamaChatClient:
    """Legacy ollama chat-client interface backed by LiteLLM `/api/chat` transport."""

    provider_name = "ollama"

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

    def parse_usage(self, payload: Any, endpoint: str) -> Any:
        return parse_ollama_usage(payload, endpoint)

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
        reasoning_effort: str | None = None,
        reasoning: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        return await run_ollama_chat(
            chat_client=self.upstream_client,
            resolved_config=None,
            provider_model=model,
            accounting=self.accounting,
            messages=messages,
            transport=self.transport,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            reasoning=reasoning,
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
        reasoning_effort: str | None = None,
        reasoning: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        return iter_ollama_chat_events(
            chat_client=self.upstream_client,
            resolved_config=None,
            provider_model=model,
            accounting=self.accounting,
            messages=messages,
            transport=self.transport,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            reasoning=reasoning,
        )
