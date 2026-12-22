"""LiteLLM native Anthropic Messages passthrough primitives."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from typing import Any

import httpx
import litellm

from openai_compatible_bridge.core.cost_policy import PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS
from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
)
from openai_compatible_bridge.core.litellm_errors import map_litellm_error
from openai_compatible_bridge.core.litellm_http import (
    MeteredLiteLLMHTTPHandler,
    _ObservedStreamingResponse,
    close_litellm_handler,
)
from openai_compatible_bridge.core.litellm_registry import (
    LiteLLMAuthMaterial,
    LiteLLMProviderRegistration,
    LiteLLMRequestContext,
    ensure_litellm_capability_model_registered,
    get_litellm_provider_registration,
    namespaced_dispatch_model,
    register_litellm_provider,
)
from openai_compatible_bridge.core.metered_http import _observe_usage
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers.jetbrains import (
    HTTP_TIMEOUT_SECONDS,
    _grazie_headers,
    effective_jetbrains_token,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError

_ANTHROPIC_PROVIDER = "anthropic"
_JETBRAINS_PROVIDER = "jetbrains"
_ANTHROPIC_TRANSPORT_TARGET = "anthropic_messages"
_ANTHROPIC_ENDPOINT = "/v1/messages"
_CONTROL_KWARGS = {
    "model",
    "messages",
    "max_tokens",
    "stream",
    "custom_llm_provider",
    "api_base",
    "api_key",
    "extra_headers",
    "client",
    "num_retries",
}


def bare_anthropic_model(model: str) -> str:
    bare = model.strip()
    prefix = f"{_ANTHROPIC_PROVIDER}/"
    return bare[len(prefix):] if bare.startswith(prefix) else bare


def anthropic_adaptive_capability_metadata() -> dict[str, Any]:
    return {
        "mode": "chat",
        "supports_native_streaming": True,
        "supported_endpoints": [_ANTHROPIC_ENDPOINT],
        "supports_adaptive_thinking": True,
    }


def ensure_anthropic_adaptive_model_registered(model: str) -> bool:
    """upstream 실제 Claude 모델명에 adaptive-thinking capability를 등록한다."""
    return ensure_litellm_capability_model_registered(
        litellm_provider=_ANTHROPIC_PROVIDER,
        model=bare_anthropic_model(model),
        metadata=anthropic_adaptive_capability_metadata(),
        require_native_streaming=True,
    )


def _jetbrains_anthropic_api_base_factory(context: LiteLLMRequestContext) -> str:
    return str(getattr(context.upstream_client, "base_url", "")).rstrip("/")


async def _jetbrains_anthropic_auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
    token = await effective_jetbrains_token(context.upstream_client, context.resolved_config)
    cfg = context.resolved_config or {}
    headers = _grazie_headers(
        "anthropic",
        token,
        auth_mode=cfg.get("auth_mode") or getattr(context.upstream_client, "auth_mode", None),
        grazie_agent=cfg.get("grazie_agent") or getattr(context.upstream_client, "grazie_agent", None),
        anthropic_beta=(context.extra_headers or {}).get("anthropic-beta"),
        model_name=context.provider_model,
    )
    return LiteLLMAuthMaterial(
        headers=headers,
        api_key=token,
        secret=token,
        strip_header_names=("authorization", "x-api-key", "x-goog-api-key"),
    )


def _jetbrains_anthropic_client_factory(
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
) -> MeteredLiteLLMHTTPHandler:
    return MeteredLiteLLMHTTPHandler(
        accounting=context.accounting,
        provider=_JETBRAINS_PROVIDER,
        strip_header_names=auth.strip_header_names,
        inject_headers=auth.headers,
        timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        ssl_verify=build_tls_verify(),
        transport=context.transport,
    )


def _jetbrains_anthropic_error_mapper(
    exc: Exception,
    token: str,
    handler: MeteredLiteLLMHTTPHandler,
) -> Exception:
    return map_litellm_error(
        exc,
        provider=_JETBRAINS_PROVIDER,
        token=token,
        handler=handler,
        error_factory=VertexAPIError,
        provider_label="JetBrains",
    )


def _build_jetbrains_anthropic_messages_registration() -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_JETBRAINS_PROVIDER,
        transport_target=_ANTHROPIC_TRANSPORT_TARGET,
        litellm_provider=_ANTHROPIC_PROVIDER,
        dispatch_model=namespaced_dispatch_model(_JETBRAINS_PROVIDER, _ANTHROPIC_TRANSPORT_TARGET),
        supported_endpoints=(_ANTHROPIC_ENDPOINT,),
        native_streaming=True,
        api_base_factory=_jetbrains_anthropic_api_base_factory,
        auth_hook=_jetbrains_anthropic_auth_hook,
        client_factory=_jetbrains_anthropic_client_factory,
        cost_classification=PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS[_JETBRAINS_PROVIDER],
        state_policy="anthropic_messages_wire_passthrough",
        error_mapper=_jetbrains_anthropic_error_mapper,
        litellm_mode="chat",
        supports_adaptive_thinking=True,
    )


def _register_jetbrains_anthropic_messages() -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_JETBRAINS_PROVIDER, _ANTHROPIC_TRANSPORT_TARGET)
    except KeyError:
        return register_litellm_provider(_build_jetbrains_anthropic_messages_registration())


JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION = _register_jetbrains_anthropic_messages()


def anthropic_request_context(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    stream: bool,
    transport: httpx.AsyncBaseTransport | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> LiteLLMRequestContext:
    return LiteLLMRequestContext(
        upstream_client=chat_client,
        resolved_config=resolved_config,
        provider_model=bare_anthropic_model(provider_model),
        accounting=accounting,
        stream=stream,
        transport=transport if transport is not None else getattr(chat_client, "litellm_transport", None),
        extra_headers=extra_headers,
    )


def _anthropic_call_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    handler: MeteredLiteLLMHTTPHandler,
    messages: list[dict[str, Any]],
    max_tokens: int,
    stream: bool,
    optional_params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    params = dict(optional_params or {})
    conflicts = sorted(_CONTROL_KWARGS.intersection(params))
    if conflicts:
        raise ValueError(f"optional_params cannot override controlled LiteLLM arguments: {', '.join(conflicts)}")
    return {
        "model": context.provider_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "extra_headers": dict(auth.headers),
        "client": handler,
        "num_retries": 0,
        **params,
    }


async def run_anthropic_messages(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    messages: list[dict[str, Any]],
    max_tokens: int,
    optional_params: Mapping[str, Any] | None = None,
) -> Any:
    ensure_anthropic_adaptive_model_registered(context.provider_model)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    try:
        result = await litellm.anthropic_messages(
            **_anthropic_call_kwargs(
                registration=registration,
                context=context,
                auth=auth,
                handler=handler,
                messages=messages,
                max_tokens=max_tokens,
                stream=False,
                optional_params=optional_params,
            )
        )
        payload: Any = result
        raw_response = handler.last_response
        if raw_response is not None and raw_response.status_code < 400:
            try:
                payload = raw_response.json()
            except Exception:
                pass
        usage = _observe_usage(registration.bridge_provider, payload, "chat") if isinstance(payload, dict) else None
        handler.record_usage(usage)
        return result
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        await close_litellm_handler(handler)


async def iter_anthropic_messages_sse(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    messages: list[dict[str, Any]],
    max_tokens: int,
    optional_params: Mapping[str, Any] | None = None,
) -> AsyncIterator[bytes]:
    ensure_anthropic_adaptive_model_registered(context.provider_model)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    stream = None
    observed: _ObservedStreamingResponse | None = None
    try:
        stream = await litellm.anthropic_messages(
            **_anthropic_call_kwargs(
                registration=registration,
                context=context,
                auth=auth,
                handler=handler,
                messages=messages,
                max_tokens=max_tokens,
                stream=True,
                optional_params=optional_params,
            )
        )
        raw_response = handler.last_response
        content_type = raw_response.headers.get("content-type", "") if raw_response is not None else ""
        if raw_response is None or not 200 <= raw_response.status_code < 300 or not content_type.lower().startswith("text/event-stream"):
            raise VertexAPIError(502, "Upstream did not return an Anthropic Messages event stream.", code="bad_gateway")
        observed = _ObservedStreamingResponse(
            raw_response,
            handler.record_usage,
            endpoint="chat",
            provider=registration.bridge_provider,
            terminal_event_types=(),
        )
        async for chunk in observed.aiter_bytes():
            yield chunk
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
        if observed is not None:
            with suppress(Exception):
                await observed.aclose()
        await close_litellm_handler(handler)
