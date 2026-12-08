"""LiteLLM Google generateContent proxy primitives."""

from __future__ import annotations

from collections.abc import Mapping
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
from openai_compatible_bridge.core.litellm_http import MeteredLiteLLMHTTPHandler, close_litellm_handler
from openai_compatible_bridge.core.litellm_registry import (
    LiteLLMAuthMaterial,
    LiteLLMProviderRegistration,
    LiteLLMRequestContext,
    get_litellm_provider_registration,
    namespaced_dispatch_model,
    register_litellm_provider,
)
from openai_compatible_bridge.core.metered_http import _observe_usage
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers.jetbrains import (
    HTTP_TIMEOUT_SECONDS,
    JETBRAINS_GOOGLE_PATH_PREFIX,
    _grazie_headers,
    effective_jetbrains_token,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError

_JETBRAINS_PROVIDER = "jetbrains"
_GOOGLE_TRANSPORT_TARGET = "google_generate_content"
_CONTROL_KWARGS = {
    "model",
    "messages",
    "custom_llm_provider",
    "api_base",
    "api_key",
    "client",
    "num_retries",
}


def _google_api_base_suffix() -> str:
    suffix = "/models/"
    if not JETBRAINS_GOOGLE_PATH_PREFIX.endswith(suffix):
        raise ValueError("JETBRAINS_GOOGLE_PATH_PREFIX must end with /models/")
    return JETBRAINS_GOOGLE_PATH_PREFIX[: -len(suffix)]


def _jetbrains_google_api_base_factory(context: LiteLLMRequestContext) -> str:
    return f"{str(getattr(context.upstream_client, 'base_url', '')).rstrip('/')}{_google_api_base_suffix()}"


async def _jetbrains_google_auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
    token = await effective_jetbrains_token(context.upstream_client, context.resolved_config)
    cfg = context.resolved_config or {}
    headers = _grazie_headers(
        "google",
        token,
        auth_mode=cfg.get("auth_mode") or getattr(context.upstream_client, "auth_mode", None),
        grazie_agent=cfg.get("grazie_agent") or getattr(context.upstream_client, "grazie_agent", None),
    )
    return LiteLLMAuthMaterial(
        headers=headers,
        api_key=token,
        secret=token,
        strip_header_names=("authorization", "x-api-key", "x-goog-api-key"),
    )


def _jetbrains_google_client_factory(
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


def _jetbrains_google_error_mapper(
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


def _build_jetbrains_google_registration() -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_JETBRAINS_PROVIDER,
        transport_target=_GOOGLE_TRANSPORT_TARGET,
        litellm_provider="gemini",
        dispatch_model=namespaced_dispatch_model(_JETBRAINS_PROVIDER, _GOOGLE_TRANSPORT_TARGET),
        supported_endpoints=("/v1/chat/completions",),
        native_streaming=True,
        api_base_factory=_jetbrains_google_api_base_factory,
        auth_hook=_jetbrains_google_auth_hook,
        client_factory=_jetbrains_google_client_factory,
        cost_classification=PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS[_JETBRAINS_PROVIDER],
        state_policy="google_generate_content_stateless",
        error_mapper=_jetbrains_google_error_mapper,
        litellm_mode="chat",
    )


def _register_jetbrains_google() -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_JETBRAINS_PROVIDER, _GOOGLE_TRANSPORT_TARGET)
    except KeyError:
        return register_litellm_provider(_build_jetbrains_google_registration())


JETBRAINS_GOOGLE_GENERATE_CONTENT_REGISTRATION = _register_jetbrains_google()


def google_request_context(
    *,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    stream: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LiteLLMRequestContext:
    return LiteLLMRequestContext(
        upstream_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model.removeprefix("gemini/"),
        accounting=accounting,
        stream=stream,
        transport=transport if transport is not None else getattr(chat_client, "litellm_transport", None),
    )


def _google_call_kwargs(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
    handler: MeteredLiteLLMHTTPHandler,
    messages: list[dict[str, Any]],
    optional_params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    params = dict(optional_params or {})
    conflicts = sorted(_CONTROL_KWARGS.intersection(params))
    if conflicts:
        raise ValueError(f"optional_params cannot override controlled LiteLLM arguments: {', '.join(conflicts)}")
    return {
        "model": context.provider_model,
        "messages": messages,
        "custom_llm_provider": registration.litellm_provider,
        "api_base": registration.api_base_factory(context),
        "api_key": auth.api_key,
        "client": handler,
        "num_retries": 0,
        **params,
    }


async def run_google_generate_content(
    *,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
    messages: list[dict[str, Any]],
    optional_params: Mapping[str, Any] | None = None,
) -> Any:
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    try:
        result = await litellm.acompletion(
            **_google_call_kwargs(
                registration=registration,
                context=context,
                auth=auth,
                handler=handler,
                messages=messages,
                optional_params=optional_params,
            )
        )
        payload: Any = None
        raw_response = handler.last_response
        if raw_response is not None and raw_response.status_code < 400:
            try:
                payload = raw_response.json()
            except Exception:
                payload = None
        usage = _observe_usage(registration.bridge_provider, payload, "chat") if isinstance(payload, dict) else None
        handler.record_usage(usage)
        return result
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy):
        raise
    except Exception as exc:
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        await close_litellm_handler(handler)
