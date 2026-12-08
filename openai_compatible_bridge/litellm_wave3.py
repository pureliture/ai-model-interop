"""Wave 3 cross-protocol LiteLLM transport wiring.

This module is deliberately thin: ingress modules own validation and the final
message/tool/scalar contract, while provider registrations own auth, URL
derivation, metered HTTP transport, and error mapping.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping

import httpx
from openai import AsyncOpenAI

from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
    NormalizedUsage,
)
from openai_compatible_bridge.core.litellm_http import MeteredLiteLLMHTTPHandler, close_litellm_handler
from openai_compatible_bridge.core.litellm_registry import (
    LiteLLMAuthMaterial,
    LiteLLMProviderRegistration,
    LiteLLMRequestContext,
    ensure_litellm_model_registered,
    get_litellm_provider_registration,
)
from openai_compatible_bridge.core.metered_http import _observe_usage
from openai_compatible_bridge.providers.jetbrains import (
    JETBRAINS_ANTHROPIC_PROTOCOL,
    JETBRAINS_GOOGLE_PROTOCOL,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError


class Wave3UnsupportedRoute(Exception):
    """A request/provider combination for which LiteLLM parity is not yet proven."""

    def __init__(self, blocker: str) -> None:
        super().__init__(blocker)
        self.blocker = blocker


@dataclass(frozen=True, slots=True)
class Wave3Route:
    kind: str
    bridge_provider: str
    transport_target: str
    litellm_provider: str
    litellm_model: str


@dataclass(slots=True)
class Wave3Transport:
    route: Wave3Route
    registration: LiteLLMProviderRegistration
    context: LiteLLMRequestContext
    auth: LiteLLMAuthMaterial
    handler: MeteredLiteLLMHTTPHandler
    completion_kwargs: dict[str, Any]


_BLOCKER_XAI_RESPONSES = "xai_responses exposes a Responses-only upstream; no chat-completions parity target exists"
_BLOCKER_FOUNDRY = "foundry cross-protocol LiteLLM transport is not present in the merged Wave 2 baseline"
_BLOCKER_JETBRAINS_OPENAI = "jetbrains openai_responses is the native Path B target, not a Wave 3 cross-protocol target"
_BLOCKER_VERTEX_OPENAPI_STREAM = "vertex openapiChatCompletions streaming is intentionally buffered in the merged baseline"
_BLOCKER_VERTEX_TOOL_STREAM = "vertex generateContent streaming tool parity is not proven in the merged baseline"
_BLOCKER_OLLAMA_STRUCTURED = "ollama structured-output repair and reasoning mapping remain custom postprocessor behavior"


def _cfg_dict(resolved_config: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(resolved_config or {})


def resolve_wave3_route(
    *,
    provider: str,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    protocol: str | None = None,
    stream: bool = False,
    has_tools: bool = False,
    response_format: Mapping[str, Any] | None = None,
    reasoning_effort: Any = None,
) -> Wave3Route:
    """Resolve a supported cross-protocol target or raise its exact parity blocker."""
    cfg = _cfg_dict(resolved_config)
    canonical_provider = "openai_compat" if provider == "openai_compatible" else provider

    if canonical_provider == "openai_compat":
        return Wave3Route(
            kind="openai_compatible",
            bridge_provider="openai_compat",
            transport_target="openai_chat_completions",
            litellm_provider="custom_openai",
            litellm_model=provider_model,
        )

    if canonical_provider == "ollama":
        if response_format is not None or reasoning_effort is not None:
            raise Wave3UnsupportedRoute(_BLOCKER_OLLAMA_STRUCTURED)
        return Wave3Route(
            kind="ollama",
            bridge_provider="ollama",
            transport_target="ollama_chat",
            litellm_provider="ollama_chat",
            litellm_model=provider_model,
        )

    if canonical_provider == "vertex":
        if cfg.get("api") == "openapiChatCompletions":
            if stream:
                raise Wave3UnsupportedRoute(_BLOCKER_VERTEX_OPENAPI_STREAM)
            model = str(cfg.get("openapi_model") or cfg.get("vertex_model") or provider_model)
            return Wave3Route(
                kind="vertex_openapi",
                bridge_provider="vertex",
                transport_target="openai_chat_completions",
                litellm_provider="custom_openai",
                litellm_model=model,
            )
        if stream and has_tools:
            raise Wave3UnsupportedRoute(_BLOCKER_VERTEX_TOOL_STREAM)
        model = str(cfg.get("vertex_model") or provider_model)
        return Wave3Route(
            kind="vertex_generate",
            bridge_provider="vertex",
            transport_target="google_generate_content",
            litellm_provider="vertex_ai",
            litellm_model=model,
        )

    if canonical_provider == "jetbrains":
        if protocol == JETBRAINS_ANTHROPIC_PROTOCOL:
            return Wave3Route(
                kind="jetbrains_anthropic",
                bridge_provider="jetbrains",
                transport_target=JETBRAINS_ANTHROPIC_PROTOCOL,
                litellm_provider="anthropic",
                litellm_model=provider_model.removeprefix("anthropic/"),
            )
        if protocol == JETBRAINS_GOOGLE_PROTOCOL:
            return Wave3Route(
                kind="jetbrains_google",
                bridge_provider="jetbrains",
                transport_target=JETBRAINS_GOOGLE_PROTOCOL,
                litellm_provider="gemini",
                litellm_model=provider_model.removeprefix("gemini/"),
            )
        if protocol in {"xai_responses", "openai_responses"}:
            blocker = _BLOCKER_JETBRAINS_OPENAI if protocol == "openai_responses" else _BLOCKER_XAI_RESPONSES
            raise Wave3UnsupportedRoute(blocker)
        raise Wave3UnsupportedRoute(f"unsupported JetBrains protocol for Wave 3: {protocol or 'unknown'}")

    if canonical_provider == "foundry":
        raise Wave3UnsupportedRoute(_BLOCKER_FOUNDRY)
    raise Wave3UnsupportedRoute(f"no Wave 3 LiteLLM route for provider {provider!r}")


def _non_authorization_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {name: value for name, value in dict(headers).items() if name.lower() != "authorization"}


async def _open_transport(
    *,
    route: Wave3Route,
    registration: LiteLLMProviderRegistration,
    context: LiteLLMRequestContext,
) -> Wave3Transport:
    ensure_litellm_model_registered(registration)
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    return Wave3Transport(
        route=route,
        registration=registration,
        context=context,
        auth=auth,
        handler=handler,
        completion_kwargs={},
    )


async def open_wave3_transport(
    *,
    route: Wave3Route,
    chat_client: Any,
    resolved_config: Mapping[str, Any] | None,
    provider_model: str,
    accounting: Any,
    stream: bool,
    chat_request: Mapping[str, Any] | None = None,
) -> Wave3Transport:
    """Create request-scoped auth and metered transport for a resolved route."""
    if route.kind == "openai_compatible":
        from openai_compatible_bridge.litellm_chat import openai_compatible_request_context
        from openai_compatible_bridge.providers.openai_compatible import HTTP_TIMEOUT_SECONDS

        context = openai_compatible_request_context(
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            stream=stream,
        )
        registration = get_litellm_provider_registration("openai_compat", "openai_chat_completions")
        transport = await _open_transport(route=route, registration=registration, context=context)
        api_base = registration.api_base_factory(context)
        client = AsyncOpenAI(
            api_key=transport.auth.api_key or "openai-compatible-no-key",
            base_url=api_base,
            http_client=transport.handler.client,
            timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            max_retries=0,
        )
        transport.completion_kwargs = {
            "api_base": api_base,
            "api_key": transport.auth.api_key,
            "extra_headers": _non_authorization_headers(transport.auth.headers),
            "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            "client": client,
            "num_retries": 0,
        }
        return transport

    if route.kind == "ollama":
        from openai_compatible_bridge.litellm_ollama import ollama_request_context
        from openai_compatible_bridge.providers import ollama as ollama_provider

        context = ollama_request_context(
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            stream=stream,
        )
        registration = get_litellm_provider_registration("ollama", "ollama_chat")
        transport = await _open_transport(route=route, registration=registration, context=context)
        transport.completion_kwargs = {
            "api_base": registration.api_base_factory(context),
            "api_key": transport.auth.api_key,
            "extra_headers": dict(transport.auth.headers),
            "extra_body": {"model": provider_model},
            "timeout": httpx.Timeout(ollama_provider.HTTP_TIMEOUT_SECONDS),
            "client": transport.handler,
            "num_retries": 0,
        }
        return transport

    if route.kind in {"vertex_generate", "vertex_openapi"}:
        from openai_compatible_bridge.litellm_vertex import (
            _generate_base_model,
            _generate_content_body,
            _location,
            _openapi_wire_model,
            _token_provider,
            vertex_request_context,
        )
        from openai_compatible_bridge.providers.vertex import HTTP_TIMEOUT_SECONDS

        context = vertex_request_context(
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            stream=stream,
        )
        target = "openai_chat_completions" if route.kind == "vertex_openapi" else "google_generate_content"
        registration = get_litellm_provider_registration("vertex", target)
        transport = await _open_transport(route=route, registration=registration, context=context)
        api_base = registration.api_base_factory(context)
        if route.kind == "vertex_openapi":
            client = AsyncOpenAI(
                api_key=transport.auth.api_key or "vertex-maas-adc",
                base_url=api_base,
                http_client=transport.handler.client,
                timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
                max_retries=0,
            )
            transport.completion_kwargs = {
                "api_base": api_base,
                "api_key": transport.auth.api_key,
                "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
                "client": client,
                "num_retries": 0,
            }
            if _openapi_wire_model(context) != route.litellm_model:
                transport.completion_kwargs["extra_body"] = {"model": route.litellm_model}
        else:
            token_provider = _token_provider(context)
            optional_params = dict(chat_request or {})
            transport.completion_kwargs = {
                "base_model": _generate_base_model(context),
                "vertex_project": token_provider.project_id,
                "vertex_location": _location(context),
                "api_base": api_base,
                "extra_body": _generate_content_body(
                    context,
                    copy.deepcopy(list((chat_request or {}).get("messages") or [])),
                    optional_params,
                ),
                "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
                "client": transport.handler,
                "num_retries": 0,
            }
        return transport

    if route.kind == "jetbrains_anthropic":
        from openai_compatible_bridge.litellm_anthropic import anthropic_request_context
        from openai_compatible_bridge.providers.jetbrains import HTTP_TIMEOUT_SECONDS

        context = anthropic_request_context(
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            stream=stream,
        )
        registration = get_litellm_provider_registration("jetbrains", "anthropic_messages")
        transport = await _open_transport(route=route, registration=registration, context=context)
        transport.completion_kwargs = {
            "api_base": registration.api_base_factory(context),
            "api_key": transport.auth.api_key,
            "extra_headers": dict(transport.auth.headers),
            "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            "client": transport.handler,
            "num_retries": 0,
        }
        if chat_request is not None and chat_request.get("max_tokens") is None:
            transport.completion_kwargs["max_tokens"] = 4096
        return transport

    if route.kind == "jetbrains_google":
        from openai_compatible_bridge.litellm_google import google_request_context
        from openai_compatible_bridge.providers.jetbrains import HTTP_TIMEOUT_SECONDS

        context = google_request_context(
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            stream=stream,
        )
        registration = get_litellm_provider_registration("jetbrains", "google_generate_content")
        transport = await _open_transport(route=route, registration=registration, context=context)
        transport.completion_kwargs = {
            "api_base": registration.api_base_factory(context),
            "api_key": transport.auth.api_key,
            "timeout": httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            "client": transport.handler,
            "num_retries": 0,
        }
        return transport

    raise Wave3UnsupportedRoute(f"no Wave 3 transport implementation for {route.kind}")


async def close_wave3_transport(transport: Wave3Transport) -> None:
    await close_litellm_handler(transport.handler)


def map_wave3_exception(transport: Wave3Transport, exc: Exception) -> Exception:
    if isinstance(exc, (VertexAPIError, CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy)):
        return exc
    return transport.registration.error_mapper(exc, transport.auth.secret, transport.handler)


def wire_payload(handler: MeteredLiteLLMHTTPHandler) -> Any:
    response = handler.last_response
    if response is None or not 200 <= response.status_code < 300:
        return None
    try:
        return response.json()
    except Exception:
        return None


def usage_from_wire_payload(transport: Wave3Transport, payload: Any = None) -> NormalizedUsage | None:
    if payload is None:
        payload = wire_payload(transport.handler)
    if not isinstance(payload, dict):
        return None
    return _observe_usage(transport.registration.bridge_provider, payload, "chat")


def record_wire_usage(transport: Wave3Transport, payload: Any = None) -> bool:
    if payload is None:
        payload = wire_payload(transport.handler)
    if not isinstance(payload, dict):
        return False
    usage = _observe_usage(transport.registration.bridge_provider, payload, "chat")
    if usage is None:
        return False
    transport.handler.record_usage(usage)
    return True


def normalized_usage_from_token_counts(*, input_tokens: Any = 0, output_tokens: Any = 0, total_tokens: Any = None) -> NormalizedUsage | None:
    try:
        prompt = int(input_tokens or 0)
        completion = int(output_tokens or 0)
        total = int(total_tokens if total_tokens is not None else prompt + completion)
    except (TypeError, ValueError):
        return None
    return NormalizedUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


def record_usage_object(transport: Wave3Transport, usage: Any) -> bool:
    if usage is None:
        return False
    if isinstance(usage, Mapping):
        data = dict(usage)
    else:
        data = {
            "input_tokens": getattr(usage, "input_tokens", getattr(usage, "prompt_tokens", 0)),
            "output_tokens": getattr(usage, "output_tokens", getattr(usage, "completion_tokens", 0)),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
    normalized = normalized_usage_from_token_counts(
        input_tokens=data.get("input_tokens", data.get("prompt_tokens", 0)),
        output_tokens=data.get("output_tokens", data.get("completion_tokens", 0)),
        total_tokens=data.get("total_tokens"),
    )
    if normalized is None:
        return False
    transport.handler.record_usage(normalized)
    return True
