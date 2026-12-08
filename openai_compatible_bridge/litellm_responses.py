"""LiteLLM native Responses passthrough for the JetBrains OpenAI protocol path."""

from __future__ import annotations

import copy
import json
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
import litellm

from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.core.cost_policy import PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS
from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
    NormalizedUsage,
)
from openai_compatible_bridge.core.images import normalize_content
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
    ensure_litellm_model_registered,
    get_litellm_provider_registration,
    namespaced_dispatch_model,
    register_litellm_provider,
)
from openai_compatible_bridge.core.metered_http import _observe_usage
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
_NATIVE_TRANSPORT_TARGET = "openai_responses"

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


def _litellm_call_kwargs(
    *,
    prepared: PreparedNativeResponsesRequest,
    registration: LiteLLMProviderRegistration,
    provider_model: str,
    api_base: str,
    api_key: str | None,
    headers: dict[str, str],
    handler: MeteredLiteLLMHTTPHandler,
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
        "model": registration.dispatch_model,
        "stream": prepared.stream,
        "custom_llm_provider": registration.litellm_provider,
        "api_base": api_base,
        "api_key": api_key,
        "extra_headers": headers,
        "extra_body": raw_wire_overlay,
        "model_info": {"supported_endpoints": list(registration.supported_endpoints)},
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


def _native_headers_and_token(chat_client: Any, resolved_config: dict[str, Any] | None, token: str) -> tuple[dict[str, str], bool]:
    cfg = resolved_config or {}
    headers = _grazie_headers(
        "openai",
        token,
        auth_mode=cfg.get("auth_mode") or getattr(chat_client, "auth_mode", None),
        grazie_agent=cfg.get("grazie_agent") or getattr(chat_client, "grazie_agent", None),
    )
    return headers, "Authorization" in headers


def _jetbrains_api_base_factory(context: LiteLLMRequestContext) -> str:
    return _grazie_api_base(getattr(context.upstream_client, "base_url", ""))


async def _jetbrains_auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
    token = await _effective_token(context.upstream_client, context.resolved_config)
    headers, bearer = _native_headers_and_token(context.upstream_client, context.resolved_config, token)
    strip_header_names = (
        ("x-api-key", "x-goog-api-key")
        if bearer
        else ("authorization", "x-api-key", "x-goog-api-key")
    )
    return LiteLLMAuthMaterial(
        headers=headers,
        api_key=token if bearer else None,
        secret=token,
        strip_header_names=strip_header_names,
    )


def _jetbrains_client_factory(
    context: LiteLLMRequestContext,
    auth: LiteLLMAuthMaterial,
) -> MeteredLiteLLMHTTPHandler:
    return MeteredLiteLLMHTTPHandler(
        accounting=context.accounting,
        provider=_NATIVE_PROVIDER,
        strip_header_names=auth.strip_header_names,
        timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
        ssl_verify=build_tls_verify(),
        transport=context.transport,
    )


def _jetbrains_error_mapper(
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
        provider_label="JetBrains",
    )


def _build_jetbrains_openai_responses_registration() -> LiteLLMProviderRegistration:
    return LiteLLMProviderRegistration(
        bridge_provider=_NATIVE_PROVIDER,
        transport_target=_NATIVE_TRANSPORT_TARGET,
        litellm_provider="openai_like",
        dispatch_model=namespaced_dispatch_model(_NATIVE_PROVIDER, _NATIVE_TRANSPORT_TARGET),
        supported_endpoints=("/v1/responses",),
        native_streaming=True,
        api_base_factory=_jetbrains_api_base_factory,
        auth_hook=_jetbrains_auth_hook,
        client_factory=_jetbrains_client_factory,
        cost_classification=PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS[_NATIVE_PROVIDER],
        state_policy="responses_items_append_output",
        error_mapper=_jetbrains_error_mapper,
        litellm_mode="responses",
    )


def _register_jetbrains_openai_responses() -> LiteLLMProviderRegistration:
    try:
        return get_litellm_provider_registration(_NATIVE_PROVIDER, _NATIVE_TRANSPORT_TARGET)
    except KeyError:
        return register_litellm_provider(_build_jetbrains_openai_responses_registration())


JETBRAINS_OPENAI_RESPONSES_REGISTRATION = _register_jetbrains_openai_responses()


def _native_request_context(
    *,
    chat_client: Any,
    resolved_config: dict[str, Any] | None,
    provider_model: str,
    accounting: Any,
    stream: bool,
    transport: httpx.AsyncBaseTransport | None,
) -> LiteLLMRequestContext:
    return LiteLLMRequestContext(
        upstream_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=stream,
        transport=transport if transport is not None else getattr(chat_client, "litellm_transport", None),
    )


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
    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _NATIVE_TRANSPORT_TARGET)
    context = _native_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=False,
        transport=_transport,
    )
    auth = await registration.auth_hook(context)
    handler = registration.client_factory(context, auth)
    try:
        await litellm.aresponses(
            **_litellm_call_kwargs(
                prepared=prepared,
                registration=registration,
                provider_model=provider_model,
                api_base=registration.api_base_factory(context),
                api_key=auth.api_key,
                headers=dict(auth.headers),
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
        raise registration.error_mapper(exc, auth.secret, handler) from exc
    finally:
        await close_litellm_handler(handler)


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
    registration = get_litellm_provider_registration(_NATIVE_PROVIDER, _NATIVE_TRANSPORT_TARGET)
    context = _native_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=True,
        transport=_transport,
    )
    auth = await registration.auth_hook(context)
    # Use one SDK model entry; public JetBrains model names are not bounded.
    ensure_litellm_model_registered(registration)
    handler = registration.client_factory(context, auth)
    stream = None
    observed: _ObservedStreamingResponse | None = None
    raw_response: httpx.Response | None = None
    try:
        stream = await litellm.aresponses(
            **_litellm_call_kwargs(
                prepared=prepared,
                registration=registration,
                provider_model=provider_model,
                api_base=registration.api_base_factory(context),
                api_key=auth.api_key,
                headers=dict(auth.headers),
                handler=handler,
            )
        )
        raw_response = handler.last_response
        content_type = raw_response.headers.get("content-type", "") if raw_response is not None else ""
        if raw_response is None or not 200 <= raw_response.status_code < 300 or not content_type.lower().startswith("text/event-stream"):
            raise VertexAPIError(502, "JetBrains did not return a native Responses event stream.", code="bad_gateway")
        observed = _ObservedStreamingResponse(
            raw_response,
            handler.record_usage,
            endpoint="chat",
            provider=registration.bridge_provider,
        )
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
