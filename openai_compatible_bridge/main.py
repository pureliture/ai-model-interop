"""OpenAI-compatible embedding proxy for Google Cloud Vertex AI (Gemini Enterprise Agent Platform).

OpenAI-API 호환 임베딩 client가 호출하는 POST /v1/embeddings 를 받아서
Vertex AI :predict 엔드포인트로 통역한다.

- 인증: 서비스 계정(ADC)에서 short-lived OAuth2 access token을 자동 발급/캐시/갱신.
- 배치 분할: client는 요청당 여러 텍스트를 보내지만, Vertex 모델별 요청당 instance
  한도에 맞춰 쪼개 병렬 호출.
"""

from __future__ import annotations

import asyncio
import copy
import fnmatch
import hmac
import json
import logging
import os
import re
import tempfile
import threading

try:
    import fcntl
except ImportError:  # pragma: no cover - platform dependent
    fcntl = None

import httpx
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager, contextmanager, suppress
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncGenerator, Literal

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict

from openai_compatible_bridge.anthropic_ingress import (
    AnthropicBadRequest,
    AnthropicStreamState,
    DEFAULT_CONTEXT_LENGTH,
    PROVIDER_TOOL_SUPPORT,
    anthropic_error_response,
    map_status_to_anthropic_error_type,
    new_anthropic_message_id,
    openai_result_to_anthropic,
    parse_anthropic_chat_params,
    parse_native_anthropic_messages_params,
    sse_event,
)
from openai_compatible_bridge.responses_ingress import (
    ResponsesBadRequest,
    ResponsesStreamState,
    build_assistant_history_message,
    new_response_id,
    openai_result_to_responses,
    parse_responses_chat_params,
    responses_sse_event,
)
from openai_compatible_bridge.core.async_cost import AsyncCostAccounting, build_async_cost_accounting
from openai_compatible_bridge.core.features import (
    litellm_bridge_messages_enabled,
    litellm_bridge_responses_enabled,
    litellm_chat_provider_enabled,
    litellm_native_messages_enabled,
    litellm_native_responses_enabled,
)
from openai_compatible_bridge.core.conversation_state import (
    ConversationStateCache,
    get_default_conversation_state_cache,
)
from openai_compatible_bridge.core.cost_tracking import (
    BudgetBlock,
    BudgetReservationContext,
    CostBudgetExceeded,
    CostConfigError,
    CostSubsystemUnhealthy,
    DisabledCostAccounting,
    NormalizedUsage,
    is_valid_consumer_id,
)
from openai_compatible_bridge.providers.foundry import FoundryChatClient
from openai_compatible_bridge.providers.jetbrains import (
    JETBRAINS_ANTHROPIC_PROTOCOL,
    JETBRAINS_OPENAI_PROTOCOL,
    JetBrainsChatClient,
    anthropic_thinking_for_model,
    infer_jetbrains_protocol,
    supports_anthropic_thinking_binding_controls,
    validate_jetbrains_parameters,
    validate_jetbrains_messages,
)
from openai_compatible_bridge.junie_discovery import _NATIVE as _NATIVE_MODEL_ID
from openai_compatible_bridge.junie_discovery import discovery_from_env
from openai_compatible_bridge.providers.ollama import OllamaChatClient
from openai_compatible_bridge.providers.openai_compatible import (
    OpenAICompatibleChatClient,
    _resolve_extra_headers,
)
from openai_compatible_bridge.providers.vertex import (
    SUPPORTED_RESPONSE_FORMAT_TYPES,
    VertexAPIError,
    VertexChatClient,
    VertexEmbeddingClient,
    VertexRerankClient,
    allowed_models as _vertex_allowed_models,
    model_config as _vertex_model_config,
    MODEL_REGISTRY,
)
from openai_compatible_bridge.providers import vertex as _vertex_mod

SUPPORTED_TASK_TYPES = {
    "UNSPECIFIED",
    "RETRIEVAL_QUERY",
    "RETRIEVAL_DOCUMENT",
    "SEMANTIC_SIMILARITY",
    "CLASSIFICATION",
    "CLUSTERING",
    "QUESTION_ANSWERING",
    "FACT_VERIFICATION",
    "CODE_RETRIEVAL_QUERY",
}

VERTEX_TASK_TYPE_DEFAULT = os.getenv("VERTEX_TASK_TYPE_DEFAULT", "RETRIEVAL_DOCUMENT")
BRIDGE_API_KEY = os.getenv("BRIDGE_API_KEY")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate object key")
        result[key] = value
    return result


@lru_cache(maxsize=8)
def _parse_bridge_consumer_keys_json(value: str) -> dict[str, str]:
    raw = value.strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw, object_pairs_hook=_unique_json_object)
    except (json.JSONDecodeError, ValueError):
        raise ValueError("BRIDGE_CONSUMER_KEYS_JSON must be a valid JSON object without duplicate keys") from None
    if not isinstance(data, dict):
        raise ValueError("BRIDGE_CONSUMER_KEYS_JSON must be a JSON object")
    mapping: dict[str, str] = {}
    for api_key, consumer in data.items():
        if not api_key or any(not 33 <= ord(char) <= 126 for char in api_key):
            raise ValueError("BRIDGE_CONSUMER_KEYS_JSON keys must be non-empty printable ASCII bearer tokens")
        if not isinstance(consumer, str) or not is_valid_consumer_id(consumer):
            raise ValueError("BRIDGE_CONSUMER_KEYS_JSON values must match [a-z0-9][a-z0-9-]{0,63}")
        mapping[api_key] = consumer
    return mapping


BRIDGE_CONSUMER_KEYS: dict[str, str] | None = None
_parse_bridge_consumer_keys_json(os.getenv("BRIDGE_CONSUMER_KEYS_JSON", ""))


def _bridge_consumer_keys() -> dict[str, str]:
    if BRIDGE_CONSUMER_KEYS is not None:
        return BRIDGE_CONSUMER_KEYS
    return _parse_bridge_consumer_keys_json(os.getenv("BRIDGE_CONSUMER_KEYS_JSON", ""))


_CORS_ALLOW_HEADERS = [
    "Authorization",
    "Content-Type",
    "x-api-key",
    "X-Consumer-Id",
    "anthropic-version",
    "anthropic-beta",
    "X-Vertex-Task-Type",
    "X-Vertex-Title",
]


def _cors_allow_origins() -> list[str]:
    origins = []
    for origin in os.getenv("BRIDGE_CORS_ALLOW_ORIGINS", "").split(","):
        origin = origin.strip()
        if not origin:
            continue
        if origin == "*":
            logging.getLogger("openai_compatible_bridge").warning(
                "Ignoring wildcard in BRIDGE_CORS_ALLOW_ORIGINS."
            )
            continue
        origins.append(origin)
    return origins


if not BRIDGE_API_KEY and not _bridge_consumer_keys():
    logging.getLogger("openai_compatible_bridge").warning(
        "Client authentication is disabled; keep the gateway on a loopback or private network."
    )


_COMPAT_MODEL_IDS: set[str] = set()
_JETBRAINS_MODEL_IDS: set[str] = set()
_COMPAT_MODEL_META: dict[str, dict[str, Any]] = {}


def _openai_compatible_base_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    template = MODEL_REGISTRY.get("compat:*")
    if isinstance(template, dict):
        cfg.update(template)
    if not cfg.get("base_url"):
        url = (OPENAI_COMPAT_DEFAULT_BASE_URL or os.getenv("OPENAI_COMPAT_DEFAULT_BASE_URL", "")).strip().rstrip("/")
        if url:
            cfg["base_url"] = url
    if not cfg.get("api_key") and not cfg.get("api_key_env"):
        key = (OPENAI_COMPAT_DEFAULT_API_KEY or os.getenv("OPENAI_COMPAT_DEFAULT_API_KEY", "")).strip()
        if key:
            cfg["api_key"] = key
    if not cfg.get("api_key"):
        env_name = cfg.get("api_key_env")
        if isinstance(env_name, str) and env_name:
            val = (os.getenv(env_name) or "").strip()
            if val:
                cfg["api_key"] = val
    cfg.setdefault("provider", "openai_compatible")
    cfg.setdefault("kind", "chat")
    cfg.setdefault("context_length", DEFAULT_CONTEXT_LENGTH)
    return cfg


def _compat_model_config(model_id: str) -> dict[str, Any] | None:
    upstream = model_id[len(OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX):].strip()
    if not upstream:
        return None
    cfg = dict(_openai_compatible_base_config())
    cfg["provider"] = "openai_compatible"
    cfg["kind"] = "chat"
    cfg["provider_model"] = upstream
    cfg.setdefault("context_length", DEFAULT_CONTEXT_LENGTH)
    meta = _COMPAT_MODEL_META.get(upstream)
    if isinstance(meta, dict) and meta.get("context_length") is not None:
        try:
            cfg["context_length"] = int(meta["context_length"])
        except (TypeError, ValueError):
            pass
    exact = MODEL_REGISTRY.get(model_id)
    if isinstance(exact, dict):
        for key in (
            "display_name",
            "anthropic_family_tier",
            "is_family_default",
            "max_tokens",
            "context_length",
        ):
            if key in exact and exact[key] is not None:
                cfg[key] = exact[key]
    return cfg


def _main_model_config(model: str) -> dict[str, Any] | None:
    if model.startswith(OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX):
        return _compat_model_config(model)
    return _vertex_model_config(model)


model_config = _main_model_config


def _main_allowed_models() -> set[str]:
    return _vertex_allowed_models() | _COMPAT_MODEL_IDS | _JETBRAINS_MODEL_IDS


allowed_models = _main_allowed_models
def _discover_compat_models() -> None:
    base = _openai_compatible_base_config()
    url = (base.get("base_url") or "").rstrip("/")
    if not url:
        return
    headers = {"Accept": "application/json"}
    api_key = base.get("api_key")
    if not api_key:
        env_name = base.get("api_key_env")
        if env_name:
            api_key = (os.getenv(env_name) or "").strip() or None
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        headers.update(_resolve_extra_headers(base))
    except Exception:
        pass
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{url}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            items = data.get("models") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return
        ids: list[str] = []
        meta: dict[str, dict[str, Any]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            mid = item.get("id")
            if not isinstance(mid, str) or not mid:
                continue
            ids.append(mid)
            meta[mid] = item
        _COMPAT_MODEL_IDS.clear()
        _COMPAT_MODEL_IDS.update(f"{OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX}{mid}" for mid in ids)
        _COMPAT_MODEL_META.clear()
        _COMPAT_MODEL_META.update(meta)
    except Exception as exc:  # pragma: no cover - best effort, network dependent
        logging.getLogger("openai_compatible_bridge").warning("compat model discovery failed: %s", exc)


def _reload_compat_discovery() -> None:
    _COMPAT_MODEL_IDS.clear()
    _COMPAT_MODEL_META.clear()
    try:
        _discover_compat_models()
    except Exception:
        pass


async def _registry_hot_reload_dispatch(request: Request, call_next):
    _vertex_mod._reload_registry_if_changed()
    return await call_next(request)


_vertex_mod.MODEL_REGISTRY_RELOAD_HOOK = _reload_compat_discovery


ALLOWED_MODELS = _main_allowed_models()
OLLAMA_DYNAMIC_MODEL_PREFIX = "ollama:"
OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX = "compat:"
JETBRAINS_DYNAMIC_MODEL_PREFIX = "jetbrains:"
OPENAI_COMPAT_DEFAULT_BASE_URL = os.getenv("OPENAI_COMPAT_BASE_URL", "").strip().rstrip("/")
OPENAI_COMPAT_DEFAULT_API_KEY = os.getenv("OPENAI_COMPAT_API_KEY", "").strip()
MODEL_LIST_INCLUDE = os.getenv("MODEL_LIST_INCLUDE", "").strip()
STREAM_INCLUDE_USAGE_DEFAULT = os.getenv("STREAM_INCLUDE_USAGE_DEFAULT", "false").lower() in ("true", "1")
STRUCTURED_OUTPUT_REPAIR_LOGGER = logging.getLogger("structured_output_repair")
STRUCTURED_OUTPUT_REPAIR_LOGGER.setLevel(logging.INFO)
STRUCTURED_OUTPUT_REPAIR_RUNTIME_LOGGER = logging.getLogger("uvicorn.error")
STRUCTURED_OUTPUT_REPAIR_DEFAULT_MODELS = (
    "ollama:qwen3.5:cloud",
    "ollama:gemma4:31b-cloud",
    "ollama:glm-5.2:cloud",
)


def current_allowed_models() -> set[str]:
    return _main_allowed_models()


def _resolve_chat_model(model: str, discovered: dict[str, dict[str, Any]] | None = None) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    if model not in _vertex_allowed_models() and model in (discovered or {}):
        cfg = discovered[model]
        if cfg.get("protocol") is None:
            return None, openai_error_response(
                message="The discovered JetBrains model has an unsupported protocol; configure an explicit registry entry.",
                status_code=400, error_type="invalid_request_error", code="unsupported_model", param="model",
            )
        return cfg, None
    if model.startswith(OLLAMA_DYNAMIC_MODEL_PREFIX):
        provider_model = model[len(OLLAMA_DYNAMIC_MODEL_PREFIX):].strip()
        if not provider_model:
            return None, openai_error_response(
                message="Dynamic Ollama model must use the form 'ollama:<native-model>'.",
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_model",
                param="model",
            )
        return {
            "provider": "ollama",
            "kind": "chat",
            "provider_model": provider_model,
        }, None

    if model.startswith(OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX):
        provider_model = model[len(OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX):].strip()
        if not provider_model:
            return None, openai_error_response(
                message="Dynamic compat model must use the form 'compat:<upstream-model>'.",
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_model",
                param="model",
            )
        base_cfg = _openai_compatible_base_config()
        if not base_cfg.get("base_url"):
            return None, openai_error_response(
                message="OPENAI_COMPAT_BASE_URL (or compat:* base_url) is not configured for dynamic compat models.",
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_model",
                param="model",
            )
        resolved = dict(base_cfg)
        resolved["provider"] = "openai_compatible"
        resolved["kind"] = "chat"
        resolved["provider_model"] = provider_model
        return resolved, None

    if model not in current_allowed_models() and model.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX):
        provider_model = model[len(JETBRAINS_DYNAMIC_MODEL_PREFIX):].strip()
        if not provider_model:
            return None, openai_error_response(
                message="Dynamic JetBrains model must use the form 'jetbrains:<native-model>'.",
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_model",
                param="model",
            )
        base_cfg = {
            "provider": "jetbrains",
            "kind": "chat",
            "provider_model": provider_model,
        }
        token = (os.getenv("JETBRAINS_AI_TOKEN") or "").strip()
        if token:
            base_cfg["api_key"] = token
        return base_cfg, None

    if model not in current_allowed_models():
        return None, openai_error_response(
            message=f"The model '{model}' does not exist.",
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
            param="model",
        )

    cfg = _main_model_config(model)
    if cfg and cfg.get("kind") != "chat":
        return None, openai_error_response(
            message=f"The model '{model}' is not a chat model.",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_model",
            param="model",
        )
    return cfg, None


class OpenAIEmbeddingsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    input: str | list[str]
    model: str
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: int | None = None
    user: str | None = None


class OpenAIChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[Any] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


def _normalize_chat_message(m: OpenAIChatMessage) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": m.role}
    if m.content is not None:
        msg["content"] = m.content
    else:
        msg["content"] = None
    if m.tool_calls is not None:
        msg["tool_calls"] = m.tool_calls
    if m.tool_call_id is not None:
        msg["tool_call_id"] = m.tool_call_id
    if m.name is not None:
        msg["name"] = m.name
    extra = getattr(m, "__pydantic_extra__", None) or {}
    for k, v in extra.items():
        # reasoning_content는 Chat Completions 입력 계약의 필드가 아니다. 클라이언트가
        # 이전 assistant 턴의 추론을 그대로 되돌려 보내는 경우가 있는데, Responses/
        # Anthropic/Google 프로토콜은 이를 표현할 수 없고 일부 upstream은 입력에서
        # 거부한다(DeepSeek 400). 업스트림으로 전달하지 않고 경계에서 버린다.
        if k == "reasoning_content":
            continue
        if k not in msg and v is not None:
            msg[k] = v
    return msg


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")

    include_usage: bool | None = None


class OpenAIChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[OpenAIChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    top_p: float | None = None
    stop: str | list[str] | None = None
    stream: bool | None = None
    stream_options: StreamOptions | dict[str, Any] | None = None
    user: str | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    reasoning: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None


def _should_include_stream_usage(payload: OpenAIChatRequest) -> bool:
    if payload.stream_options is not None:
        if isinstance(payload.stream_options, dict):
            return bool(payload.stream_options.get("include_usage"))
        return bool(getattr(payload.stream_options, "include_usage", False))
    return STREAM_INCLUDE_USAGE_DEFAULT


class CohereRerankRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    query: str
    documents: list[str | dict[str, Any]]
    top_n: int | None = None


def openai_error_response(
    *,
    message: str,
    status_code: int,
    error_type: str,
    code: str | None = None,
    param: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type, "param": param, "code": code}},
    )


def budget_exceeded_response(block: BudgetBlock) -> JSONResponse:
    error = {
        "message": "Cost budget exceeded.",
        "type": "rate_limit_error",
        "param": None,
        "code": "budget_exceeded",
        "limit_type": block.limit_type,
        "reset_at": block.reset_at,
        "current_estimated_spend": str(block.current_estimated_spend),
        "configured_limit": str(block.configured_limit),
        "currency": block.currency,
    }
    if block.consumer is not None:
        error["consumer"] = block.consumer
    return JSONResponse(status_code=429, content={"error": error})


def map_vertex_status_to_openai_type(status_code: int) -> str:
    return {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "invalid_request_error",
        429: "rate_limit_error",
    }.get(status_code, "api_error" if status_code >= 500 else "invalid_request_error")


def coerce_string_inputs(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return value
    raise ValueError("This wrapper supports only string or array[string] inputs.")


def encode_embedding(values: list[float], fmt: str) -> list[float] | str:
    if fmt == "base64":
        import base64
        import struct
        return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode("ascii")
    return values


def _estimate_text_tokens(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return 0 if value == "" else max(1, (len(value) + 3) // 4)
    if isinstance(value, list):
        return sum(_estimate_text_tokens(item) for item in value)
    if isinstance(value, dict):
        if value.get("type") in {"image_url", "input_image", "image"}:
            # Conservative admission forecast; upstream usage replaces it on completion.
            return 4000
        total = 0
        for key in ("text", "content"):
            item = value.get(key)
            if isinstance(item, (str, list, dict)):
                total += _estimate_text_tokens(item)
        return total
    return 0


def _default_chat_completion_tokens() -> int:
    try:
        return max(1, int(os.getenv("COST_CHAT_DEFAULT_MAX_OUTPUT_TOKENS", "4096")))
    except ValueError:
        return 4096


def _chat_max_tokens(payload: OpenAIChatRequest) -> int | None:
    """Return the OpenAI max-output-token field with modern-field precedence."""
    if payload.max_completion_tokens is not None:
        return payload.max_completion_tokens
    return payload.max_tokens


# openai-models-list discovery default that clients (OMP) apply to rows with no
# advertised output cap. JetBrains models whose installed Junie build declares a
# null maxOutputTokens would otherwise be capped at this value on the wire.
DISCOVERY_DEFAULT_MAX_OUTPUT_TOKENS = 32768


def _effective_max_tokens(requested: int | None, provider: str, resolved_config: dict[str, Any] | None) -> int | None:
    """Drop the client discovery default when Junie declares no output cap.

    Only the exact discovery default is treated as "unset": an explicitly chosen
    value, even one equal to the default by chance, is indistinguishable on the
    wire, so this trades that rare ambiguity for not silently truncating
    generation on models whose real cap the gateway alone knows.
    """
    if (
        requested == DISCOVERY_DEFAULT_MAX_OUTPUT_TOKENS
        and provider == "jetbrains"
        and isinstance(resolved_config, dict)
        and resolved_config.get("max_tokens_unspecified") is True
    ):
        return None
    return requested


def _chat_forecast_usage(payload: OpenAIChatRequest) -> NormalizedUsage:
    prompt_tokens = sum(_estimate_text_tokens(message.content) for message in payload.messages)
    requested_max_tokens = _chat_max_tokens(payload)
    completion_tokens = (
        requested_max_tokens if requested_max_tokens is not None and requested_max_tokens > 0
        else _default_chat_completion_tokens()
    )
    return NormalizedUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def _embedding_forecast_usage(texts: list[str]) -> NormalizedUsage:
    embedding_tokens = sum(_estimate_text_tokens(text) for text in texts)
    return NormalizedUsage(embedding_tokens=embedding_tokens, total_tokens=embedding_tokens)


def _chat_usage_from_mapping(usage: MappingLike) -> NormalizedUsage:
    prompt_tokens = _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("completion_tokens"))
    total_tokens = _safe_int(usage.get("total_tokens")) or prompt_tokens + completion_tokens
    return NormalizedUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _safe_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, parsed)


MappingLike = dict[str, Any]


def _cost_accounting(request: Request) -> Any:
    return getattr(request.app.state, "cost_accounting", None)


def _consumer_id(request: Request) -> str | None:
    return getattr(getattr(request, "state", None), "consumer_id", None)


def _bearer_credential(authorization: str | None) -> str | None:
    if authorization and authorization.startswith("Bearer "):
        return authorization[len("Bearer ") :]
    return None


def _consumer_for_credential(credential: str | None) -> str | None:
    if credential is None:
        return None
    candidate = credential.encode("utf-8")
    matched_consumer = None
    for consumer_key, consumer in _bridge_consumer_keys().items():
        if hmac.compare_digest(candidate, consumer_key.encode("utf-8")):
            matched_consumer = consumer
    return matched_consumer


def _wrapper_credential_valid(credential: str | None) -> bool:
    consumer_keys = _bridge_consumer_keys()
    if BRIDGE_API_KEY and credential is not None and hmac.compare_digest(
        credential.encode("utf-8"), BRIDGE_API_KEY.encode("utf-8")
    ):
        return True
    if _consumer_for_credential(credential) is not None:
        return True
    return not BRIDGE_API_KEY and not consumer_keys


async def _browser_origin_dispatch(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin is not None and origin not in _cors_allow_origins():
        return openai_error_response(
            message="Cross-origin browser requests are not allowed.",
            status_code=403,
            error_type="permission_error",
            code="origin_not_allowed",
        )
    return await call_next(request)


def _request_key_consumer(request: Request) -> str | None:
    credential = _bearer_credential(request.headers.get("authorization"))
    if credential is None:
        credential = request.headers.get("x-api-key")
    if credential is None:
        return None
    return _consumer_for_credential(credential)


def _invalid_consumer_id_response(*, param: str = "X-Consumer-Id") -> JSONResponse:
    return openai_error_response(
        message="consumer id must match [a-z0-9][a-z0-9-]{0,63}.",
        status_code=400,
        error_type="invalid_request_error",
        code="invalid_consumer_id",
        param=param,
    )


async def _consumer_id_dispatch(request: Request, call_next):
    key_consumer = _request_key_consumer(request)
    values = request.headers.getlist("x-consumer-id")
    if len(values) > 1:
        return _invalid_consumer_id_response()
    if values:
        consumer = values[0]
        if not is_valid_consumer_id(consumer):
            return _invalid_consumer_id_response()
        if key_consumer is not None and consumer != key_consumer:
            return openai_error_response(
                message="consumer id does not match the authenticated API key.",
                status_code=403,
                error_type="permission_error",
                code="consumer_key_mismatch",
                param="X-Consumer-Id",
            )
        request.state.consumer_id = consumer
    elif key_consumer is not None:
        request.state.consumer_id = key_consumer
    return await call_next(request)


async def _cost_query(accounting: Any, method: str, **kwargs: Any) -> Any:
    try:
        if isinstance(accounting, AsyncCostAccounting):
            return await getattr(accounting, method)(**kwargs)
        return getattr(accounting, method)(**kwargs)
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)


def _install_cost_clients(app: FastAPI) -> None:
    accounting = app.state.cost_accounting
    if not isinstance(accounting, AsyncCostAccounting):
        return
    from openai_compatible_bridge.core.metered_http import MeteredHTTPClient

    for name, provider in (
        ("vertex_client", "vertex"), ("vertex_chat_client", "vertex"),
        ("vertex_rerank_client", "vertex"), ("ollama_chat_client", "ollama"),
        ("foundry_chat_client", "foundry"),
        ("openai_compatible_chat_client", "openai_compat"),
        ("jetbrains_chat_client", "jetbrains"),
    ):
        client = getattr(app.state, name, None)
        if client is not None and hasattr(client, "http"):
            client.http = MeteredHTTPClient(client.http, accounting, provider=provider)


async def _close_cost_accounting(accounting: Any) -> None:
    if isinstance(accounting, AsyncCostAccounting):
        await accounting.aclose()
    elif accounting is not None:
        accounting.close()


def _cost_tracking_error_response(
    exc: CostBudgetExceeded | CostConfigError | CostSubsystemUnhealthy,
) -> JSONResponse:
    if isinstance(exc, CostBudgetExceeded):
        return budget_exceeded_response(exc.block)
    if isinstance(exc, CostConfigError):
        return openai_error_response(
            message=str(exc),
            status_code=503,
            error_type="api_error",
            code="cost_config_error",
        )
    return openai_error_response(
        message=str(exc),
        status_code=503,
        error_type="api_error",
        code="cost_tracking_unavailable",
    )


def _preflight_reservation_now(ctx: BudgetReservationContext) -> JSONResponse | None:
    try:
        ctx.preflight_now()
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)
    return None


def _env_flag(name: str, *, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}

def _vertex_blocked_info(model: str, kind: str, provider: str | None = None) -> tuple[str, str] | None:
    """(code, message) when a Vertex model/kind is env-blocked, else None.

    provider=None means the build-time blocked set (registry-filtered models);
    an explicit provider is the resolved-provider fallback at request time.
    """
    if provider is None:
        if model not in _vertex_mod.BLOCKED_VERTEX_MODELS:
            return None
        provider = "vertex"
    if provider != "vertex":
        return None
    if _env_flag("VERTEX_DISABLED"):
        return "vertex_disabled", "Vertex is disabled on this bridge."
    if kind != "embedding" and _env_flag("VERTEX_CHAT_DISABLED"):
        return (
            "vertex_chat_disabled",
            "Vertex chat/rerank is disabled on this bridge; only Vertex embeddings and non-Vertex providers are allowed.",
        )
    return None


def _vertex_blocked_openai_response(model: str, kind: str, provider: str | None = None) -> JSONResponse | None:
    blocked = _vertex_blocked_info(model, kind, provider)
    if blocked is None:
        return None
    code, message = blocked
    return openai_error_response(message=message, status_code=403, error_type="permission_error", code=code, param="model")


def _is_json_schema_response_format(response_format: dict[str, Any] | None) -> bool:
    return isinstance(response_format, dict) and response_format.get("type") == "json_schema"


def _structured_output_repair_enabled() -> bool:
    return _env_flag("STRUCTURED_OUTPUT_REPAIR_ENABLED")


def _structured_output_repair_model_ids() -> tuple[str, ...]:
    raw = os.getenv("STRUCTURED_OUTPUT_REPAIR_MODELS")
    if raw:
        values = tuple(item.strip() for item in raw.split(",") if item.strip())
    else:
        values = STRUCTURED_OUTPUT_REPAIR_DEFAULT_MODELS
    return values[:3]


def _dynamic_ollama_native_model(model_id: str) -> str | None:
    if not model_id.startswith(OLLAMA_DYNAMIC_MODEL_PREFIX):
        return None
    native = model_id[len(OLLAMA_DYNAMIC_MODEL_PREFIX):].strip()
    return native or None


def _is_ollama_cloud_native_model(native_model: str) -> bool:
    return native_model.endswith(":cloud") or native_model.endswith("-cloud")


def _structured_output_repair_applies(
    *,
    payload: "OpenAIChatRequest",
    provider: str,
    provider_model: str,
) -> bool:
    return (
        _structured_output_repair_enabled()
        and provider == "ollama"
        and payload.model.startswith(OLLAMA_DYNAMIC_MODEL_PREFIX)
        and _is_ollama_cloud_native_model(provider_model)
        and _is_json_schema_response_format(payload.response_format)
    )


def _structured_output_repair_native_models() -> tuple[str, ...]:
    models: list[str] = []
    invalid: list[str] = []
    for model_id in _structured_output_repair_model_ids():
        native = _dynamic_ollama_native_model(model_id)
        if native is not None and _is_ollama_cloud_native_model(native):
            models.append(native)
        else:
            invalid.append(model_id)
    if invalid or not models:
        raise VertexAPIError(
            503,
            "STRUCTURED_OUTPUT_REPAIR_MODELS must contain dynamic Ollama Cloud model ids.",
            code="cost_config_error",
            raw={"cost_managed": True},
        )
    return tuple(models)


def _build_structured_output_repair_messages(
    *,
    messages: list[dict[str, Any]],
    response_format: dict[str, Any] | None,
    failure_code: str | None,
) -> list[dict[str, Any]]:
    json_schema_obj = response_format.get("json_schema") if isinstance(response_format, dict) else None
    schema = json_schema_obj.get("schema") if isinstance(json_schema_obj, dict) else {}
    schema_json = json.dumps(schema, ensure_ascii=False, sort_keys=True)
    instruction = (
        "Return only JSON that validates against the provided JSON Schema. "
        "Do not include markdown, code fences, commentary, or reasoning text. "
        f"Previous failure category: {failure_code or 'invalid_schema_output'}. "
        f"JSON Schema: {schema_json}"
    )
    return [{"role": "system", "content": instruction}, *messages]


async def _generate_ollama_chat_once(
    chat_client: VertexChatClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    payload: "OpenAIChatRequest",
    repair_attempt: bool = False,
) -> dict[str, Any]:
    temperature = payload.temperature
    if repair_attempt and temperature is None:
        temperature = 0
    return await chat_client.generate(
        model=model,
        messages=messages,
        max_tokens=_chat_max_tokens(payload),
        temperature=temperature,
        top_p=payload.top_p,
        stop=payload.stop,
        response_format=payload.response_format,
        reasoning_effort=payload.reasoning_effort,
        reasoning=payload.reasoning,
    )


def _structured_output_latency_bucket(elapsed_seconds: float) -> str:
    if elapsed_seconds < 1:
        return "lt_1s"
    if elapsed_seconds < 5:
        return "lt_5s"
    if elapsed_seconds < 15:
        return "lt_15s"
    if elapsed_seconds < 60:
        return "lt_60s"
    return "gte_60s"


def _log_structured_output_repair_event(
    *,
    attempted_models: list[str],
    final_status: str,
    failure_category: str | None,
    content_chars: int,
    started_at: float,
) -> None:
    event = {
        "event": "structured_output_repair",
        "enabled": True,
        "attempt_count": max(0, len(attempted_models) - 1),
        "attempted_models": attempted_models,
        "final_status": final_status,
        "failure_category": failure_category or "invalid_schema_output",
        "latency_bucket": _structured_output_latency_bucket(time.monotonic() - started_at),
        "content_chars": max(0, content_chars),
    }
    STRUCTURED_OUTPUT_REPAIR_LOGGER.info(
        "structured_output_repair %s",
        json.dumps(event, ensure_ascii=False, sort_keys=True),
    )
    STRUCTURED_OUTPUT_REPAIR_RUNTIME_LOGGER.info(
        "structured_output_repair %s",
        json.dumps(event, ensure_ascii=False, sort_keys=True),
    )


def _usage_from_error(exc: VertexAPIError) -> NormalizedUsage:
    raw = exc.raw if isinstance(exc.raw, dict) else {}
    usage = raw.get("usage") if isinstance(raw, dict) else None
    return _chat_usage_from_mapping(usage if isinstance(usage, dict) else {})


def _add_usage(left: NormalizedUsage, right: NormalizedUsage) -> NormalizedUsage:
    prompt_tokens = left.prompt_tokens + right.prompt_tokens
    completion_tokens = left.completion_tokens + right.completion_tokens
    return NormalizedUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def _usage_to_mapping(usage: NormalizedUsage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


async def _generate_ollama_with_structured_output_repair(
    chat_client: VertexChatClient,
    *,
    payload: "OpenAIChatRequest",
    messages: list[dict[str, Any]],
    provider_model: str,
    ctx: BudgetReservationContext,
) -> dict[str, Any]:
    started_at = time.monotonic()
    attempted_models = [payload.model]
    aggregate_usage = NormalizedUsage()
    try:
        result = await _generate_ollama_chat_once(
            chat_client,
            model=provider_model,
            messages=messages,
            payload=payload,
        )
        result_usage = _chat_usage_from_mapping(result.get("usage", {}))
        ctx.complete(result_usage)
        return result
    except VertexAPIError as exc:
        if not (
            exc.code == "invalid_schema_output"
            and _structured_output_repair_applies(
                payload=payload,
                provider="ollama",
                provider_model=provider_model,
            )
        ):
            raise
        last_failure_code = exc.code
        initial_usage = _usage_from_error(exc)
        aggregate_usage = _add_usage(aggregate_usage, initial_usage)
        ctx.complete_attempt(
            initial_usage,
            estimated_reason="structured_output_repair_initial_schema_failure",
        )

    repair_messages = _build_structured_output_repair_messages(
        messages=messages,
        response_format=payload.response_format,
        failure_code=last_failure_code,
    )
    for repair_model in _structured_output_repair_native_models():
        repair_model_id = f"{OLLAMA_DYNAMIC_MODEL_PREFIX}{repair_model}"
        attempted_models.append(repair_model_id)
        ctx.renew(
            model=repair_model_id,
            forecast_usage=_chat_forecast_usage(payload),
            provider="ollama",
        )
        try:
            result = await _generate_ollama_chat_once(
                chat_client,
                model=repair_model,
                messages=repair_messages,
                payload=payload,
                repair_attempt=True,
            )
            result_usage = _chat_usage_from_mapping(result.get("usage", {}))
            aggregate_usage = _add_usage(aggregate_usage, result_usage)
            ctx.complete_attempt(
                result_usage,
                estimated_reason="structured_output_repair_success_missing_usage",
            )
            result["usage"] = _usage_to_mapping(aggregate_usage)
            _log_structured_output_repair_event(
                attempted_models=attempted_models,
                final_status="success",
                failure_category=last_failure_code,
                content_chars=len(str(result.get("text") or "")),
                started_at=started_at,
            )
            return result
        except VertexAPIError as exc:
            if exc.code != "invalid_schema_output":
                ctx.release_attempt("upstream_error")
                raise VertexAPIError(
                    exc.status_code,
                    "Ollama structured output repair attempt failed.",
                    code="structured_output_repair_error",
                ) from exc
            last_failure_code = exc.code
            attempt_usage = _usage_from_error(exc)
            aggregate_usage = _add_usage(aggregate_usage, attempt_usage)
            ctx.complete_attempt(
                attempt_usage,
                estimated_reason="structured_output_repair_schema_failure",
            )

    _log_structured_output_repair_event(
        attempted_models=attempted_models,
        final_status="failure",
        failure_category=last_failure_code,
        content_chars=0,
        started_at=started_at,
    )
    raise VertexAPIError(
        502,
        "Ollama structured output repair failed after configured attempts.",
        code="invalid_schema_output",
    )


def _authorize_cost_admin(request: Request, authorization: str | None) -> JSONResponse | None:
    accounting = _cost_accounting(request)
    config = getattr(accounting, "config", None)
    if accounting is None or not getattr(accounting, "enabled", False) or config is None or not config.admin_enabled:
        return openai_error_response(
            message="Cost admin API is disabled.",
            status_code=404,
            error_type="invalid_request_error",
            code="cost_admin_disabled",
        )
    if not config.admin_api_key:
        return openai_error_response(
            message="Cost admin API is disabled.",
            status_code=404,
            error_type="invalid_request_error",
            code="cost_admin_disabled",
        )
    if authorization is None:
        return openai_error_response(
            message="Missing cost admin API key.",
            status_code=401,
            error_type="authentication_error",
            code="missing_admin_api_key",
        )
    if not hmac.compare_digest(
        authorization.encode("utf-8"), f"Bearer {config.admin_api_key}".encode("utf-8")
    ):
        return openai_error_response(
            message="Invalid cost admin API key.",
            status_code=403,
            error_type="permission_error",
            code="invalid_admin_api_key",
        )
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.junie_discovery = discovery_from_env()
    app.state.vertex_client = VertexEmbeddingClient()
    app.state.vertex_chat_client = VertexChatClient()
    app.state.vertex_rerank_client = VertexRerankClient()
    app.state.jetbrains_chat_client = JetBrainsChatClient()
    app.state.conversation_state = get_default_conversation_state_cache()
    _initialize_observed_jetbrains_models(app.state)
    app.state.cost_accounting = build_async_cost_accounting(os.environ)
    _install_cost_clients(app)
    try:
        await asyncio.to_thread(_discover_compat_models)
    except Exception as exc:  # pragma: no cover - best effort
        logging.getLogger("openai_compatible_bridge").warning("compat model discovery failed: %s", exc)
    try:
        yield
    finally:
        cost_accounting = getattr(app.state, "cost_accounting", None)
        await _close_cost_accounting(cost_accounting)
        await app.state.vertex_client.close()
        await app.state.vertex_chat_client.close()
        await app.state.vertex_rerank_client.close()
        await app.state.jetbrains_chat_client.close()


app = FastAPI(title="AI Model Interop", version="0.1.0", lifespan=lifespan)
app.router.redirect_slashes = False
_module_cors_allow_origins = _cors_allow_origins()
if _module_cors_allow_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_module_cors_allow_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=_CORS_ALLOW_HEADERS,
        allow_credentials=False,
    )
app.add_middleware(BaseHTTPMiddleware, dispatch=_browser_origin_dispatch)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    detail = exc.errors()
    msg = detail[0].get("msg", "Invalid request") if detail else "Invalid request"
    loc = detail[0].get("loc") if detail else None
    param = ".".join(str(p) for p in loc[1:]) if loc and len(loc) > 1 else None
    return openai_error_response(
        message=str(msg),
        status_code=400,
        error_type="invalid_request_error",
        code="invalid_request",
        param=param,
    )


@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse(content={"status": "ok"}, headers={"Cache-Control": "no-store"})


@app.get("/readyz")
async def readyz(request: Request, probe: str | None = None) -> JSONResponse:
    accounting = _cost_accounting(request)
    if accounting is None:
        status = {"enabled": None, "database_available": False, "healthy": False}
    else:
        status = await _cost_query(accounting, "readiness")
    # 리미터 미들웨어가 없거나 metrics()가 실패해도 readyz는 cost_tracking만으로 판정한다.
    embedding_metrics = None
    limits = getattr(request.app.state, "embedding_limits", None)
    if limits is not None:
        try:
            embedding_metrics = limits.metrics()
        except Exception:
            embedding_metrics = None
    content = {"status": "ok" if status["healthy"] else "unavailable", "cost_tracking": status,
               "embeddings": embedding_metrics}
    overall_healthy = bool(status["healthy"])
    probes = [p.strip().lower() for p in (probe or "").split(",") if p.strip()]
    if "jetbrains" in probes:
        jb_client = getattr(request.app.state, "jetbrains_chat_client", None)
        if jb_client is not None and hasattr(jb_client, "ping"):
            jb_status = await jb_client.ping()
        else:
            jb_status = {"healthy": False, "configured": False, "auth_ready": False, "reachable": False,
                         "status_code": None, "latency_ms": 0.0, "error": "JetBrains client unavailable."}
        overall_healthy = overall_healthy and bool(jb_status["healthy"])
        content["status"] = "ok" if overall_healthy else "unavailable"
        content["jetbrains"] = jb_status
    return JSONResponse(
        status_code=200 if overall_healthy else 503,
        content=content,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@app.get("/admin/cost/status", response_model=None)
async def admin_cost_status(
    request: Request,
    authorization: str | None = Header(default=None),
    provider: str | None = None,
    consumer: str | None = None,
) -> JSONResponse | dict[str, Any]:
    auth_error = _authorize_cost_admin(request, authorization)
    if auth_error is not None:
        return auth_error
    if consumer is not None and not is_valid_consumer_id(consumer):
        return _invalid_consumer_id_response(param="consumer")
    return await _cost_query(
        _cost_accounting(request), "admin_status", provider=provider, consumer=consumer,
    )


@app.get("/admin/cost/events", response_model=None)
async def admin_cost_events(
    request: Request,
    authorization: str | None = Header(default=None),
    limit: int = 100,
) -> JSONResponse | dict[str, Any]:
    auth_error = _authorize_cost_admin(request, authorization)
    if auth_error is not None:
        return auth_error
    result = await _cost_query(_cost_accounting(request), "admin_events", limit=limit)
    return result if isinstance(result, JSONResponse) else {"data": result}


@app.get("/admin/cost/reconciliation", response_model=None)
async def admin_cost_reconciliation(
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse | dict[str, Any]:
    auth_error = _authorize_cost_admin(request, authorization)
    if auth_error is not None:
        return auth_error
    return await _cost_query(_cost_accounting(request), "admin_reconciliation")


def _model_object(model_id: str) -> dict[str, Any]:
    cfg = _main_model_config(model_id) or {}
    provider = cfg.get("provider", "vertex")
    context_length = cfg.get("context_length", DEFAULT_CONTEXT_LENGTH)
    try:
        context_length = int(context_length)
    except (TypeError, ValueError):
        context_length = DEFAULT_CONTEXT_LENGTH
    obj: dict[str, Any] = {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": "google",
        "context_length": max(1, context_length),
        "context_window": max(1, context_length),
        "capabilities": {
            "tools": bool(PROVIDER_TOOL_SUPPORT.get(provider, False)),
            "streaming": True,
            "images": False,
        },
    }
    display_name = cfg.get("display_name")
    if isinstance(display_name, str) and display_name.strip():
        obj["display_name"] = display_name.strip()
    tier = cfg.get("anthropic_family_tier")
    if isinstance(tier, str) and tier.strip():
        obj["anthropic_family_tier"] = tier.strip()
    family_default = cfg.get("is_family_default")
    if isinstance(family_default, bool):
        obj["is_family_default"] = family_default
    max_tokens = cfg.get("max_tokens")
    if max_tokens is not None:
        try:
            obj["max_tokens"] = max(1, int(max_tokens))
        except (TypeError, ValueError):
            pass
    runtime: dict[str, Any] = {"max_input_tokens": max(1, context_length)}
    if isinstance(obj.get("max_tokens"), int):
        runtime["max_output_tokens"] = obj["max_tokens"]
    obj["runtime"] = runtime
    return obj

def _jetbrains_image_models() -> set[str]:
    patterns = [p.strip() for p in os.getenv("JETBRAINS_AI_IMAGE_MODELS", "").split(",") if p.strip()]
    return {p if p.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX) else JETBRAINS_DYNAMIC_MODEL_PREFIX + p
            for p in patterns}


def _discovered_jetbrains_model_object(model_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    obj: dict[str, Any] = {"id": model_id, "object": "model", "created": 0, "owned_by": "jetbrains"}
    for key in ("context_length", "max_tokens"):
        value = cfg.get(key)
        if type(value) is int and value > 0:
            obj[key] = value
    display_name = cfg.get("display_name")
    if isinstance(display_name, str) and display_name.strip():
        # OMP's openai-models-list discovery reads the display label from
        # `metadata.display_name`; this keeps JetBrains' "Claude Sonnet 5.5"
        # spelling instead of the hyphenated native id.
        obj["metadata"] = {"display_name": display_name.strip()}
    protocol = cfg.get("protocol") or infer_jetbrains_protocol(cfg.get("provider_model") or model_id)
    # Precedence: the env allowlist is the user's deliberate override; an explicit
    # `image: false` from the JAR metadata probe is authoritative evidence and must
    # not be overwritten by the anthropic protocol inference, which is only a guess
    # for models whose metadata is silent.
    if cfg.get("image") is True or model_id in _jetbrains_image_models():
        image_support = True
    elif cfg.get("image") is False:
        image_support = False
    else:
        image_support = protocol == JETBRAINS_ANTHROPIC_PROTOCOL
    if image_support:
        obj["input"] = ["text", "image"]
        obj["capabilities"] = {"images": True, "streaming": True}
    supported = {
        "openai_responses": {"none", "minimal", "low", "medium", "high", "xhigh", "max"},
        "xai_responses": {"low", "medium", "high", "xhigh"},
        "anthropic_messages": {"low", "medium", "high", "xhigh", "max"},
        "google_generate_content": {"low", "medium", "high"},
    }.get(protocol)
    if supported is None:
        return obj
    efforts = cfg.get("reasoning_efforts")
    if isinstance(efforts, list):
        levels = [level for level in efforts if isinstance(level, str) and level in supported]
        if levels:
            obj["supported_reasoning_levels"] = [{"effort": level} for level in levels]
    return obj


_OBSERVED_JETBRAINS_MODELS_CAP = 128
_OBSERVED_JETBRAINS_MODELS_PATH_ENV = "JETBRAINS_OBSERVED_MODELS_PATH"
_OBSERVED_JETBRAINS_MODELS_FILENAME = "observed-jetbrains-models.json"
_OBSERVED_JETBRAINS_MODELS_FILE_MAX_BYTES = 64 * 1024
_OBSERVED_JETBRAINS_MODELS_WRITE_LOCK = threading.RLock()


def _jetbrains_family_key(model_id: str) -> tuple[str, ...]:
    """Family/generation identity of a model id: leading `-` tokens up to and
    including the first numeric generation token.

    `claude-sonnet-5-6` and `claude-sonnet-5-5` share the key `(claude, sonnet, 5)`
    while `gpt-6mini` (`(gpt, 6mini)`) and `gpt-6` (`(gpt, 6)`) do not — tokenized
    matching never treats one as a prefix of the other, and a generation jump
    (`claude-sonnet-6-*` vs `5-*`) keys differently because limits can change
    across generations.
    """
    key: list[str] = []
    for token in str(model_id).split("-"):
        key.append(token)
        if re.fullmatch(r"\d+(?:\.\d+)?", token):
            break
    return tuple(key)


def _inherit_jetbrains_limits(native: str, rows: Mapping[str, dict[str, Any]]) -> dict[str, int]:
    """Token limits borrowed from a discovered sibling of the same family key.

    Grazie serves uniform limits within a model family and generation (every
    advertised `claude-sonnet-5-*` row is 1M context / 128K output today), so a
    same-generation discovered relative is a better estimate than silence for a
    model Junie has not advertised yet. Donors must share the exact family key —
    `gemini-9-ultra` never inherits from `gemini-3.1-pro-preview`, and
    `claude-haiku-*` rows (64K output) never donate to sonnet. Among several
    same-key donors the most specific id wins, ties broken lexicographically, so
    the choice is deterministic regardless of row ordering.
    """
    key = _jetbrains_family_key(native)
    candidates: list[tuple[str, dict[str, int]]] = []
    for row_id in rows:
        cfg = rows[row_id]
        donor = str(cfg.get("provider_model") or "")
        if not donor or _jetbrains_family_key(donor) != key:
            continue
        inherited: dict[str, int] = {}
        for field in ("context_length", "max_tokens"):
            value = cfg.get(field)
            if type(value) is int and value > 0:
                inherited[field] = value
        if inherited:
            candidates.append((donor, inherited))
    if not candidates:
        return {}
    candidates.sort(key=lambda candidate: (-len(candidate[0].split("-")), candidate[0]))
    return candidates[0][1]


def _dynamic_jetbrains_fallback_cfg(native: str, rows: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    cfg: dict[str, Any] = {"provider": "jetbrains", "kind": "chat", "provider_model": native}
    cfg.update(_inherit_jetbrains_limits(native, rows))
    return cfg


def _dynamic_jetbrains_native_id(model: Any) -> str | None:
    """Canonical native id for a dynamic `jetbrains:*` model, or None when invalid.

    Shared by observation, list merge, and retrieve so the three never disagree.
    Outer whitespace is a strict reject rather than a strip: trimming would make
    `jetbrains:%20foo%20` retrieve-like ids canonicalize onto a real model while
    the literal request id stays distinct, and `.`/`..` path segments are rejected
    exactly like the Junie discovery parser rejects them.
    """
    if not isinstance(model, str) or not model.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX):
        return None
    native = model[len(JETBRAINS_DYNAMIC_MODEL_PREFIX):]
    if not native or native != native.strip():
        return None
    if not _NATIVE_MODEL_ID.fullmatch(native):
        return None
    if any(part in {".", ".."} for part in native.split("/")):
        return None
    return native


def _canonical_observed_jetbrains_model_key(model: Any) -> str | None:
    """Canonical persistable/advertisable dynamic model key, or None when excluded."""
    native = _dynamic_jetbrains_native_id(model)
    if native is None:
        return None
    key = f"{JETBRAINS_DYNAMIC_MODEL_PREFIX}{native}"
    if not _model_in_list(key):
        return None
    return key


def _sanitize_observed_jetbrains_models(entries: Any) -> tuple[dict[str, None], int]:
    observed: dict[str, None] = {}
    dropped = 0
    for entry in entries:
        key = _canonical_observed_jetbrains_model_key(entry)
        if key is None or key in observed:
            dropped += 1
            continue
        if len(observed) >= _OBSERVED_JETBRAINS_MODELS_CAP:
            observed.pop(next(iter(observed)), None)
        observed[key] = None
    return observed, dropped


def _normalize_observed_jetbrains_models_path(value: Any) -> Path:
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("observed JetBrains models path must be a non-empty string")
    return Path(os.path.abspath(os.path.expanduser(raw)))


def _default_observed_jetbrains_models_path() -> Path:
    data_dir = Path("/data")
    if not data_dir.is_dir():
        data_dir = Path.home() / ".local" / "share" / "ai-model-interop"
    return data_dir / _OBSERVED_JETBRAINS_MODELS_FILENAME


def _resolve_observed_jetbrains_models_path(state: Any) -> Path:
    configured = getattr(state, "observed_jetbrains_models_path", None)
    if configured is not None:
        return _normalize_observed_jetbrains_models_path(configured)
    from_env = os.getenv(_OBSERVED_JETBRAINS_MODELS_PATH_ENV, "")
    if from_env.strip():
        return _normalize_observed_jetbrains_models_path(from_env)
    return _default_observed_jetbrains_models_path()


def _load_observed_jetbrains_models(path: Path) -> dict[str, None]:
    logger = logging.getLogger("openai_compatible_bridge")
    try:
        if path.stat().st_size > _OBSERVED_JETBRAINS_MODELS_FILE_MAX_BYTES:
            logger.warning("ignoring oversized observed JetBrains models state file: %s", path)
            return {}
        with path.open(encoding="utf-8") as source:
            payload = json.load(source, object_pairs_hook=_unique_json_object)
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logger.warning("could not load observed JetBrains models from %s: %s", path, exc)
        return {}

    if (
        not isinstance(payload, dict)
        or type(payload.get("version")) is not int
        or payload.get("version") != 1
        or not isinstance(payload.get("models"), list)
    ):
        logger.warning("invalid observed JetBrains models state schema in %s", path)
        return {}

    try:
        observed, dropped = _sanitize_observed_jetbrains_models(payload["models"])
    except Exception as exc:
        logger.warning("could not validate observed JetBrains models in %s: %s", path, exc)
        return {}
    if dropped:
        logger.warning("ignored %d invalid observed JetBrains model entries in %s", dropped, path)
    return observed


def _write_observed_jetbrains_models(path: Path, observed: Mapping[str, None]) -> None:
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            temp_name = temporary.name
            if hasattr(os, "fchmod"):
                os.fchmod(temporary.fileno(), 0o600)
            json.dump(
                {"version": 1, "models": list(observed)},
                temporary,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temp_name, path)
        temp_name = None
    finally:
        if temp_name is not None:
            with suppress(OSError):
                os.unlink(temp_name)


@contextmanager
def _observed_jetbrains_models_advisory_lock(path: Path):
    """Best-effort interprocess lock for the observed-models read-merge-write cycle."""
    logger = logging.getLogger("openai_compatible_bridge")
    if fcntl is None:
        logger.warning(
            "fcntl is unavailable; persisting observed JetBrains models without multi-writer coordination: %s",
            path,
        )
        yield False
        return

    lock_path = path.with_name(path.name + ".lock")
    fd: int | None = None
    locked = False
    try:
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(lock_path, flags, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
        except Exception as exc:
            logger.warning(
                "could not acquire observed JetBrains models lock %s: %s; continuing without multi-writer coordination",
                lock_path,
                exc,
            )
        yield locked
    finally:
        if fd is not None:
            if locked:
                with suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            with suppress(OSError):
                os.close(fd)


def _merge_persisted_observed_jetbrains_models(
    persisted: Mapping[str, None],
    incoming: Mapping[str, None],
) -> dict[str, None]:
    merged = dict(persisted)
    for candidate in incoming:
        key = _canonical_observed_jetbrains_model_key(candidate)
        if key is None or key in merged:
            continue
        while len(merged) >= _OBSERVED_JETBRAINS_MODELS_CAP:
            merged.pop(next(iter(merged)), None)
        merged[key] = None
    return merged


def _persistable_observed_jetbrains_models(observed: Any) -> dict[str, None]:
    if not isinstance(observed, dict):
        return {}
    logger = logging.getLogger("openai_compatible_bridge")
    try:
        persistable, _ = _sanitize_observed_jetbrains_models(observed)
    except Exception as exc:
        logger.warning("could not validate observed JetBrains models for persistence: %s", exc)
        return {}
    return persistable


def _persist_observed_jetbrains_models(state: Any, observed: Mapping[str, None]) -> None:
    logger = logging.getLogger("openai_compatible_bridge")
    configured = getattr(state, "observed_jetbrains_models_path", None)
    if configured is None:
        return
    try:
        path = _normalize_observed_jetbrains_models_path(configured)
        with _observed_jetbrains_models_advisory_lock(path):
            persisted = _load_observed_jetbrains_models(path)
            merged = _merge_persisted_observed_jetbrains_models(persisted, observed)
            # All values are None, so dict equality is a key-set comparison. Disk order
            # is insertion/merge order rather than hot-path recency; order-only LRU
            # movement must not cause a filesystem write.
            if merged != persisted:
                _write_observed_jetbrains_models(path, merged)
    except Exception as exc:
        logger.warning("could not persist observed JetBrains models to %s: %s", configured, exc)


def _initialize_observed_jetbrains_models(state: Any) -> None:
    logger = logging.getLogger("openai_compatible_bridge")
    try:
        path = _resolve_observed_jetbrains_models_path(state)
    except Exception as exc:
        logger.warning("could not resolve observed JetBrains models state path: %s", exc)
        path = None
    state.observed_jetbrains_models_path = path
    state.observed_jetbrains_models = _load_observed_jetbrains_models(path) if path is not None else {}


def _observe_dynamic_jetbrains_model(state: Any, model: Any) -> None:
    """Remember a dynamically-routed `jetbrains:*` model so /v1/models can advertise it.

    Junie discovery lags the Grazie catalog whenever JetBrains ships a model
    before the local Junie build lists it; the bridge accepts those ids for
    traffic but discovery-only clients never see them. Rows first seen in
    traffic are advertised with sibling-inherited limits until the JAR catches
    up (discovery and static registry rows always win at merge time). Accepted
    rows are also persisted atomically so a restart does not hide them again.

    Insertion order is the eviction order: re-observing a live model moves it
    to the most-recent end (LRU-on-hit), and the oldest entry is evicted once
    the cap is reached. Never observe before the upstream has accepted the
    model — use `_deferred_jetbrains_model_observation` so typo'd ids that the
    upstream rejects with a 404 cannot pollute the advertised list.
    """
    native = _dynamic_jetbrains_native_id(model)
    if native is None:
        return
    key = f"{JETBRAINS_DYNAMIC_MODEL_PREFIX}{native}"
    with _OBSERVED_JETBRAINS_MODELS_WRITE_LOCK:
        observed = getattr(state, "observed_jetbrains_models", None)
        if observed is None:
            observed = {}
            state.observed_jetbrains_models = observed
        before = _persistable_observed_jetbrains_models(observed)
        if key in observed:
            del observed[key]
        while len(observed) >= _OBSERVED_JETBRAINS_MODELS_CAP:
            observed.pop(next(iter(observed)), None)
        observed[key] = None
        after = _persistable_observed_jetbrains_models(observed)
        if after != before:
            _persist_observed_jetbrains_models(state, after)


def _sse_event_fields(event_text: Any) -> tuple[str | None, dict[str, Any] | None]:
    """Parse one complete SSE event into (event name, JSON data payload).

    Either side may be absent: the `event:` line is optional in these protocols,
    and the data may be missing, `[DONE]`, or non-JSON. Both are returned so an
    `event: error` frame rejects no matter how shapeless its data payload is.
    """
    if isinstance(event_text, bytes):
        try:
            event_text = event_text.decode("utf-8")
        except UnicodeDecodeError:
            return None, None
    if not isinstance(event_text, str):
        return None, None
    event_name: str | None = None
    payload: dict[str, Any] | None = None
    for line in event_text.splitlines():
        if line.startswith("event:"):
            event_name = line[len("event:"):].strip() or None
        elif line.startswith("data:"):
            data = line[len("data:"):].strip()
            if not data or data == "[DONE]":
                continue
            try:
                parsed = json.loads(data)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict):
                payload = parsed
    return event_name, payload


def _sse_event_data_payload(event_text: Any) -> dict[str, Any] | None:
    """Parse the JSON data payload of one complete SSE event, or None when absent."""
    _name, payload = _sse_event_fields(event_text)
    return payload


_SSE_ERROR_EVENT_NAMES = frozenset({"error", "response.failed", "response.error"})

_ANTHROPIC_VALID_STREAM_EVENTS = frozenset({
    "message_start", "content_block_start", "content_block_delta",
    "content_block_stop", "message_delta", "message_stop",
})
# LiteLLM's Messages-to-completion transformation fabricates `message_start` when the
# stream opens — before any upstream byte — so only content-bearing events count there.
_ANTHROPIC_TRANSFORMED_CONTENT_EVENTS = frozenset({
    "content_block_start", "content_block_delta", "content_block_stop",
    "message_delta", "message_stop",
})
_RESPONSES_VALID_STREAM_EVENTS = frozenset({
    "response.created", "response.in_progress", "response.output_item.added",
    "response.content_part.added", "response.output_text.delta", "response.output_text.done",
    "response.completed", "response.incomplete",
})


def _stream_observation_verdict(payload: Any, protocol: str, *, event_name: str | None = None) -> bool | None:
    """Tri-state verdict for dynamic-model observation on native upstream streams.

    True — a clearly valid protocol event (explicit per-protocol allowlist, no
    error indicators): the upstream accepted the model and started serving.
    False — a semantic error: an error-named SSE event (`event: error` /
    `response.failed` / `response.error`) no matter how shapeless its data, or an
    error type/key/failed status in the payload itself. None — inconclusive
    (unknown type, empty or unparseable payload, keep-alive `ping`, synthetic
    `message_start` on transformed streams): keep evaluating later events. There
    is deliberately no catch-all accept — anything unrecognized stays inconclusive.
    """
    if event_name in _SSE_ERROR_EVENT_NAMES:
        return False
    if not isinstance(payload, dict) or not payload:
        return None
    if payload.get("type") == "error" or bool(payload.get("error")):
        return False
    event_type = payload.get("type")
    if event_type in {"response.failed", "response.error"}:
        return False
    response = payload.get("response")
    if isinstance(response, dict) and response.get("status") in {"failed", "cancelled", "error"}:
        return False
    if payload.get("status") in {"failed", "cancelled", "error"}:
        return False
    if protocol == "anthropic_messages":
        return True if event_type in _ANTHROPIC_VALID_STREAM_EVENTS else None
    if protocol == "anthropic_messages_transformed":
        return True if event_type in _ANTHROPIC_TRANSFORMED_CONTENT_EVENTS else None
    return True if event_type in _RESPONSES_VALID_STREAM_EVENTS else None


class _StreamObservationGate:
    """Decides a deferred dynamic-model observation from the upstream event stream.

    Raw byte chunks pass through to the client untouched and unbuffered; the gate
    only mirrors them into a small parse buffer so the verdict waits for the first
    *complete* SSE event instead of firing on the first byte chunk — upstream
    semantic rejections arrive as HTTP 200 streams whose first event is an error,
    and those must never observe the model. Evaluation continues across events
    until the first conclusive verdict.

    Hardening notes:
    - Line endings are normalized (`\r\n`/bare `\r` → `\n`) only inside this
      parse copy — the bytes yielded to the client are never altered. Every CR
      emits its newline immediately; when a chunk ends in CR and the next chunk
      begins with LF, that leading LF is dropped as the second half of a split
      CRLF pair, so nothing ever needs flushing at end of stream.
    - The parse buffer is bounded (64 KiB). Overflow closes the gate undecided
      (fail-closed: never commits) while passthrough continues unaffected.
    - Transformed protocols (LiteLLM-fabricated event skeletons) additionally
      require raw upstream provenance: a callable proving the real upstream
      stream produced a valid non-error event before any commit.
    """

    PARSE_BUFFER_LIMIT = 64 * 1024

    def __init__(
        self,
        commit: Callable[[], None] | None,
        protocol: str,
        *,
        provenance_valid: Callable[[], bool] | None = None,
    ) -> None:
        self._commit = commit
        self._protocol = protocol
        self._provenance_valid = provenance_valid
        self._decided = commit is None
        self._buffer = bytearray()
        self._crlf_pending_lf = False

    def feed_payload(self, payload: Any) -> None:
        if self._decided:
            return
        verdict = _stream_observation_verdict(payload, self._protocol)
        if verdict is None:
            return
        if verdict:
            if self._provenance_valid is not None and not self._provenance_valid():
                # A genuine upstream-derived event is always preceded by the raw
                # upstream bytes that produced it, so a positive verdict without
                # provenance means a fabricated skeleton event — stay undecided.
                return
            self._decided = True
            if self._commit is not None:
                self._commit()
            return
        self._decided = True

    def feed_sse_text(self, event_text: Any) -> None:
        if self._decided:
            return
        event_name, payload = _sse_event_fields(event_text)
        if event_name is None and payload is None:
            return
        verdict = _stream_observation_verdict(payload, self._protocol, event_name=event_name)
        if verdict is None:
            return
        if verdict:
            if self._provenance_valid is not None and not self._provenance_valid():
                return
            self._decided = True
            if self._commit is not None:
                self._commit()
            return
        self._decided = True

    def feed_chunk(self, chunk: Any) -> None:
        """Mirror one passthrough byte/str chunk; never delays or alters the yield."""
        if self._decided:
            return
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        if not isinstance(chunk, (bytes, bytearray)):
            return
        data = bytes(chunk)
        # Normalize line endings for the parse copy only; the client receives the
        # original bytes untouched. CRs normalize to LF immediately (correct for
        # bare CR); if the previous chunk ended in CR and this one opens with LF,
        # the pair was a split CRLF whose newline the CR already produced — so the
        # leading LF is dropped rather than counted twice.
        if self._crlf_pending_lf and data:
            if data.startswith(b"\n"):
                data = data[1:]
            self._crlf_pending_lf = False
        if data.endswith(b"\r"):
            self._crlf_pending_lf = True
        self._append_normalized(data)
        self._drain_events()

    def _append_normalized(self, data: bytes) -> None:
        if self._decided or not data:
            return
        normalized = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if len(self._buffer) + len(normalized) > self.PARSE_BUFFER_LIMIT:
            # Fail-closed: a stream that never frames a complete event within the
            # bound must not grow memory nor observe the model. Passthrough is
            # unaffected because buffering here is only a mirror.
            self._decided = True
            self._buffer = bytearray()
            return
        self._buffer += normalized

    def _drain_events(self) -> None:
        while not self._decided:
            boundary = self._buffer.find(b"\n\n")
            if boundary < 0:
                return
            raw_event = bytes(self._buffer[:boundary])
            del self._buffer[: boundary + 2]
            self.feed_sse_text(raw_event)
        if self._decided:
            self._buffer = bytearray()


def _litellm_upstream_provenance_valid(transport: Any) -> Callable[[], bool]:
    """Provenance probe for LiteLLM-transformed streams: true only once the raw
    upstream response stream has produced a valid non-error SSE event. Genuine
    upstream-derived transformed events are always preceded by the upstream bytes
    that caused them, so this never blocks a real stream — it only stops commits
    on skeleton events fabricated over empty or error-only upstreams."""

    def check() -> bool:
        handler = getattr(transport, "handler", None)
        provenance = getattr(handler, "upstream_provenance", None)
        if provenance is None:
            return False
        return bool(provenance.saw_valid_event and not provenance.saw_error_event)

    return check


def _anthropic_message_payload_is_valid(payload: Any) -> bool:
    """Positive acceptance for a non-stream Anthropic Messages result payload."""
    return (
        isinstance(payload, dict)
        and payload.get("type") == "message"
        and isinstance(payload.get("content"), list)
        and not payload.get("error")
    )


def _responses_payload_is_valid(payload: Any) -> bool:
    """Semantic-error rejection for a non-stream Responses result payload.

    Negative filtering rather than a status allowlist: upstreams may omit
    `status` or add newer terminal states, but a semantic rejection always
    surfaces as an `error` type/key or a failed/cancelled status.
    """
    if not isinstance(payload, dict):
        return False
    if payload.get("type") == "error" or payload.get("error"):
        return False
    if payload.get("status") in {"failed", "cancelled", "error"}:
        return False
    return True


def _deferred_jetbrains_model_observation(state: Any, model: Any) -> Callable[[], None]:
    """Return a commit closure recording a dynamic model once the upstream accepts it.

    Routes build the closure where the model is resolved and invoke it only after
    a successful upstream response (non-stream) or the first valid upstream event
    (stream); anything else — a typo the upstream 404s, a malformed id — must never
    reach `/v1/models`. The closure is idempotent and a no-op for non-dynamic or
    invalid ids.
    """
    if _dynamic_jetbrains_native_id(model) is None:
        return lambda: None
    committed = False

    def commit() -> None:
        nonlocal committed
        if committed:
            return
        committed = True
        _observe_dynamic_jetbrains_model(state, model)

    return commit


def _model_in_list(model_id: str) -> bool:
    patterns = [p.strip() for p in _vertex_mod.MODEL_LIST_INCLUDE.split(",") if p.strip()]
    if not patterns:
        return True
    return any(fnmatch.fnmatchcase(model_id, pattern) for pattern in patterns)


def _select_chat_client(request: Request, provider: str) -> Any:
    if provider == "ollama":
        return request.app.state.ollama_chat_client
    if provider == "foundry":
        return request.app.state.foundry_chat_client
    if provider == "jetbrains":
        return request.app.state.jetbrains_chat_client
    if provider in {"openai_compat", "openai_compatible"}:
        return request.app.state.openai_compatible_chat_client
    return request.app.state.vertex_chat_client


def _validate_outgoing_messages(messages: list[dict[str, Any]], provider: str, cfg: dict[str, Any] | None, model: str) -> None:
    from openai_compatible_bridge.core.images import validate_messages

    cfg = cfg or {}
    if provider == "jetbrains":
        protocol = cfg.get("protocol") or infer_jetbrains_protocol(cfg.get("provider_model", model))
    elif provider == "foundry":
        protocol = cfg.get("protocol") or "openai_chat_completions"
    elif provider == "vertex":
        protocol = "openai_chat_completions" if cfg.get("api") == "openapiChatCompletions" else "google_generate_content"
    elif provider in {"openai_compat", "openai_compatible"}:
        protocol = "openai_chat_completions"
    elif provider == "ollama":
        protocol = "ollama_chat"
    else:
        protocol = "unsupported"
    validate_messages(messages, provider, protocol)


@app.get("/v1/models", response_model=None)
async def list_models(request: Request, authorization: str | None = Header(default=None)) -> JSONResponse | dict[str, Any]:
    if not _wrapper_credential_valid(_bearer_credential(authorization)):
        return openai_error_response(
            message="Invalid wrapper API key.",
            status_code=401,
            error_type="authentication_error",
            code="invalid_api_key",
        )
    discovery = request.app.state.junie_discovery
    discovered = await discovery.refresh()
    registered = current_allowed_models()
    rows = [(_model_object(m) if m in registered else _discovered_jetbrains_model_object(m, discovered[m]))
            for m in sorted(registered | discovered.keys()) if _model_in_list(m)]
    observed = getattr(request.app.state, "observed_jetbrains_models", None) or {}
    for m in sorted(observed):
        if m in registered or m in discovered or not _model_in_list(m):
            continue
        native = _dynamic_jetbrains_native_id(m)
        if native:
            rows.append(_discovered_jetbrains_model_object(m, _dynamic_jetbrains_fallback_cfg(native, discovered)))
    return JSONResponse(
        content={"object": "list", "data": rows},
        headers={"Cache-Control": "no-store", "X-Junie-Discovery-Status":
                 "disabled" if not discovery.enabled else "stale" if discovery.stale else "fresh"},
    )


@app.get("/v1/models/{model_id:path}", response_model=None)
async def retrieve_model(
    model_id: str, request: Request, authorization: str | None = Header(default=None)
) -> JSONResponse | dict[str, Any]:
    if not _wrapper_credential_valid(_bearer_credential(authorization)):
        return openai_error_response(
            message="Invalid wrapper API key.",
            status_code=401,
            error_type="authentication_error",
            code="invalid_api_key",
        )
    discovered = await request.app.state.junie_discovery.refresh() if model_id.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX) else {}
    if model_id not in current_allowed_models() and model_id in discovered:
        return _discovered_jetbrains_model_object(model_id, discovered[model_id])
    # Dynamic rows are retrievable only once they are actually advertised in the
    # list — i.e. after the upstream has accepted them at least once. Answering
    # 200 for arbitrary well-formed ids would disagree with the list output and
    # leak traversal-ish or typo'd ids as if they were real models.
    if model_id not in current_allowed_models() and model_id.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX):
        native = _dynamic_jetbrains_native_id(model_id)
        observed = getattr(request.app.state, "observed_jetbrains_models", None) or {}
        canonical = f"{JETBRAINS_DYNAMIC_MODEL_PREFIX}{native}" if native else None
        if canonical and canonical in observed and _model_in_list(canonical):
            return _discovered_jetbrains_model_object(canonical, _dynamic_jetbrains_fallback_cfg(native, discovered))
    if model_id not in current_allowed_models():
        return openai_error_response(
            message=f"The model '{model_id}' does not exist.",
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
            param="model",
        )
    return _model_object(model_id)


@app.post("/v1/embeddings", response_model=None)
async def create_embeddings(
    payload: OpenAIEmbeddingsRequest,
    request: Request,
    authorization: str | None = Header(default=None),
    x_vertex_task_type: str | None = Header(default=None, alias="X-Vertex-Task-Type"),
    x_vertex_title: str | None = Header(default=None, alias="X-Vertex-Title"),
) -> JSONResponse | dict[str, Any]:
    if not _wrapper_credential_valid(_bearer_credential(authorization)):
        return openai_error_response(
            message="Invalid wrapper API key.",
            status_code=401,
            error_type="authentication_error",
            code="invalid_api_key",
        )

    blocked_response = _vertex_blocked_openai_response(payload.model, "embedding")
    if blocked_response is not None:
        return blocked_response

    allowed = current_allowed_models()
    if payload.model not in allowed:
        return openai_error_response(
            message=f"The model '{payload.model}' does not exist. Allowed: {sorted(allowed)}",
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
            param="model",
        )

    _embed_cfg = _main_model_config(payload.model)
    if _embed_cfg and _embed_cfg.get("kind") != "embedding":
        return openai_error_response(
            message=f"The model '{payload.model}' is not an embedding model.",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_model",
            param="model",
        )
    if _embed_cfg is not None:
        blocked_response = _vertex_blocked_openai_response(payload.model, "embedding", provider=_embed_cfg.get("provider", "vertex"))
        if blocked_response is not None:
            return blocked_response


    if payload.dimensions is not None and payload.dimensions < 1:
        return openai_error_response(
            message="dimensions must be >= 1.",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_dimensions",
            param="dimensions",
        )

    try:
        texts = coerce_string_inputs(payload.input)
    except ValueError as exc:
        return openai_error_response(
            message=str(exc),
            status_code=400,
            error_type="invalid_request_error",
            code="unsupported_input_shape",
            param="input",
        )
    if not texts:
        return openai_error_response(
            message="input must not be empty.",
            status_code=400,
            error_type="invalid_request_error",
            code="empty_input",
            param="input",
        )

    task_type = x_vertex_task_type or VERTEX_TASK_TYPE_DEFAULT
    if task_type not in SUPPORTED_TASK_TYPES:
        return openai_error_response(
            message=f"Unsupported task type: {task_type}",
            status_code=400,
            error_type="invalid_request_error",
            code="unsupported_task_type",
            param="X-Vertex-Task-Type",
        )

    accounting = _cost_accounting(request) or DisabledCostAccounting()
    try:
        async with accounting.reservation(
            endpoint="embeddings",
            model=payload.model,
            forecast_usage=_embedding_forecast_usage(texts),
            provider=(_embed_cfg or {}).get("provider", "vertex"),
            consumer=_consumer_id(request),
        ) as ctx:
            vertex_client: VertexEmbeddingClient = request.app.state.vertex_client
            provider_model = (_embed_cfg or {}).get("provider_model", payload.model)

            chunk_results = await vertex_client.embed(
                model=provider_model,
                texts=texts,
                dimensions=payload.dimensions,
                task_type=task_type,
                title=x_vertex_title,
                resolved_config=_embed_cfg,
            )

            data: list[dict[str, Any]] = []
            total_tokens = 0
            for index, item in enumerate(chunk_results):
                values = item.get("values")
                if not isinstance(values, list):
                    ctx.complete_attempt(NormalizedUsage(), "malformed_upstream_response")
                    return openai_error_response(
                        message="Malformed Vertex AI response: embeddings.values missing.",
                        status_code=502,
                        error_type="api_error",
                        code="bad_gateway",
                    )
                try:
                    total_tokens += int(item.get("token_count", 0))
                except (TypeError, ValueError):
                    pass
                data.append(
                    {
                        "object": "embedding",
                        "index": index,
                        "embedding": encode_embedding(values, payload.encoding_format),
                    }
                )

            ctx.complete(NormalizedUsage(embedding_tokens=total_tokens, total_tokens=total_tokens))
            return {
                "object": "list",
                "data": data,
                "model": payload.model,
                "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            }
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
        )


def _new_chat_completion_id() -> str:
    """매 요청 고유한 OpenAI 호환 chat completion id를 생성한다."""
    return f"chatcmpl-{uuid.uuid4().hex[:16]}"


class CostManagedStreamingResponse(StreamingResponse):
    def __init__(self, content: Any, *, cost_context: BudgetReservationContext, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._cost_context = cost_context

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._cost_context.finalize_interrupted_stream("client_disconnect")


_PROVIDER_NATIVE_USAGE_KEYS = frozenset({"cache_read_input_tokens", "cache_creation_input_tokens"})


def _public_openai_usage(usage: Any) -> dict[str, Any]:
    """Usage dict for public OpenAI-shaped responses.

    The bridge's internal usage carries provider-native counters (Anthropic cache
    read/creation) for accounting; those are not part of the OpenAI schema, whose
    cache evidence belongs in `prompt_tokens_details.cached_tokens` — already
    normalized upstream. Everything else (details objects included) passes through.
    """
    if not isinstance(usage, dict):
        return {}
    return {key: copy.deepcopy(value) for key, value in usage.items() if key not in _PROVIDER_NATIVE_USAGE_KEYS}


def _chat_completions_stream(
    chat_client: VertexChatClient,
    payload: "OpenAIChatRequest",
    messages: list[dict[str, Any]],
    ctx: BudgetReservationContext,
    provider_model: str | None = None,
    resolved_config: dict[str, Any] | None = None,
    provider: str = "vertex",
    observe_commit: Callable[[], None] | None = None,
) -> StreamingResponse:
    """stream=true 요청을 OpenAI 호환 SSE로 변환하는 StreamingResponse를 만든다."""
    completion_id = _new_chat_completion_id()
    ctx.is_stream = True
    include_usage = _should_include_stream_usage(payload)

    def _chunk(delta: dict[str, Any], finish_reason: str | None) -> str:
        obj = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload.model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    async def event_generator():
        first = True
        final_finish_reason: str | None = None
        accumulated_text_parts: list[str] = []
        stream_usage_details: dict[str, Any] = {}
        try:
            async with ctx:
                stream_kwargs = {
                    "model": provider_model or payload.model,
                    "messages": messages,
                    "max_tokens": _effective_max_tokens(_chat_max_tokens(payload), provider, resolved_config),
                    "temperature": payload.temperature,
                    "top_p": payload.top_p,
                    "stop": payload.stop,
                    "response_format": payload.response_format,
                }
                if payload.tools is not None:
                    stream_kwargs["tools"] = payload.tools
                if payload.tool_choice is not None:
                    stream_kwargs["tool_choice"] = payload.tool_choice
                if payload.parallel_tool_calls is not None:
                    stream_kwargs["parallel_tool_calls"] = payload.parallel_tool_calls
                if provider == "ollama":
                    stream_kwargs["reasoning_effort"] = payload.reasoning_effort
                    stream_kwargs["reasoning"] = payload.reasoning
                elif resolved_config is not None:
                    if provider in {"foundry", "jetbrains"}:
                        stream_kwargs["reasoning_effort"] = payload.reasoning_effort
                    elif provider in {"openai_compat", "openai_compatible"} and payload.reasoning_effort is not None:
                        stream_kwargs["reasoning_effort"] = payload.reasoning_effort
                    stream_kwargs["resolved_config"] = resolved_config
                async def events():
                    async for event in chat_client.stream_chat(**stream_kwargs):
                        yield event

                async for event in events():
                    if not ctx.stream_saw_event and observe_commit is not None:
                        observe_commit()
                    ctx.stream_saw_event = True
                    delta_text = event.get("delta_text", "") or ""
                    if delta_text:
                        accumulated_text_parts.append(delta_text)
                    delta_tool_calls = event.get("delta_tool_calls")
                    fr = event.get("finish_reason")
                    if fr is not None:
                        final_finish_reason = fr
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        ctx.actual_usage = _chat_usage_from_mapping(usage)
                        details = usage.get("prompt_tokens_details")
                        if isinstance(details, dict) and details:
                            stream_usage_details.clear()
                            stream_usage_details.update(copy.deepcopy(details))

                    delta: dict[str, Any] = {}
                    if first:
                        delta["role"] = "assistant"
                        first = False
                    if delta_text:
                        delta["content"] = delta_text
                    if delta_tool_calls:
                        delta["tool_calls"] = delta_tool_calls
                    thinking_blocks = event.get("thinking_blocks")
                    if thinking_blocks:
                        delta["thinking_blocks"] = thinking_blocks
                    reasoning_items = event.get("reasoning_items")
                    if reasoning_items:
                        blocks = list(delta.get("thinking_blocks") or [])
                        blocks.extend(
                            {**item, "type": "reasoning_item"}
                            for item in reasoning_items
                            if isinstance(item, dict)
                        )
                        delta["thinking_blocks"] = blocks

                    if delta:
                        yield _chunk(delta, None)
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            error = _cost_tracking_error_response(exc)
            yield f"data: {error.body.decode()}\n\n"
            yield "data: [DONE]\n\n"
            return
        except VertexAPIError as exc:
            err_obj = {
                "error": {
                    "message": exc.message,
                    "type": map_vertex_status_to_openai_type(exc.status_code),
                    "param": None,
                    "code": exc.code,
                }
            }
            yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return

        if first:
            yield _chunk({"role": "assistant"}, None)

        # 종료 청크: finish_reason 담기 (없으면 stop으로 폴백).
        yield _chunk({}, final_finish_reason or "stop")

        if include_usage:
            usage_dict: dict[str, int]
            if ctx.actual_usage is not None:
                usage_dict = {
                    "prompt_tokens": ctx.actual_usage.prompt_tokens,
                    "completion_tokens": ctx.actual_usage.completion_tokens,
                    "total_tokens": ctx.actual_usage.total_tokens,
                }
                if stream_usage_details:
                    usage_dict["prompt_tokens_details"] = copy.deepcopy(stream_usage_details)
            else:
                prompt_tokens = sum(_estimate_text_tokens(m.get("content")) for m in messages)
                completion_tokens = _estimate_text_tokens("".join(accumulated_text_parts))
                usage_dict = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
            usage_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": payload.model,
                "choices": [],
                "usage": usage_dict,
            }
            yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return CostManagedStreamingResponse(
        event_generator(),
        cost_context=ctx,
        media_type="text/event-stream",
    )


def _chat_completions_stream_buffered_structured_repair(
    chat_client: VertexChatClient,
    payload: "OpenAIChatRequest",
    messages: list[dict[str, Any]],
    ctx: BudgetReservationContext,
    *,
    provider_model: str,
    observe_commit: Callable[[], None] | None = None,
) -> StreamingResponse:
    completion_id = _new_chat_completion_id()
    include_usage = _should_include_stream_usage(payload)

    def _chunk(delta: dict[str, Any], finish_reason: str | None) -> str:
        obj = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload.model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    async def event_generator():
        try:
            async with ctx:
                result = await _generate_ollama_with_structured_output_repair(
                    chat_client,
                    payload=payload,
                    messages=messages,
                    provider_model=provider_model,
                    ctx=ctx,
                )
                if observe_commit is not None:
                    observe_commit()
                yield _chunk({"role": "assistant"}, None)
                yield _chunk({"content": result["text"]}, None)
                yield _chunk({}, result.get("finish_reason") or "stop")
                if include_usage:
                    usage_data = result.get("usage")
                    if isinstance(usage_data, dict):
                        usage_dict = {
                            "prompt_tokens": int(usage_data.get("prompt_tokens", 0) or 0),
                            "completion_tokens": int(usage_data.get("completion_tokens", 0) or 0),
                            "total_tokens": int(usage_data.get("total_tokens", 0) or 0),
                        }
                    else:
                        usage_dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                    usage_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": payload.model,
                        "choices": [],
                        "usage": usage_dict,
                    }
                    yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            error = _cost_tracking_error_response(exc)
            yield f"data: {error.body.decode()}\n\n"
            yield "data: [DONE]\n\n"
            return
        except VertexAPIError as exc:
            err_obj = {
                "error": {
                    "message": exc.message,
                    "type": map_vertex_status_to_openai_type(exc.status_code),
                    "param": None,
                    "code": exc.code,
                }
            }
            yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return

    return CostManagedStreamingResponse(
        event_generator(),
        cost_context=ctx,
        media_type="text/event-stream",
    )


@app.post("/v1/chat/completions", response_model=None)
async def create_chat_completions(
    payload: OpenAIChatRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse | dict[str, Any]:
    if not _wrapper_credential_valid(_bearer_credential(authorization)):
        return openai_error_response(
            message="Invalid wrapper API key.",
            status_code=401,
            error_type="authentication_error",
            code="invalid_api_key",
        )

    blocked_response = _vertex_blocked_openai_response(payload.model, "chat")
    if blocked_response is not None:
        return blocked_response

    discovered = await request.app.state.junie_discovery.refresh() if payload.model.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX) else {}
    _chat_cfg, model_error = _resolve_chat_model(payload.model, discovered)
    if model_error is not None:
        return model_error
    observe_commit = _deferred_jetbrains_model_observation(request.app.state, payload.model)

    # response_format.type 유효성 검사: 지원하지 않는 type은 400으로 거부한다.
    # 허용 타입은 vertex.SUPPORTED_RESPONSE_FORMAT_TYPES 단일 출처를 공유한다(드리프트 방지).
    if payload.response_format is not None:
        rf_type = payload.response_format.get("type")
        if rf_type not in SUPPORTED_RESPONSE_FORMAT_TYPES:
            return openai_error_response(
                message=f"Unsupported response_format.type: {rf_type!r}. "
                        f"Allowed: {sorted(SUPPORTED_RESPONSE_FORMAT_TYPES)}",
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_request",
                param="response_format",
            )

    provider = (_chat_cfg or {}).get("provider", "vertex")
    blocked_response = _vertex_blocked_openai_response(payload.model, "chat", provider=provider)
    if blocked_response is not None:
        return blocked_response

    try:
        _validate_outgoing_messages([_normalize_chat_message(m) for m in payload.messages], provider, _chat_cfg, payload.model)
    except VertexAPIError as exc:
        return openai_error_response(message=exc.message, status_code=400, error_type="invalid_request_error", code=exc.code, param=exc.stage)

    if provider == "jetbrains" and payload.reasoning is not None:
        effort = payload.reasoning.get("effort")
        if set(payload.reasoning) != {"effort"} or not isinstance(effort, str):
            return openai_error_response(
                message="JetBrains reasoning supports only a string effort.", status_code=400,
                error_type="invalid_request_error", code="unsupported_parameter", param="reasoning",
            )
        if payload.reasoning_effort is not None and payload.reasoning_effort != effort:
            return openai_error_response(
                message="Conflicting reasoning effort values.", status_code=400,
                error_type="invalid_request_error", code="invalid_request", param="reasoning",
            )
        payload.reasoning_effort = effort
    effective_reasoning_effort: Any = payload.reasoning_effort
    if effective_reasoning_effort is None and payload.reasoning is not None:
        if isinstance(payload.reasoning, dict) and "effort" in payload.reasoning:
            effective_reasoning_effort = payload.reasoning.get("effort")
            if effective_reasoning_effort is None:
                effective_reasoning_effort = ""
        else:
            effective_reasoning_effort = ""
    if provider == "jetbrains":
        protocol = (_chat_cfg or {}).get("protocol") or infer_jetbrains_protocol(
            (_chat_cfg or {}).get("provider_model", payload.model)
        )
        try:
            validate_jetbrains_messages(protocol, [_normalize_chat_message(m) for m in payload.messages])
            validate_jetbrains_parameters(
                protocol,
                reasoning_effort=effective_reasoning_effort,
                parallel_tool_calls=payload.parallel_tool_calls,
                response_format=payload.response_format,
            )
        except VertexAPIError as exc:
            param = exc.stage or (
                ("reasoning_effort" if payload.reasoning_effort is not None else "reasoning")
                if effective_reasoning_effort is not None
                else None
            )
            return openai_error_response(
                message=exc.message,
                status_code=exc.status_code,
                error_type=map_vertex_status_to_openai_type(exc.status_code),
                code=exc.code,
                param=param,
            )
    if provider == "openai_compatible":
        provider = "openai_compat"
    provider_model = (_chat_cfg or {}).get("provider_model", payload.model)
    chat_client = _select_chat_client(request, provider)

    messages = [_normalize_chat_message(m) for m in payload.messages]

    accounting = _cost_accounting(request) or DisabledCostAccounting()
    if provider in {"openai_compat", "openai_compatible"} and litellm_chat_provider_enabled(provider):
        from openai_compatible_bridge.litellm_chat import NativeOpenAICompatibleChatClient

        chat_client = NativeOpenAICompatibleChatClient(
            upstream_client=chat_client,
            accounting=accounting,
        )
    if provider == "ollama" and litellm_chat_provider_enabled("ollama"):
        from openai_compatible_bridge.litellm_ollama import NativeOllamaChatClient

        chat_client = NativeOllamaChatClient(
            upstream_client=chat_client,
            accounting=accounting,
        )
    if provider == "vertex" and litellm_chat_provider_enabled("vertex"):
        from openai_compatible_bridge.litellm_vertex import NativeVertexChatClient

        chat_client = NativeVertexChatClient(
            upstream_client=chat_client,
            accounting=accounting,
        )
    if provider == "jetbrains" and litellm_chat_provider_enabled("jetbrains"):
        from openai_compatible_bridge.litellm_jetbrains import NativeJetBrainsChatClient

        chat_client = NativeJetBrainsChatClient(
            upstream_client=chat_client,
            accounting=accounting,
        )
    if provider == "foundry" and litellm_chat_provider_enabled("foundry"):
        from openai_compatible_bridge.litellm_foundry import NativeFoundryChatClient

        chat_client = NativeFoundryChatClient(
            upstream_client=chat_client,
            accounting=accounting,
        )

    # 스트리밍 경로: StreamingResponse가 반환된 뒤 event_generator가 소비되므로
    # outer async with 가 generator 실행 전에 닫혀버린다.
    # 따라서 ctx를 직접 생성해 event_generator 내부 `async with ctx:` 가 라이프사이클을 단독 관리한다.
    if payload.stream:
        ctx = accounting.reservation(
            endpoint="chat",
            model=payload.model,
            forecast_usage=_chat_forecast_usage(payload),
            provider=provider,
            consumer=_consumer_id(request),
        )
        preflight_error = _preflight_reservation_now(ctx)
        if preflight_error is not None:
            return preflight_error
        if _structured_output_repair_applies(
            payload=payload,
            provider=provider,
            provider_model=provider_model,
        ):
            return _chat_completions_stream_buffered_structured_repair(
                chat_client,
                payload,
                messages,
                ctx,
                provider_model=provider_model,
                observe_commit=observe_commit,
            )
        return _chat_completions_stream(
            chat_client,
            payload,
            messages,
            ctx,
            provider_model=provider_model,
            resolved_config=_chat_cfg if provider in {"vertex", "foundry", "openai_compat", "openai_compatible", "jetbrains"} else None,
            provider=provider,
            observe_commit=observe_commit,
        )

    # 비스트리밍 경로: async with 가 요청 완료 전에 닫히므로 정상 동작.
    try:
        async with accounting.reservation(
            endpoint="chat",
            model=payload.model,
            forecast_usage=_chat_forecast_usage(payload),
            provider=provider,
            consumer=_consumer_id(request),
        ) as ctx:
            generate_kwargs = {
                "model": provider_model,
                "messages": messages,
                "max_tokens": _effective_max_tokens(_chat_max_tokens(payload), provider, _chat_cfg),
                "temperature": payload.temperature,
                "top_p": payload.top_p,
                "stop": payload.stop,
                "response_format": payload.response_format,
            }
            if payload.tools is not None:
                generate_kwargs["tools"] = payload.tools
            if payload.tool_choice is not None:
                generate_kwargs["tool_choice"] = payload.tool_choice
            if payload.parallel_tool_calls is not None:
                generate_kwargs["parallel_tool_calls"] = payload.parallel_tool_calls
            if provider in {"foundry", "jetbrains"}:
                generate_kwargs["reasoning_effort"] = payload.reasoning_effort
            elif provider in {"openai_compat", "openai_compatible"} and payload.reasoning_effort is not None:
                generate_kwargs["reasoning_effort"] = payload.reasoning_effort
            if provider in {"vertex", "foundry", "openai_compat", "openai_compatible", "jetbrains"}:
                generate_kwargs["resolved_config"] = _chat_cfg
                result = await chat_client.generate(**generate_kwargs)
                result_usage = _chat_usage_from_mapping(result.get("usage", {}))
                ctx.complete(result_usage)
            elif provider == "ollama":
                result = await _generate_ollama_with_structured_output_repair(
                    chat_client,
                    payload=payload,
                    messages=messages,
                    provider_model=provider_model,
                    ctx=ctx,
                )
            else:
                result = await chat_client.generate(**generate_kwargs)
                result_usage = _chat_usage_from_mapping(result.get("usage", {}))
                ctx.complete(result_usage)

            observe_commit()
            choice_message: dict[str, Any] = {"role": "assistant"}
            if result.get("text") is not None:
                choice_message["content"] = result["text"]
            elif "tool_calls" in result and result["tool_calls"]:
                choice_message["content"] = None
            else:
                choice_message["content"] = ""
            if "tool_calls" in result and result["tool_calls"]:
                choice_message["tool_calls"] = result["tool_calls"]
            if result.get("thinking_blocks"):
                choice_message["thinking_blocks"] = result["thinking_blocks"]
            if result.get("reasoning_items"):
                blocks = list(choice_message.get("thinking_blocks") or [])
                blocks.extend(
                    {**item, "type": "reasoning_item"}
                    for item in result["reasoning_items"]
                    if isinstance(item, dict)
                )
                choice_message["thinking_blocks"] = blocks

            return {
                "id": _new_chat_completion_id(),
                "object": "chat.completion",
                "created": 0,
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "message": choice_message,
                        "finish_reason": result["finish_reason"],
                    }
                ],
                "usage": _public_openai_usage(result.get("usage")),
            }
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
        )


def _anthropic_forecast_usage(messages: list[dict[str, Any]], max_tokens: int) -> NormalizedUsage:
    prompt_tokens = sum(_estimate_text_tokens(m.get("content")) for m in messages)
    return NormalizedUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=max_tokens,
        total_tokens=prompt_tokens + max_tokens,
    )


def _anthropic_generate_kwargs(
    *,
    params: dict[str, Any],
    provider_model: str,
    resolved_config: dict[str, Any] | None,
    provider: str,
) -> dict[str, Any]:
    generate_kwargs: dict[str, Any] = {
        "model": provider_model,
        "messages": params["messages"],
        "max_tokens": _effective_max_tokens(params["max_tokens"], provider, resolved_config),
        "temperature": params["temperature"],
        "top_p": params["top_p"],
        "stop": params["stop"],
    }
    if params["tools"] is not None:
        generate_kwargs["tools"] = params["tools"]
    if params["tool_choice"] is not None:
        generate_kwargs["tool_choice"] = params["tool_choice"]
    if params.get("parallel_tool_calls") is not None:
        generate_kwargs["parallel_tool_calls"] = params["parallel_tool_calls"]
    if provider in {"openai_compat", "openai_compatible", "jetbrains"} and params["reasoning_effort"] is not None:
        generate_kwargs["reasoning_effort"] = params["reasoning_effort"]
    if provider == "foundry":
        generate_kwargs["reasoning_effort"] = None
    if provider in {"vertex", "foundry", "openai_compat", "openai_compatible", "jetbrains"}:
        generate_kwargs["resolved_config"] = resolved_config
    return generate_kwargs


def _anthropic_stream(
    chat_client: Any,
    params: dict[str, Any],
    ctx: BudgetReservationContext,
    provider_model: str,
    resolved_config: dict[str, Any] | None,
    provider: str,
    observe_commit: Callable[[], None] | None = None,
) -> StreamingResponse:
    """Anthropic SSE로 변환하는 StreamingResponse를 만든다."""
    message_id = new_anthropic_message_id()
    ctx.is_stream = True

    async def event_generator():
        state = AnthropicStreamState(message_id=message_id, model=params["model"])
        accumulated_text_parts: list[str] = []
        try:
            async with ctx:
                stream_kwargs = _anthropic_generate_kwargs(
                    params=params,
                    provider_model=provider_model,
                    resolved_config=resolved_config,
                    provider=provider,
                )
                if provider == "ollama":
                    stream_kwargs.pop("tools", None)
                    stream_kwargs.pop("tool_choice", None)
                    stream_kwargs["reasoning_effort"] = None
                    stream_kwargs["reasoning"] = None
                elif provider == "foundry":
                    stream_kwargs["reasoning_effort"] = None
                async for event in chat_client.stream_chat(**stream_kwargs):
                    if not ctx.stream_saw_event and observe_commit is not None:
                        observe_commit()
                    ctx.stream_saw_event = True
                    delta_text = event.get("delta_text", "") or ""
                    if delta_text:
                        accumulated_text_parts.append(delta_text)
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        ctx.actual_usage = _chat_usage_from_mapping(usage)
                    for chunk in state.feed(event):
                        yield chunk
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            error = _cost_tracking_error_response(exc)
            try:
                payload_err = json.loads(error.body.decode())
                err_obj = payload_err.get("error", {})
            except (ValueError, TypeError):
                err_obj = {"message": str(exc), "type": "api_error"}
            yield sse_event(
                {
                    "type": "error",
                    "error": {
                        "type": "rate_limit_error" if isinstance(exc, CostBudgetExceeded) else "api_error",
                        "message": err_obj.get("message", str(exc)),
                    },
                }
            )
            return
        except VertexAPIError as exc:
            yield sse_event(
                {
                    "type": "error",
                    "error": {
                        "type": map_status_to_anthropic_error_type(exc.status_code),
                        "message": exc.message,
                    },
                }
            )
            return

        prompt_tokens = sum(_estimate_text_tokens(m.get("content")) for m in params["messages"])
        for chunk in state.finish(
            prompt_tokens=prompt_tokens, completion_text="".join(accumulated_text_parts)
        ):
            yield chunk

    return CostManagedStreamingResponse(
        event_generator(),
        cost_context=ctx,
        media_type="text/event-stream",
    )


class _NativeStreamingResponse(StreamingResponse):
    def __init__(self, content: Any, *, iterator: AsyncGenerator[bytes, None], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._iterator = iterator

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with suppress(Exception):
                await self._iterator.aclose()


_NATIVE_ANTHROPIC_OPTIONAL_FIELDS = frozenset({
    "container",
    "metadata",
    "output_config",
    "service_tier",
    "stop_sequences",
    "system",
    "temperature",
    "thinking",
    "tool_choice",
    "tools",
    "top_k",
    "top_p",
})


def _native_anthropic_optional_params(
    raw_payload: dict[str, Any],
    params: dict[str, Any],
    provider_model: str | None = None,
) -> dict[str, Any]:
    """Anthropic Messages semantic fields만 native upstream으로 전달한다."""
    optional = {
        key: copy.deepcopy(raw_payload[key])
        for key in _NATIVE_ANTHROPIC_OPTIONAL_FIELDS
        if key in raw_payload and raw_payload[key] is not None
    }
    stop_sequences = optional.get("stop_sequences")
    if isinstance(stop_sequences, str):
        optional["stop_sequences"] = [stop_sequences]
    if optional.get("thinking") is None and (
        params.get("reasoning_effort") is not None
        or supports_anthropic_thinking_binding_controls(provider_model or params.get("model"))
    ):
        optional["thinking"] = {"type": "adaptive"}
    thinking = optional.get("thinking")
    if isinstance(thinking, dict):
        optional["thinking"] = anthropic_thinking_for_model(provider_model or params.get("model"), thinking)
    return optional


def _anthropic_cost_tracking_error_response(
    exc: CostBudgetExceeded | CostConfigError | CostSubsystemUnhealthy,
) -> JSONResponse:
    if isinstance(exc, CostBudgetExceeded):
        return anthropic_error_response(
            message="Cost budget exceeded.",
            status_code=429,
            error_type="rate_limit_error",
        )
    return anthropic_error_response(
        message=str(exc),
        status_code=503,
        error_type="api_error",
    )


def _could_use_native_anthropic_model(model: str) -> bool:
    if not litellm_native_messages_enabled():
        return False
    if model.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX):
        return bool(model[len(JETBRAINS_DYNAMIC_MODEL_PREFIX):].strip())
    cfg = _main_model_config(model)
    if not cfg or cfg.get("provider") != "jetbrains":
        return False
    protocol = cfg.get("protocol") or infer_jetbrains_protocol(cfg.get("provider_model", model))
    return protocol == JETBRAINS_ANTHROPIC_PROTOCOL


async def _litellm_native_anthropic_messages_response(
    request: Request,
    raw_payload: dict[str, Any],
    params: dict[str, Any],
    *,
    resolved_config: dict[str, Any] | None,
    provider_model: str,
    observe_commit: Callable[[], None] | None = None,
) -> JSONResponse | StreamingResponse | dict[str, Any]:
    """Anthropic Messages ingress branch for LiteLLM native JetBrains passthrough."""
    from openai_compatible_bridge.litellm_anthropic import (
        JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION,
        anthropic_request_context,
        iter_anthropic_messages_sse,
        run_anthropic_messages,
    )

    optional_params = _native_anthropic_optional_params(raw_payload, params, provider_model)
    client_extra_headers: dict[str, str] = {}
    # Repeated `anthropic-beta` headers are legal on the wire; merge them all
    # (dedup happens later in `_merge_anthropic_beta_values`).
    beta_values = [value.strip() for value in request.headers.getlist("anthropic-beta") if isinstance(value, str) and value.strip()]
    if beta_values:
        client_extra_headers["anthropic-beta"] = ",".join(beta_values)
    chat_client = _select_chat_client(request, "jetbrains")
    accounting = _cost_accounting(request) or DisabledCostAccounting()
    max_tokens = _effective_max_tokens(params["max_tokens"], "jetbrains", resolved_config) or 4096
    forecast_usage = _anthropic_forecast_usage(params["messages"], params["max_tokens"])

    if params["stream"]:
        ctx = accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider="jetbrains",
            consumer=_consumer_id(request),
        )
        context = anthropic_request_context(
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            stream=True,
            extra_headers=client_extra_headers or None,
        )
        iterator = iter_anthropic_messages_sse(
            registration=JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION,
            context=context,
            messages=copy.deepcopy(raw_payload["messages"]),
            max_tokens=max_tokens,
            optional_params=optional_params,
        )
        try:
            async with ctx:
                first = await anext(iterator, None)
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            return _anthropic_cost_tracking_error_response(exc)
        except VertexAPIError as exc:
            return anthropic_error_response(
                message=exc.message,
                status_code=exc.status_code,
                error_type=map_status_to_anthropic_error_type(exc.status_code),
            )
        except BaseException:
            with suppress(Exception):
                await iterator.aclose()
            raise
        if first is None:
            with suppress(Exception):
                await iterator.aclose()
            return anthropic_error_response(
                message="JetBrains returned an empty Anthropic Messages event stream.",
                status_code=502,
                error_type="api_error",
            )
        observation_gate = _StreamObservationGate(observe_commit, "anthropic_messages")

        async def event_generator():
            observation_gate.feed_chunk(first)
            yield first
            try:
                async for chunk in iterator:
                    observation_gate.feed_chunk(chunk)
                    yield chunk
            except VertexAPIError as exc:
                yield sse_event(
                    {
                        "type": "error",
                        "error": {
                            "type": map_status_to_anthropic_error_type(exc.status_code),
                            "message": exc.message,
                        },
                    }
                )

        return _NativeStreamingResponse(
            event_generator(),
            iterator=iterator,
            media_type="text/event-stream",
        )

    context = anthropic_request_context(
        chat_client=chat_client,
        resolved_config=resolved_config,
        provider_model=provider_model,
        accounting=accounting,
        stream=False,
        extra_headers=client_extra_headers or None,
    )
    try:
        async with accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider="jetbrains",
            consumer=_consumer_id(request),
        ):
            result = await run_anthropic_messages(
                registration=JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION,
                context=context,
                messages=copy.deepcopy(raw_payload["messages"]),
                max_tokens=max_tokens,
                optional_params=optional_params,
            )
            if not isinstance(result, dict):
                raise VertexAPIError(
                    502,
                    "JetBrains returned a malformed Anthropic Messages payload.",
                    code="bad_gateway",
                )
            if observe_commit is not None and _anthropic_message_payload_is_valid(result):
                observe_commit()
            return result
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _anthropic_cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return anthropic_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_status_to_anthropic_error_type(exc.status_code),
        )



async def _litellm_bridge_anthropic_messages_response(
    request: Request,
    raw_payload: dict[str, Any],
    *,
    params: dict[str, Any],
    resolved_config: dict[str, Any] | None,
    provider: str,
    provider_model: str,
    protocol: str | None,
    observe_commit: Callable[[], None] | None = None,
) -> JSONResponse | StreamingResponse | dict[str, Any] | None:
    """Messages ingress branch for non-Anthropic providers through LiteLLM's chat bridge."""
    from litellm.llms.anthropic.messages.adapters.handler import (
        LiteLLMMessagesToCompletionTransformationHandler,
    )

    from openai_compatible_bridge.core.metered_http import _StreamUsage
    from openai_compatible_bridge.litellm_wave3 import (
        Wave3UnsupportedRoute,
        close_wave3_transport,
        map_wave3_exception,
        open_wave3_transport,
        record_usage_object,
        record_wire_usage,
        resolve_wave3_route,
        usage_from_wire_payload,
    )

    try:
        route = resolve_wave3_route(
            provider=provider,
            resolved_config=resolved_config,
            provider_model=provider_model,
            protocol=protocol,
            stream=bool(params["stream"]),
            has_tools=params.get("tools") is not None,
            reasoning_effort=None if provider in {"vertex", "ollama"} else params.get("reasoning_effort"),
        )
    except Wave3UnsupportedRoute:
        return None

    chat_client = _select_chat_client(request, provider)
    accounting = _cost_accounting(request) or DisabledCostAccounting()
    max_tokens = _effective_max_tokens(params["max_tokens"], provider, resolved_config) or params["max_tokens"]
    forecast_usage = _anthropic_forecast_usage(params["messages"], params["max_tokens"])
    stop_sequences = raw_payload.get("stop_sequences")
    if isinstance(stop_sequences, str):
        stop_sequences = [stop_sequences]

    wire_contract: dict[str, Any] = {
        "messages": copy.deepcopy(params["messages"]),
        "max_tokens": max_tokens,
    }
    for key in ("temperature", "top_p", "stop", "tools", "tool_choice", "parallel_tool_calls"):
        if params.get(key) is not None:
            wire_contract[key] = copy.deepcopy(params[key])

    adapter_kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "messages": copy.deepcopy(raw_payload["messages"]),
        "model": route.litellm_model,
        "metadata": copy.deepcopy(raw_payload.get("metadata")),
        "stop_sequences": copy.deepcopy(stop_sequences),
        "stream": bool(params["stream"]),
        "system": copy.deepcopy(raw_payload.get("system")),
        "temperature": raw_payload.get("temperature"),
        "thinking": copy.deepcopy(raw_payload.get("thinking")),
        "tool_choice": copy.deepcopy(raw_payload.get("tool_choice")),
        "tools": copy.deepcopy(raw_payload.get("tools")),
        "top_k": raw_payload.get("top_k"),
        "top_p": raw_payload.get("top_p"),
        "output_format": copy.deepcopy(raw_payload.get("output_format")),
        "output_config": copy.deepcopy(raw_payload.get("output_config")),
        "custom_llm_provider": route.litellm_provider,
    }
    adapter_kwargs = {key: value for key, value in adapter_kwargs.items() if value is not None}

    if params["stream"]:
        ctx = accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider=provider,
            consumer=_consumer_id(request),
        )
        preflight_error = _preflight_reservation_now(ctx)
        if preflight_error is not None:
            try:
                payload_err = json.loads(preflight_error.body.decode())
                err_obj = payload_err.get("error", {})
            except (ValueError, TypeError):
                err_obj = {}
            if preflight_error.status_code == 429:
                return anthropic_error_response(
                    message=err_obj.get("message", "Cost budget exceeded."),
                    status_code=429,
                    error_type="rate_limit_error",
                )
            return anthropic_error_response(
                message=err_obj.get("message", "Cost tracking unavailable."),
                status_code=503,
                error_type="api_error",
            )
        ctx.is_stream = True
        await ctx.__aenter__()
        transport = None
        stream = None
        try:
            transport = await open_wave3_transport(
                route=route,
                chat_client=chat_client,
                resolved_config=resolved_config,
                provider_model=provider_model,
                accounting=accounting,
                stream=True,
                chat_request=wire_contract,
            )
            stream = await LiteLLMMessagesToCompletionTransformationHandler.async_anthropic_messages_handler(
                **adapter_kwargs,
                **transport.completion_kwargs,
            )
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            await ctx.__aexit__(type(exc), exc, exc.__traceback__)
            if transport is not None:
                await close_wave3_transport(transport)
            return _anthropic_cost_tracking_error_response(exc)
        except Exception as exc:
            mapped = map_wave3_exception(transport, exc) if transport is not None else exc
            await ctx.__aexit__(type(mapped), mapped, mapped.__traceback__)
            if transport is not None:
                await close_wave3_transport(transport)
            if isinstance(mapped, VertexAPIError):
                return anthropic_error_response(
                    message=mapped.message,
                    status_code=mapped.status_code,
                    error_type=map_status_to_anthropic_error_type(mapped.status_code),
                )
            raise

        async def event_generator():
            observer = _StreamUsage("chat", provider)
            observation_gate = _StreamObservationGate(
                observe_commit,
                "anthropic_messages_transformed",
                provenance_valid=_litellm_upstream_provenance_valid(transport),
            )
            decoder = __import__("codecs").getincrementaldecoder("utf-8")()
            sse_buffer = ""

            def rewrite_event(raw_event: str) -> str:
                lines: list[str] = []
                for line in raw_event.splitlines():
                    observer.feed_line(line)
                    if not line.startswith("data: "):
                        lines.append(line)
                        continue
                    raw_data = line[len("data: ") :]
                    try:
                        payload = json.loads(raw_data)
                    except (TypeError, ValueError):
                        lines.append(line)
                        continue
                    if isinstance(payload, dict):
                        observation_gate.feed_payload(payload)
                    message = payload.get("message") if isinstance(payload, dict) else None
                    if isinstance(message, dict):
                        message["model"] = params["model"]
                    lines.append("data: " + json.dumps(payload, ensure_ascii=False))
                return "\n".join(lines) + "\n\n"

            def pop_events(*, final: bool = False) -> list[str]:
                nonlocal sse_buffer
                events: list[str] = []
                while "\n\n" in sse_buffer:
                    raw_event, sse_buffer = sse_buffer.split("\n\n", 1)
                    events.append(rewrite_event(raw_event))
                if final:
                    if sse_buffer:
                        for line in sse_buffer.splitlines():
                            observer.feed_line(line)
                        events.append(sse_buffer)
                        sse_buffer = ""
                    observer.finish()
                return events

            try:
                async for chunk in stream:
                    if isinstance(chunk, str):
                        chunk = chunk.encode("utf-8")
                    sse_buffer += decoder.decode(bytes(chunk))
                    for event_bytes in pop_events():
                        yield event_bytes.encode("utf-8")
                sse_buffer += decoder.decode(b"", final=True)
                for event_bytes in pop_events(final=True):
                    yield event_bytes.encode("utf-8")
                usage = observer.usage
                if usage is not None:
                    ctx.complete(usage)
                    transport.handler.record_usage(usage)
                await ctx.__aexit__(None, None, None)
            except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
                await ctx.__aexit__(type(exc), exc, exc.__traceback__)
                yield sse_event(
                    {
                        "type": "error",
                        "error": {
                            "type": "rate_limit_error" if isinstance(exc, CostBudgetExceeded) else "api_error",
                            "message": str(exc),
                        },
                    }
                ).encode("utf-8")
            except Exception as exc:
                mapped = map_wave3_exception(transport, exc)
                await ctx.__aexit__(type(mapped), mapped, mapped.__traceback__)
                if isinstance(mapped, VertexAPIError):
                    yield sse_event(
                        {
                            "type": "error",
                            "error": {
                                "type": map_status_to_anthropic_error_type(mapped.status_code),
                                "message": mapped.message,
                            },
                        }
                    ).encode("utf-8")
                else:
                    raise
            finally:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    with suppress(Exception):
                        await aclose()
                await close_wave3_transport(transport)

        return CostManagedStreamingResponse(
            event_generator(),
            cost_context=ctx,
            media_type="text/event-stream",
        )

    transport = None
    try:
        async with accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider=provider,
            consumer=_consumer_id(request),
        ) as ctx:
            transport = await open_wave3_transport(
                route=route,
                chat_client=chat_client,
                resolved_config=resolved_config,
                provider_model=provider_model,
                accounting=accounting,
                stream=False,
                chat_request=wire_contract,
            )
            try:
                result = await LiteLLMMessagesToCompletionTransformationHandler.async_anthropic_messages_handler(
                    **adapter_kwargs,
                    **transport.completion_kwargs,
                )
            except Exception as exc:
                mapped = map_wave3_exception(transport, exc)
                raise mapped from exc
            usage = usage_from_wire_payload(transport)
            if usage is not None:
                ctx.complete(usage)
                transport.handler.record_usage(usage)
            else:
                result_usage = result.get("usage") if isinstance(result, dict) else getattr(result, "usage", None)
                record_wire_usage(transport) or record_usage_object(transport, result_usage)

            payload = _wave3_plain_json(result)
            if not isinstance(payload, dict):
                raise VertexAPIError(502, "LiteLLM returned a malformed Anthropic Messages payload.", code="bad_gateway")
            content_blocks = payload.get("content")
            if isinstance(content_blocks, list) and any(
                isinstance(block, dict) and block.get("type") == "tool_use" for block in content_blocks
            ):
                payload["content"] = [
                    block
                    for block in content_blocks
                    if not (
                        isinstance(block, dict)
                        and block.get("type") == "text"
                        and not str(block.get("text") or "")
                    )
                ]
            payload = {
                key: copy.deepcopy(payload[key])
                for key in ("type", "role", "content", "stop_reason", "stop_sequence", "usage")
                if key in payload
            }
            payload["id"] = new_anthropic_message_id()
            payload["model"] = params["model"]
            if observe_commit is not None:
                observe_commit()
            return payload
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _anthropic_cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return anthropic_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_status_to_anthropic_error_type(exc.status_code),
        )
    finally:
        if transport is not None:
            await close_wave3_transport(transport)


@app.post("/v1/messages", response_model=None)
async def create_anthropic_messages(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
) -> JSONResponse | StreamingResponse | dict[str, Any]:
    """Anthropic Messages ingress. Claude Code / Claude Desktop용 ingress이며,
    내부는 OpenAI-shape 파이프라인(registry 라우팅 + cost gate)을 그대로 탄다."""
    credential = None
    if authorization and authorization.startswith("Bearer "):
        credential = authorization[len("Bearer "):]
    elif x_api_key:
        credential = x_api_key
    if not _wrapper_credential_valid(credential):
        return anthropic_error_response(
            message="Invalid wrapper API key.",
            status_code=401,
            error_type="authentication_error",
        )

    try:
        raw_payload = await request.json()
    except Exception:
        return anthropic_error_response(
            message="Request body must be valid JSON.",
            status_code=400,
            error_type="invalid_request_error",
        )
    legacy_params: dict[str, Any] | None = None
    legacy_parse_error: AnthropicBadRequest | None = None
    try:
        legacy_params = parse_anthropic_chat_params(raw_payload)
    except AnthropicBadRequest as exc:
        legacy_parse_error = exc

    model = raw_payload.get("model") if isinstance(raw_payload, dict) else None
    if not isinstance(model, str) or not model:
        message = legacy_parse_error.message if legacy_parse_error else "model must be a non-empty string."
        return anthropic_error_response(
            message=message, status_code=400, error_type="invalid_request_error"
        )
    if legacy_parse_error is not None and not _could_use_native_anthropic_model(model):
        return anthropic_error_response(
            message=legacy_parse_error.message, status_code=400, error_type="invalid_request_error"
        )

    blocked = _vertex_blocked_info(model, "chat")
    if blocked is not None:
        return anthropic_error_response(message=blocked[1], status_code=403, error_type="permission_error")

    cfg: dict[str, Any] | None
    provider_model: str
    if model.startswith(OLLAMA_DYNAMIC_MODEL_PREFIX):
        native = model[len(OLLAMA_DYNAMIC_MODEL_PREFIX):].strip()
        if not native:
            return anthropic_error_response(
                message="Dynamic Ollama model must use the form 'ollama:<native-model>'.",
                status_code=400,
                error_type="invalid_request_error",
            )
        cfg = {"provider": "ollama", "kind": "chat", "provider_model": native}
        provider_model = native
    elif model.startswith(OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX):
        native = model[len(OPENAI_COMPAT_DYNAMIC_MODEL_PREFIX):].strip()
        if not native:
            return anthropic_error_response(
                message="Dynamic compat model must use the form 'compat:<upstream-model>'.",
                status_code=400,
                error_type="invalid_request_error",
            )
        base_cfg = _openai_compatible_base_config()
        if not base_cfg.get("base_url"):
            return anthropic_error_response(
                message="OPENAI_COMPAT_BASE_URL (or compat:* base_url) is not configured for dynamic compat models.",
                status_code=400,
                error_type="invalid_request_error",
            )
        cfg = dict(base_cfg)
        cfg["provider"] = "openai_compatible"
        cfg["kind"] = "chat"
        cfg["provider_model"] = native
        provider_model = native
    elif model not in _vertex_allowed_models() and model in (discovered := await request.app.state.junie_discovery.refresh() if model.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX) else {}):
        cfg = discovered[model]
        if cfg.get("protocol") is None:
            return anthropic_error_response(
                message="The discovered JetBrains model has an unsupported protocol; configure an explicit registry entry.",
                status_code=400, error_type="invalid_request_error",
            )
        provider_model = cfg["provider_model"]
    elif model not in current_allowed_models() and model.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX):
        native = model[len(JETBRAINS_DYNAMIC_MODEL_PREFIX):].strip()
        if not native:
            return anthropic_error_response(
                message="Dynamic JetBrains model must use the form 'jetbrains:<native-model>'.",
                status_code=400,
                error_type="invalid_request_error",
            )
        cfg = {
            "provider": "jetbrains",
            "kind": "chat",
            "provider_model": native,
        }
        provider_model = native
    elif model not in current_allowed_models():
        return anthropic_error_response(
            message=f"The model '{model}' does not exist.",
            status_code=404,
            error_type="not_found_error",
        )
    else:
        cfg = _main_model_config(model)
        if cfg and cfg.get("kind") != "chat":
            return anthropic_error_response(
                message=f"The model '{model}' is not a chat model.",
                status_code=400,
                error_type="invalid_request_error",
            )
        provider_model = (cfg or {}).get("provider_model", model)

    observe_commit = _deferred_jetbrains_model_observation(request.app.state, model)
    provider = (cfg or {}).get("provider", "vertex")
    blocked = _vertex_blocked_info(model, "chat", provider=provider)
    if blocked is not None:
        return anthropic_error_response(message=blocked[1], status_code=403, error_type="permission_error")

    protocol: str | None = None
    if provider == "jetbrains":
        protocol = (cfg or {}).get("protocol") or infer_jetbrains_protocol(provider_model)
    use_native_messages = (
        litellm_native_messages_enabled()
        and provider == "jetbrains"
        and protocol == JETBRAINS_ANTHROPIC_PROTOCOL
    )

    if use_native_messages:
        try:
            params = parse_native_anthropic_messages_params(raw_payload)
        except AnthropicBadRequest as exc:
            return anthropic_error_response(
                message=exc.message, status_code=400, error_type="invalid_request_error"
            )
    else:
        if legacy_parse_error is not None or legacy_params is None:
            message = legacy_parse_error.message if legacy_parse_error else "Invalid Anthropic Messages request."
            return anthropic_error_response(
                message=message, status_code=400, error_type="invalid_request_error"
            )
        params = legacy_params
        try:
            _validate_outgoing_messages(params["messages"], provider, cfg, provider_model)
        except VertexAPIError as exc:
            return anthropic_error_response(message=exc.message, status_code=400, error_type="invalid_request_error")

    if provider == "jetbrains":
        try:
            if not use_native_messages:
                validate_jetbrains_messages(protocol, params["messages"])
            validate_jetbrains_parameters(
                protocol,
                reasoning_effort=params["reasoning_effort"],
                parallel_tool_calls=params.get("parallel_tool_calls"),
            )
        except VertexAPIError as exc:
            return anthropic_error_response(
                message=exc.message,
                status_code=exc.status_code,
                error_type=map_status_to_anthropic_error_type(exc.status_code),
            )
    if provider == "openai_compatible":
        provider = "openai_compat"
    chat_client = _select_chat_client(request, provider)

    if params["tools"] is not None and not PROVIDER_TOOL_SUPPORT.get(provider, False):
        return anthropic_error_response(
            message=f"Tools are not supported for provider '{provider}'.",
            status_code=400,
            error_type="invalid_request_error",
        )

    accounting = _cost_accounting(request) or DisabledCostAccounting()

    if use_native_messages:
        return await _litellm_native_anthropic_messages_response(
            request,
            raw_payload,
            params,
            resolved_config=cfg,
            provider_model=provider_model,
            observe_commit=observe_commit,
        )

    if litellm_bridge_messages_enabled():
        bridged = await _litellm_bridge_anthropic_messages_response(
            request,
            raw_payload,
            params=params,
            resolved_config=cfg,
            provider=provider,
            provider_model=provider_model,
            protocol=protocol,
            observe_commit=observe_commit,
        )
        if bridged is not None:
            return bridged

    if params["stream"]:
        ctx = accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=_anthropic_forecast_usage(params["messages"], params["max_tokens"]),
            provider=provider,
            consumer=_consumer_id(request),
        )
        preflight_error = _preflight_reservation_now(ctx)
        if preflight_error is not None:
            try:
                payload_err = json.loads(preflight_error.body.decode())
                err_obj = payload_err.get("error", {})
            except (ValueError, TypeError):
                err_obj = {}
            if preflight_error.status_code == 429:
                return anthropic_error_response(
                    message=err_obj.get("message", "Cost budget exceeded."),
                    status_code=429,
                    error_type="rate_limit_error",
                )
            return anthropic_error_response(
                message=err_obj.get("message", "Cost tracking unavailable."),
                status_code=503,
                error_type="api_error",
            )
        return _anthropic_stream(
            chat_client, params, ctx, provider_model, cfg if provider in {"vertex", "foundry", "openai_compat", "openai_compatible", "jetbrains"} else None, provider,
            observe_commit=observe_commit,
        )

    try:
        async with accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=_anthropic_forecast_usage(params["messages"], params["max_tokens"]),
            provider=provider,
            consumer=_consumer_id(request),
        ) as ctx:
            if provider == "ollama":
                result = await chat_client.generate(
                    model=provider_model,
                    messages=params["messages"],
                    max_tokens=params["max_tokens"],
                    temperature=params["temperature"],
                    top_p=params["top_p"],
                    stop=params["stop"],
                )
                ctx.complete(_chat_usage_from_mapping(result.get("usage", {})))
            else:
                generate_kwargs = _anthropic_generate_kwargs(
                    params=params,
                    provider_model=provider_model,
                    resolved_config=cfg,
                    provider=provider,
                )
                result = await chat_client.generate(**generate_kwargs)
                ctx.complete(_chat_usage_from_mapping(result.get("usage", {})))

            observe_commit()
            return openai_result_to_anthropic(
                result, model=params["model"], message_id=new_anthropic_message_id()
            )
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        if isinstance(exc, CostBudgetExceeded):
            return anthropic_error_response(
                message="Cost budget exceeded.", status_code=429, error_type="rate_limit_error"
            )
        return anthropic_error_response(
            message=str(exc), status_code=503, error_type="api_error"
        )
    except VertexAPIError as exc:
        return anthropic_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_status_to_anthropic_error_type(exc.status_code),
        )



def _wave3_plain_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _wave3_plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_wave3_plain_json(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _wave3_plain_json(model_dump(mode="json", exclude_none=True))
        except TypeError:
            return _wave3_plain_json(model_dump(exclude_none=True))
    return value


def _wave3_response_text(response_payload: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in response_payload.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for block in item.get("content") or []:
            if not isinstance(block, dict):
                continue
            text = block.get("text") or block.get("output_text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)




def _wave3_canonical_responses_payload(
    response_payload: dict[str, Any],
    *,
    parallel_tool_calls: bool = True,
    tool_choice: Any = "auto",
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    canonical: dict[str, Any] = {}
    for key in ("id", "object", "created_at", "status", "model", "output", "usage", "incomplete_details"):
        if key in response_payload:
            canonical[key] = copy.deepcopy(response_payload[key])
    canonical["output_text"] = _wave3_response_text(response_payload)
    canonical["parallel_tool_calls"] = parallel_tool_calls
    canonical["tool_choice"] = copy.deepcopy(tool_choice)
    canonical["tools"] = copy.deepcopy(tools or [])
    usage = canonical.get("usage")
    if isinstance(usage, dict):
        canonical_usage: dict[str, Any] = {
            "input_tokens": int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0),
            "output_tokens": int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0),
        }
        canonical_usage["total_tokens"] = int(
            usage.get("total_tokens") or canonical_usage["input_tokens"] + canonical_usage["output_tokens"]
        )
        input_details = copy.deepcopy(usage.get("input_tokens_details")) if isinstance(usage.get("input_tokens_details"), dict) else {}
        output_details = copy.deepcopy(usage.get("output_tokens_details")) if isinstance(usage.get("output_tokens_details"), dict) else {}
        input_details.setdefault("cached_tokens", 0)
        output_details.setdefault("reasoning_tokens", 0)
        canonical_usage["input_tokens_details"] = input_details
        canonical_usage["output_tokens_details"] = output_details
        canonical["usage"] = canonical_usage
    return canonical


def _wave3_usage_from_response_payload(response_payload: dict[str, Any]) -> NormalizedUsage | None:
    usage = response_payload.get("usage")
    if not isinstance(usage, dict):
        return None
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))
    try:
        prompt = int(input_tokens or 0)
        completion = int(output_tokens or 0)
        total = int(usage.get("total_tokens") or prompt + completion)
    except (TypeError, ValueError):
        return None
    return NormalizedUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


def _save_wave3_responses_conversation_state(
    *,
    state_cache: ConversationStateCache,
    response_id: str,
    params: dict[str, Any],
    response_payload: dict[str, Any],
    conversation_state: dict[str, Any],
) -> None:
    tool_calls = conversation_state.get("tool_calls") if isinstance(conversation_state, dict) else []
    text = _wave3_response_text(response_payload)
    assistant_message: dict[str, Any] = {
        "role": "assistant",
        "content": text if text or not tool_calls else None,
    }
    if tool_calls:
        assistant_message["tool_calls"] = copy.deepcopy(tool_calls)
    state_cache.save_response(
        response_id,
        messages=[*copy.deepcopy(params["messages"]), assistant_message],
        custom_tool_names=params.get("custom_tool_names") or set(),
    )
    google_parts = conversation_state.get("google_call_parts") if isinstance(conversation_state, dict) else {}
    if isinstance(google_parts, dict):
        for call_id, part in google_parts.items():
            state_cache.save_google_call_part(str(call_id), part)


async def _litellm_bridge_responses_response(
    request: Request,
    raw_payload: dict[str, Any],
    *,
    params: dict[str, Any],
    resolved_config: dict[str, Any] | None,
    provider: str,
    provider_model: str,
    protocol: str | None,
    state_cache: ConversationStateCache,
    observe_commit: Callable[[], None] | None = None,
) -> JSONResponse | StreamingResponse | dict[str, Any] | None:
    """Responses ingress branch for non-native providers through LiteLLM's chat bridge.

    ``None`` means Wave 3 has no proven parity route and the caller must use the
    unchanged legacy path.
    """
    from openai_compatible_bridge.litellm_tool_parity import (
        build_tool_parity_chat_request,
        run_prepared_litellm_tool_parity_response,
        tool_parity_conversation_state,
    )
    from openai_compatible_bridge.litellm_wave3 import (
        Wave3UnsupportedRoute,
        close_wave3_transport,
        map_wave3_exception,
        normalized_usage_from_token_counts,
        open_wave3_transport,
        record_usage_object,
        record_wire_usage,
        resolve_wave3_route,
        usage_from_wire_payload,
    )

    try:
        route = resolve_wave3_route(
            provider=provider,
            resolved_config=resolved_config,
            provider_model=provider_model,
            protocol=protocol,
            stream=bool(params["stream"]),
            has_tools=params.get("tools") is not None,
            response_format=params.get("response_format"),
            reasoning_effort=params.get("reasoning_effort"),
        )
    except Wave3UnsupportedRoute:
        return None

    try:
        parity_request = build_tool_parity_chat_request(
            raw_payload,
            state_cache=state_cache,
            model=route.litellm_model,
            custom_llm_provider=route.litellm_provider,
            stream=params["stream"],
        )
    except ResponsesBadRequest as exc:
        return openai_error_response(
            message=exc.message,
            status_code=400,
            error_type="invalid_request_error",
            code=exc.code,
            param=exc.param,
        )

    chat_client = _select_chat_client(request, provider)
    accounting = _cost_accounting(request) or DisabledCostAccounting()
    forecast_usage = _anthropic_forecast_usage(params["messages"], params["max_tokens"] or 4096)

    if params["stream"]:
        ctx = accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider=provider,
            consumer=_consumer_id(request),
        )
        preflight_error = _preflight_reservation_now(ctx)
        if preflight_error is not None:
            return preflight_error
        ctx.is_stream = True
        await ctx.__aenter__()
        transport = None
        stream = None
        try:
            transport = await open_wave3_transport(
                route=route,
                chat_client=chat_client,
                resolved_config=resolved_config,
                provider_model=provider_model,
                accounting=accounting,
                stream=True,
                chat_request=parity_request.chat_request,
            )
            stream = await run_prepared_litellm_tool_parity_response(
                parity_request,
                model=route.litellm_model,
                custom_llm_provider=route.litellm_provider,
                stream=True,
                **transport.completion_kwargs,
            )
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            await ctx.__aexit__(type(exc), exc, exc.__traceback__)
            if transport is not None:
                await close_wave3_transport(transport)
            return _cost_tracking_error_response(exc)
        except Exception as exc:
            mapped = map_wave3_exception(transport, exc) if transport is not None else exc
            await ctx.__aexit__(type(mapped), mapped, mapped.__traceback__)
            if transport is not None:
                await close_wave3_transport(transport)
            if isinstance(mapped, VertexAPIError):
                return openai_error_response(
                    message=mapped.message,
                    status_code=mapped.status_code,
                    error_type=map_vertex_status_to_openai_type(mapped.status_code),
                    code=mapped.code,
                )
            raise

        stream_response_id = new_response_id()

        async def event_generator():
            terminal_response: dict[str, Any] | None = None
            terminal_conversation_state: dict[str, Any] = {"tool_calls": [], "google_call_parts": {}}
            sequence_number = 0

            def next_sequence_number() -> int:
                nonlocal sequence_number
                sequence = sequence_number
                sequence_number += 1
                return sequence

            observation_gate = _StreamObservationGate(
                observe_commit,
                "responses",
                provenance_valid=_litellm_upstream_provenance_valid(transport),
            )
            try:
                async for event in stream:
                    payload = _wave3_plain_json(event)
                    if isinstance(payload, dict):
                        observation_gate.feed_payload(payload)
                    if not isinstance(payload, dict):
                        continue
                    event_type = str(payload.get("type") or "")
                    response_payload = payload.get("response")
                    if isinstance(response_payload, dict):
                        response_payload = _wave3_canonical_responses_payload(
                            response_payload,
                            parallel_tool_calls=params.get("parallel_tool_calls") if params.get("parallel_tool_calls") is not None else True,
                            tool_choice=params.get("responses_tool_choice", "auto"),
                            tools=params.get("responses_tools") or [],
                        )
                        response_payload["id"] = stream_response_id
                        response_payload["model"] = params["model"]
                        payload["response"] = response_payload
                    if (
                        event_type in {"response.output_text.delta", "response.output_text.done"}
                        and payload.get("logprobs") is None
                    ):
                        payload["logprobs"] = []
                    payload["sequence_number"] = next_sequence_number()
                    if event_type in {"response.completed", "response.incomplete", "response.failed"}:
                        if isinstance(response_payload, dict):
                            terminal_response = response_payload
                            response_obj = getattr(event, "response", None)
                            terminal_conversation_state = tool_parity_conversation_state(response_obj)
                            usage = _wave3_usage_from_response_payload(response_payload)
                            if usage is not None:
                                ctx.complete(usage)
                                transport.handler.record_usage(usage)
                    yield responses_sse_event(event_type, payload)
                await ctx.__aexit__(None, None, None)
            except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
                await ctx.__aexit__(type(exc), exc, exc.__traceback__)
                yield responses_sse_event(
                    "error",
                    {"error": {"type": "rate_limit_error" if isinstance(exc, CostBudgetExceeded) else "api_error", "message": str(exc), "code": None}},
                    sequence_number=next_sequence_number(),
                )
            except Exception as exc:
                mapped = map_wave3_exception(transport, exc)
                await ctx.__aexit__(type(mapped), mapped, mapped.__traceback__)
                if isinstance(mapped, VertexAPIError):
                    yield responses_sse_event(
                        "error",
                        {"error": {"type": map_vertex_status_to_openai_type(mapped.status_code), "message": mapped.message, "code": mapped.code}},
                        sequence_number=next_sequence_number(),
                    )
                else:
                    raise
            finally:
                aclose = getattr(stream, "aclose", None)
                if aclose is not None:
                    with suppress(Exception):
                        await aclose()
                await close_wave3_transport(transport)

            if terminal_response is not None:
                _save_wave3_responses_conversation_state(
                    state_cache=state_cache,
                    response_id=stream_response_id,
                    params=params,
                    response_payload=terminal_response,
                    conversation_state=terminal_conversation_state,
                )

        return CostManagedStreamingResponse(
            event_generator(),
            cost_context=ctx,
            media_type="text/event-stream",
        )

    transport = None
    try:
        async with accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider=provider,
            consumer=_consumer_id(request),
        ) as ctx:
            transport = await open_wave3_transport(
                route=route,
                chat_client=chat_client,
                resolved_config=resolved_config,
                provider_model=provider_model,
                accounting=accounting,
                stream=False,
                chat_request=parity_request.chat_request,
            )
            try:
                response_obj = await run_prepared_litellm_tool_parity_response(
                    parity_request,
                    model=route.litellm_model,
                    custom_llm_provider=route.litellm_provider,
                    stream=False,
                    **transport.completion_kwargs,
                )
            except Exception as exc:
                mapped = map_wave3_exception(transport, exc)
                raise mapped from exc
            usage = usage_from_wire_payload(transport)
            if usage is not None:
                ctx.complete(usage)
                transport.handler.record_usage(usage)
            else:
                response_usage = getattr(response_obj, "usage", None)
                input_tokens = getattr(response_usage, "input_tokens", 0) if response_usage is not None else 0
                output_tokens = getattr(response_usage, "output_tokens", 0) if response_usage is not None else 0
                total_tokens = getattr(response_usage, "total_tokens", None) if response_usage is not None else None
                usage = normalized_usage_from_token_counts(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                )
                if usage is not None:
                    ctx.complete(usage)
                    transport.handler.record_usage(usage)
                else:
                    record_wire_usage(transport) or record_usage_object(transport, response_usage)

            response_payload = _wave3_plain_json(response_obj)
            if not isinstance(response_payload, dict):
                raise VertexAPIError(502, "LiteLLM returned a malformed Responses payload.", code="bad_gateway")
            response_payload = _wave3_canonical_responses_payload(
                response_payload,
                parallel_tool_calls=params.get("parallel_tool_calls") if params.get("parallel_tool_calls") is not None else True,
                tool_choice=params.get("responses_tool_choice", "auto"),
                tools=params.get("responses_tools") or [],
            )
            response_payload["model"] = params["model"]
            response_id = new_response_id()
            response_payload["id"] = response_id
            _save_wave3_responses_conversation_state(
                state_cache=state_cache,
                response_id=response_id,
                params=params,
                response_payload=response_payload,
                conversation_state=tool_parity_conversation_state(response_obj),
            )
            if observe_commit is not None:
                observe_commit()
            return response_payload
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
        )
    finally:
        if transport is not None:
            await close_wave3_transport(transport)


def _responses_generate_kwargs(
    *,
    params: dict[str, Any],
    provider_model: str,
    resolved_config: dict[str, Any] | None,
    provider: str,
) -> dict[str, Any]:
    generate_kwargs: dict[str, Any] = {
        "model": provider_model,
        "messages": params["messages"],
        "max_tokens": params["max_tokens"],
        "temperature": params["temperature"],
        "top_p": params["top_p"],
        "stop": params["stop"],
    }
    if params.get("response_format") is not None:
        generate_kwargs["response_format"] = params["response_format"]
    if params.get("tools") is not None:
        generate_kwargs["tools"] = params["tools"]
    if params.get("tool_choice") is not None:
        generate_kwargs["tool_choice"] = params["tool_choice"]
    if params.get("parallel_tool_calls") is not None:
        generate_kwargs["parallel_tool_calls"] = params["parallel_tool_calls"]
    if provider in {"openai_compat", "openai_compatible", "jetbrains", "foundry"} and params.get("reasoning_effort") is not None:
        generate_kwargs["reasoning_effort"] = params["reasoning_effort"]
    if provider in {"vertex", "foundry", "openai_compat", "openai_compatible", "jetbrains"}:
        generate_kwargs["resolved_config"] = resolved_config
    return generate_kwargs


async def _responses_stream(
    chat_client: Any,
    params: dict[str, Any],
    ctx: BudgetReservationContext,
    provider_model: str,
    resolved_config: dict[str, Any] | None,
    provider: str,
    state_cache: ConversationStateCache,
    observe_commit: Callable[[], None] | None = None,
) -> StreamingResponse | JSONResponse:
    """OpenAI Responses SSE로 변환하는 StreamingResponse를 만든다."""
    response_id = new_response_id()
    ctx.is_stream = True

    stream_kwargs = _responses_generate_kwargs(
        params=params,
        provider_model=provider_model,
        resolved_config=resolved_config,
        provider=provider,
    )
    if provider == "ollama":
        stream_kwargs.pop("tools", None)
        stream_kwargs.pop("tool_choice", None)
        stream_kwargs["reasoning_effort"] = params.get("reasoning_effort")
        stream_kwargs["reasoning"] = None

    await ctx.__aenter__()
    stream_iter = None
    has_first = False
    first_event: dict[str, Any] | None = None
    try:
        stream_iter = chat_client.stream_chat(**stream_kwargs).__aiter__()
        first_event = await stream_iter.__anext__()
        has_first = True
        if observe_commit is not None:
            observe_commit()
    except StopAsyncIteration:
        has_first = False
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        await ctx.__aexit__(type(exc), exc, exc.__traceback__)
        aclose = getattr(stream_iter, "aclose", None) if stream_iter is not None else None
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
        return _cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        await ctx.__aexit__(type(exc), exc, exc.__traceback__)
        aclose = getattr(stream_iter, "aclose", None) if stream_iter is not None else None
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
        )
    except BaseException as exc:
        await ctx.__aexit__(type(exc), exc, exc.__traceback__)
        aclose = getattr(stream_iter, "aclose", None) if stream_iter is not None else None
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
        raise

    async def event_generator():
        state = ResponsesStreamState(
            response_id=response_id,
            model=params["model"],
            custom_tool_names=params.get("custom_tool_names"),
            tool_bindings=params.get("_responses_tool_bindings"),
            parallel_tool_calls=params.get("parallel_tool_calls") if params.get("parallel_tool_calls") is not None else True,
            tool_choice=params.get("responses_tool_choice", "auto"),
            tools=params.get("responses_tools") or [],
        )
        accumulated_text_parts: list[str] = []

        def consume_event(event: dict[str, Any]) -> list[str]:
            ctx.stream_saw_event = True
            delta_text = event.get("delta_text", "") or ""
            if delta_text:
                accumulated_text_parts.append(delta_text)
            usage = event.get("usage")
            if isinstance(usage, dict):
                ctx.actual_usage = _chat_usage_from_mapping(usage)
            return state.on_event(event)

        try:
            if has_first and first_event is not None:
                for chunk in consume_event(first_event):
                    yield chunk
            async for event in stream_iter:
                for chunk in consume_event(event):
                    yield chunk
            await ctx.__aexit__(None, None, None)
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            await ctx.__aexit__(type(exc), exc, exc.__traceback__)
            error = _cost_tracking_error_response(exc)
            try:
                payload_err = json.loads(error.body.decode())
                err_obj = payload_err.get("error", {})
            except (ValueError, TypeError):
                err_obj = {"message": str(exc), "type": "api_error"}
            yield responses_sse_event(
                "error",
                {
                    "error": {
                        "type": "rate_limit_error" if isinstance(exc, CostBudgetExceeded) else "api_error",
                        "message": err_obj.get("message", str(exc)),
                        "code": err_obj.get("code"),
                    }
                },
                sequence_number=state.next_sequence_number(),
            )
            return
        except VertexAPIError as exc:
            await ctx.__aexit__(type(exc), exc, exc.__traceback__)
            yield responses_sse_event(
                "error",
                {
                    "error": {
                        "type": map_vertex_status_to_openai_type(exc.status_code),
                        "message": exc.message,
                        "code": exc.code,
                    }
                },
                sequence_number=state.next_sequence_number(),
            )
            return
        except Exception as exc:
            await ctx.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        finally:
            aclose = getattr(stream_iter, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass

        prompt_tokens = sum(_estimate_text_tokens(m.get("content")) for m in params["messages"])
        for chunk in state.finalize(
            prompt_tokens=prompt_tokens,
            completion_text="".join(accumulated_text_parts),
        ):
            yield chunk

        state_cache.save_response(
            response_id,
            messages=[*params["messages"], state.assistant_turn_message()],
            custom_tool_names=params.get("custom_tool_names") or set(),
        )

    return CostManagedStreamingResponse(
        event_generator(),
        cost_context=ctx,
        media_type="text/event-stream",
    )


async def _litellm_native_responses_response(
    request: Request,
    raw_payload: dict[str, Any],
    *,
    resolved_config: dict[str, Any] | None,
    provider_model: str,
    state_cache: ConversationStateCache,
    observe_commit: Callable[[], None] | None = None,
) -> JSONResponse | StreamingResponse | dict[str, Any]:
    """Responses ingress branch for LiteLLM native JetBrains OpenAI passthrough."""
    from openai_compatible_bridge.litellm_responses import (
        iter_native_responses_sse,
        native_forecast_usage,
        prepare_native_responses_request,
        run_native_responses,
    )

    try:
        prepared = prepare_native_responses_request(raw_payload, state_cache=state_cache)
    except ResponsesBadRequest as exc:
        return openai_error_response(
            message=exc.message,
            status_code=400,
            error_type="invalid_request_error",
            code=exc.code,
            param=exc.param,
        )
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
            param=exc.stage,
        )

    if prepared.response_format is not None:
        rf_type = prepared.response_format.get("type")
        if rf_type not in SUPPORTED_RESPONSE_FORMAT_TYPES:
            return openai_error_response(
                message=f"Unsupported response_format.type: {rf_type!r}. "
                        f"Allowed: {sorted(SUPPORTED_RESPONSE_FORMAT_TYPES)}",
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_request",
                param="text.format",
            )

    try:
        validate_jetbrains_parameters(
            JETBRAINS_OPENAI_PROTOCOL,
            reasoning_effort=prepared.reasoning_effort,
            parallel_tool_calls=raw_payload.get("parallel_tool_calls"),
            response_format=prepared.response_format,
        )
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
            param=exc.stage,
        )

    chat_client = _select_chat_client(request, "jetbrains")
    accounting = _cost_accounting(request) or DisabledCostAccounting()
    forecast_usage = native_forecast_usage(prepared)

    if prepared.stream:
        ctx = accounting.reservation(
            endpoint="chat",
            model=prepared.model,
            forecast_usage=forecast_usage,
            provider="jetbrains",
            consumer=_consumer_id(request),
        )
        iterator = iter_native_responses_sse(
            prepared=prepared,
            chat_client=chat_client,
            resolved_config=resolved_config,
            provider_model=provider_model,
            accounting=accounting,
            state_cache=state_cache,
        )
        try:
            async with ctx:
                first = await anext(iterator, None)
        except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
            return _cost_tracking_error_response(exc)
        except VertexAPIError as exc:
            return openai_error_response(
                message=exc.message,
                status_code=exc.status_code,
                error_type=map_vertex_status_to_openai_type(exc.status_code),
                code=exc.code,
            )
        except BaseException:
            with suppress(Exception):
                await iterator.aclose()
            raise
        if first is None:
            return openai_error_response(
                message="JetBrains returned an empty response stream.",
                status_code=502,
                error_type="api_error",
                code="bad_gateway",
            )
        observation_gate = _StreamObservationGate(observe_commit, "responses")

        async def event_generator():
            observation_gate.feed_chunk(first)
            yield first
            try:
                async for chunk in iterator:
                    observation_gate.feed_chunk(chunk)
                    yield chunk
            except VertexAPIError as exc:
                yield responses_sse_event("error", {"error": {
                    "type": map_vertex_status_to_openai_type(exc.status_code),
                    "message": exc.message,
                    "code": exc.code,
                }})

        return _NativeStreamingResponse(
            event_generator(),
            iterator=iterator,
            media_type="text/event-stream",
        )

    try:
        async with accounting.reservation(
            endpoint="chat",
            model=prepared.model,
            forecast_usage=forecast_usage,
            provider="jetbrains",
            consumer=_consumer_id(request),
        ):
            result = await run_native_responses(
                prepared=prepared,
                chat_client=chat_client,
                resolved_config=resolved_config,
                provider_model=provider_model,
                accounting=accounting,
                state_cache=state_cache,
            )
            if observe_commit is not None and _responses_payload_is_valid(result):
                observe_commit()
            return result
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
        )


@app.post("/v1/responses", response_model=None)
async def create_responses(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
) -> JSONResponse | StreamingResponse | dict[str, Any]:
    """OpenAI Responses API ingress (POST /v1/responses) for Codex CLI and Responses clients."""
    credential = None
    if authorization and authorization.startswith("Bearer "):
        credential = authorization[len("Bearer ") :]
    elif x_api_key:
        credential = x_api_key
    if not _wrapper_credential_valid(credential):
        return openai_error_response(
            message="Invalid wrapper API key.",
            status_code=401,
            error_type="authentication_error",
            code="invalid_api_key",
        )

    try:
        raw_payload = await request.json()
    except Exception:
        return openai_error_response(
            message="Request body must be valid JSON.",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_request",
        )

    state_cache = getattr(request.app.state, "conversation_state", None) or get_default_conversation_state_cache()

    if litellm_native_responses_enabled() and isinstance(raw_payload, dict):
        native_model = raw_payload.get("model")
        native_model_name = native_model.strip() if isinstance(native_model, str) else ""
        static_native_cfg = _main_model_config(native_model_name) if native_model_name else None
        if native_model_name and (
            native_model_name.startswith(JETBRAINS_DYNAMIC_MODEL_PREFIX)
            or (static_native_cfg or {}).get("provider") == "jetbrains"
        ):
            native_cfg, native_model_error = _resolve_chat_model(native_model_name)
            if native_model_error is not None:
                return native_model_error
            native_observe_commit = _deferred_jetbrains_model_observation(request.app.state, native_model_name)
            if (native_cfg or {}).get("provider") == "jetbrains":
                native_provider_model = (native_cfg or {}).get("provider_model", native_model.strip())
                native_protocol = (native_cfg or {}).get("protocol") or infer_jetbrains_protocol(native_provider_model)
                if native_protocol == JETBRAINS_OPENAI_PROTOCOL:
                    return await _litellm_native_responses_response(
                        request,
                        raw_payload,
                        resolved_config=native_cfg,
                        provider_model=native_provider_model,
                        state_cache=state_cache,
                        observe_commit=native_observe_commit,
                    )

    try:
        params = parse_responses_chat_params(raw_payload, state_cache=state_cache)
    except ResponsesBadRequest as exc:
        return openai_error_response(
            message=exc.message,
            status_code=400,
            error_type="invalid_request_error",
            code=exc.code,
            param=exc.param,
        )

    blocked_response = _vertex_blocked_openai_response(params["model"], "chat")
    if blocked_response is not None:
        return blocked_response

    _chat_cfg, model_error = _resolve_chat_model(params["model"])
    if model_error is not None:
        return model_error
    observe_commit = _deferred_jetbrains_model_observation(request.app.state, params["model"])

    if params["response_format"] is not None:
        rf_type = params["response_format"].get("type")
        if rf_type not in SUPPORTED_RESPONSE_FORMAT_TYPES:
            return openai_error_response(
                message=f"Unsupported response_format.type: {rf_type!r}. "
                        f"Allowed: {sorted(SUPPORTED_RESPONSE_FORMAT_TYPES)}",
                status_code=400,
                error_type="invalid_request_error",
                code="invalid_request",
                param="text.format",
            )

    provider = (_chat_cfg or {}).get("provider", "vertex")
    blocked_response = _vertex_blocked_openai_response(params["model"], "chat", provider=provider)
    if blocked_response is not None:
        return blocked_response

    provider_model = (_chat_cfg or {}).get("provider_model", params["model"])
    protocol: str | None = None
    try:
        _validate_outgoing_messages(params["messages"], provider, _chat_cfg, provider_model)
    except VertexAPIError as exc:
        return openai_error_response(message=exc.message, status_code=400, error_type="invalid_request_error", code=exc.code, param=exc.stage)

    if provider == "jetbrains":
        protocol = (_chat_cfg or {}).get("protocol") or infer_jetbrains_protocol(provider_model)
        try:
            validate_jetbrains_messages(protocol, params["messages"])
            validate_jetbrains_parameters(
                protocol,
                reasoning_effort=params["reasoning_effort"],
                parallel_tool_calls=params["parallel_tool_calls"],
                response_format=params["response_format"],
            )
        except VertexAPIError as exc:
            return openai_error_response(
                message=exc.message,
                status_code=exc.status_code,
                error_type=map_vertex_status_to_openai_type(exc.status_code),
                code=exc.code,
                param=exc.stage,
            )

    if params["tools"] is not None and not PROVIDER_TOOL_SUPPORT.get(provider, False):
        return openai_error_response(
            message=f"Tools are not supported for provider '{provider}'.",
            status_code=400,
            error_type="invalid_request_error",
            code="unsupported_parameter",
            param="tools",
        )

    if (
        provider == "vertex"
        and params["parallel_tool_calls"] is False
        and params["tools"]
        and params["tool_choice"] != "none"
    ):
        return openai_error_response(
            message="parallel_tool_calls=false is not supported for Vertex tools.",
            status_code=400,
            error_type="invalid_request_error",
            code="unsupported_parameter",
            param="parallel_tool_calls",
        )

    if provider == "openai_compatible":
        provider = "openai_compat"

    if litellm_bridge_responses_enabled():
        bridged = await _litellm_bridge_responses_response(
            request,
            raw_payload,
            params=params,
            resolved_config=_chat_cfg,
            provider=provider,
            provider_model=provider_model,
            protocol=protocol,
            state_cache=state_cache,
            observe_commit=observe_commit,
        )
        if bridged is not None:
            return bridged

    chat_client = _select_chat_client(request, provider)
    accounting = _cost_accounting(request) or DisabledCostAccounting()
    forecast_usage = _anthropic_forecast_usage(params["messages"], params["max_tokens"] or 4096)

    if params["stream"]:
        ctx = accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider=provider,
            consumer=_consumer_id(request),
        )
        preflight_error = _preflight_reservation_now(ctx)
        if preflight_error is not None:
            return preflight_error
        return await _responses_stream(
            chat_client,
            params,
            ctx,
            provider_model,
            _chat_cfg if provider in {"vertex", "foundry", "openai_compat", "openai_compatible", "jetbrains"} else None,
            provider,
            state_cache,
            observe_commit=observe_commit,
        )

    try:
        async with accounting.reservation(
            endpoint="chat",
            model=params["model"],
            forecast_usage=forecast_usage,
            provider=provider,
            consumer=_consumer_id(request),
        ) as ctx:
            if provider == "ollama":
                result = await chat_client.generate(
                    model=provider_model,
                    messages=params["messages"],
                    max_tokens=params["max_tokens"],
                    temperature=params["temperature"],
                    top_p=params["top_p"],
                    stop=params["stop"],
                    response_format=params["response_format"],
                    reasoning_effort=params["reasoning_effort"],
                )
            else:
                generate_kwargs = _responses_generate_kwargs(
                    params=params,
                    provider_model=provider_model,
                    resolved_config=_chat_cfg,
                    provider=provider,
                )
                result = await chat_client.generate(**generate_kwargs)
            ctx.complete(_chat_usage_from_mapping(result.get("usage", {})))

            observe_commit()
            response_id = new_response_id()
            state_cache.save_response(
                response_id,
                messages=[*params["messages"], build_assistant_history_message(result)],
                custom_tool_names=params.get("custom_tool_names") or set(),
            )
            return openai_result_to_responses(
                result,
                model=params["model"],
                response_id=response_id,
                custom_tool_names=params.get("custom_tool_names"),
                tool_bindings=params.get("_responses_tool_bindings"),
                parallel_tool_calls=params.get("parallel_tool_calls") if params.get("parallel_tool_calls") is not None else True,
                tool_choice=params.get("responses_tool_choice", "auto"),
                tools=params.get("responses_tools") or [],
            )
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
        )


@app.post("/v1/rerank", response_model=None)
async def rerank(
    payload: CohereRerankRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> JSONResponse | dict[str, Any]:
    if not _wrapper_credential_valid(_bearer_credential(authorization)):
        return openai_error_response(
            message="Invalid wrapper API key.",
            status_code=401,
            error_type="authentication_error",
            code="invalid_api_key",
        )

    blocked_response = _vertex_blocked_openai_response(payload.model, "rerank")
    if blocked_response is not None:
        return blocked_response

    if payload.model not in current_allowed_models():
        return openai_error_response(
            message=f"The model '{payload.model}' does not exist.",
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
            param="model",
        )

    _rank_cfg = _main_model_config(payload.model)
    if _rank_cfg and _rank_cfg.get("kind") != "rerank":
        return openai_error_response(
            message=f"The model '{payload.model}' is not a rerank model.",
            status_code=400,
            error_type="invalid_request_error",
            code="invalid_model",
            param="model",
        )
    if _rank_cfg is not None:
        blocked_response = _vertex_blocked_openai_response(payload.model, "rerank", provider=_rank_cfg.get("provider", "vertex"))
        if blocked_response is not None:
            return blocked_response


    if not payload.documents:
        return openai_error_response(
            message="documents must not be empty.",
            status_code=400,
            error_type="invalid_request_error",
            code="empty_documents",
            param="documents",
        )

    rerank_client: VertexRerankClient = request.app.state.vertex_rerank_client

    records: list[dict[str, Any]] = []
    for i, doc in enumerate(payload.documents):
        content = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        records.append({"id": str(i), "content": content})

    accounting = _cost_accounting(request) or DisabledCostAccounting()
    try:
        async with accounting.reservation(
            endpoint="rerank",
            model=payload.model,
            forecast_usage=NormalizedUsage(rerank_units=1),
            provider=(_rank_cfg or {}).get("provider", "vertex"),
            consumer=_consumer_id(request),
        ) as ctx:
            try:
                records_out = await rerank_client.rank(
                    model=(_rank_cfg or {}).get("provider_model", payload.model),
                    query=payload.query,
                    records=records,
                    top_n=payload.top_n,
                    ignore_record_details_in_response=True,
                    location=_rank_cfg.get("location", "global") if _rank_cfg else "global",
                )
            except VertexAPIError as exc:
                raise exc

            results = []
            for r in records_out:
                try:
                    idx = int(r.get("id", "0"))
                except ValueError:
                    idx = 0
                results.append({
                    "index": idx,
                    "relevance_score": float(r.get("score", 0.0))
                })

            ctx.complete(NormalizedUsage(rerank_units=1))
            return {"results": results}
    except (CostBudgetExceeded, CostConfigError, CostSubsystemUnhealthy) as exc:
        return _cost_tracking_error_response(exc)
    except VertexAPIError as exc:
        return openai_error_response(
            message=exc.message,
            status_code=exc.status_code,
            error_type=map_vertex_status_to_openai_type(exc.status_code),
            code=exc.code,
        )


def _lifespan_with_factories(
    *,
    embedding_client_factory: Any,
    chat_client_factory: Any,
    rerank_client_factory: Any,
    ollama_chat_client_factory: Any,
    foundry_chat_client_factory: Any,
    openai_compatible_chat_client_factory: Any | None = None,
    jetbrains_chat_client_factory: Any | None = None,
    cost_accounting_factory: Any,
) -> Any:
    @asynccontextmanager
    async def managed_lifespan(app: FastAPI):
        app.state.junie_discovery = discovery_from_env()
        app.state.vertex_client = embedding_client_factory()
        app.state.vertex_chat_client = chat_client_factory()
        app.state.vertex_rerank_client = rerank_client_factory()
        app.state.ollama_chat_client = ollama_chat_client_factory()
        app.state.foundry_chat_client = foundry_chat_client_factory()
        app.state.openai_compatible_chat_client = (
            openai_compatible_chat_client_factory()
            if openai_compatible_chat_client_factory is not None
            else OpenAICompatibleChatClient()
        )
        app.state.jetbrains_chat_client = (
            jetbrains_chat_client_factory()
            if jetbrains_chat_client_factory is not None
            else JetBrainsChatClient()
        )
        app.state.conversation_state = get_default_conversation_state_cache()
        _initialize_observed_jetbrains_models(app.state)
        app.state.cost_accounting = cost_accounting_factory()
        _install_cost_clients(app)
        try:
            await asyncio.to_thread(_discover_compat_models)
        except Exception as exc:  # pragma: no cover - best effort
            logging.getLogger("openai_compatible_bridge").warning("compat model discovery failed: %s", exc)
        try:
            yield
        finally:
            cost_accounting = getattr(app.state, "cost_accounting", None)
            await _close_cost_accounting(cost_accounting)
            await app.state.vertex_client.close()
            await app.state.vertex_chat_client.close()
            await app.state.vertex_rerank_client.close()
            await app.state.ollama_chat_client.close()
            await app.state.foundry_chat_client.close()
            await app.state.openai_compatible_chat_client.close()
            await app.state.jetbrains_chat_client.close()

    return managed_lifespan


_ROUTE_SOURCE_APP = app


def create_app(
    *,
    embedding_client_factory: Any | None = None,
    chat_client_factory: Any | None = None,
    rerank_client_factory: Any | None = None,
    ollama_chat_client_factory: Any | None = None,
    foundry_chat_client_factory: Any | None = None,
    openai_compatible_chat_client_factory: Any | None = None,
    jetbrains_chat_client_factory: Any | None = None,
    cost_accounting_factory: Any | None = None,
) -> FastAPI:
    embedding_factory = embedding_client_factory or (lambda: VertexEmbeddingClient())
    chat_factory = chat_client_factory or (lambda: VertexChatClient())
    rerank_factory = rerank_client_factory or (lambda: VertexRerankClient())
    ollama_factory = ollama_chat_client_factory or (lambda: OllamaChatClient())
    foundry_factory = foundry_chat_client_factory or (lambda: FoundryChatClient())
    openai_compatible_factory = openai_compatible_chat_client_factory
    jetbrains_factory = jetbrains_chat_client_factory
    cost_factory = cost_accounting_factory or (lambda: build_async_cost_accounting(os.environ))
    bridge_app = FastAPI(
        title="AI Model Interop",
        version="0.1.0",
        lifespan=_lifespan_with_factories(
            embedding_client_factory=embedding_factory,
            chat_client_factory=chat_factory,
            rerank_client_factory=rerank_factory,
            ollama_chat_client_factory=ollama_factory,
            foundry_chat_client_factory=foundry_factory,
            openai_compatible_chat_client_factory=openai_compatible_factory,
            jetbrains_chat_client_factory=jetbrains_factory,
            cost_accounting_factory=cost_factory,
        ),
    )
    bridge_app.router.redirect_slashes = False
    from .embedding_limits import EmbeddingRequestLimits
    bridge_app.add_middleware(EmbeddingRequestLimits, state=bridge_app.state)
    cors_allow_origins = _cors_allow_origins()
    if cors_allow_origins:
        bridge_app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_allow_origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=_CORS_ALLOW_HEADERS,
            allow_credentials=False,
        )
    bridge_app.add_middleware(BaseHTTPMiddleware, dispatch=_registry_hot_reload_dispatch)
    bridge_app.add_middleware(BaseHTTPMiddleware, dispatch=_consumer_id_dispatch)
    bridge_app.add_middleware(BaseHTTPMiddleware, dispatch=_browser_origin_dispatch)
    bridge_app.add_exception_handler(RequestValidationError, validation_exception_handler)
    for route in _ROUTE_SOURCE_APP.router.routes:
        if isinstance(route, APIRoute):
            bridge_app.router.routes.append(route)
    return bridge_app


app = create_app()
