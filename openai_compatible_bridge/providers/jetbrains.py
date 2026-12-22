"""JetBrains AI (Grazie Gateway) OpenAI-compatible chat provider.

JetBrains AI API는 Grazie Gateway를 통해 접근한다.
각 프로바이더(OpenAI, Anthropic, Grok, Google)별로 다른 endpoint를 사용하며,
X-LLM-Model 헤더로 라우팅된다.

transform 로직은 core/transforms.py에서 import하여 재사용한다.
"""

from __future__ import annotations

import json
import logging
import os
import copy
import re
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from openai_compatible_bridge.core.conversation_state import (
    ConversationStateCache,
    get_default_conversation_state_cache,
)
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError, JetBrainsOAuthStore
from openai_compatible_bridge.core.cost_tracking import NormalizedUsage
from openai_compatible_bridge.core.http_timeout import http_timeout_seconds
from openai_compatible_bridge.core.protocol_stream import ProtocolStream
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.core.images import normalize_content
from openai_compatible_bridge.core.provider_adapter import (
    map_http_error_for_provider,
    parse_protocol_usage,
)
from openai_compatible_bridge.core.transforms import (
    _anthropic_usage,
    _append_anthropic_turn,
    input_transformations_summary,
    _google_contents_and_system,
    _google_json_object,
    _google_response_result,
    _google_tool_config,
    _google_tools,
    _google_usage,
    _map_finish_reason,
    _openai_input_messages,
    _unwrap_optional,
    _usage,
    _xai_input_messages,
    _xai_text,
    _xai_usage,
)
from openai_compatible_bridge.providers.vertex import (
    VertexAPIError,
    _coerce_openai_usage,
    _extract_message_text,
    _apply_response_format,
)

JETBRAINS_AI_BASE_URL = os.getenv("JETBRAINS_AI_BASE_URL", "https://ingrazzio-cloud-prod.labs.jb.gg").strip().rstrip("/")
JETBRAINS_AI_TOKEN = os.getenv("JETBRAINS_AI_TOKEN", "").strip()
HTTP_TIMEOUT_SECONDS = http_timeout_seconds("JETBRAINS_AI_HTTP_TIMEOUT_SECONDS")

# 프로토콜 상수
JETBRAINS_OPENAI_PROTOCOL = "openai_responses"
JETBRAINS_ANTHROPIC_PROTOCOL = "anthropic_messages"
JETBRAINS_XAI_PROTOCOL = "xai_responses"
JETBRAINS_GOOGLE_PROTOCOL = "google_generate_content"

# endpoint 경로
JETBRAINS_OPENAI_PATH = "/v1/responses"
JETBRAINS_ANTHROPIC_PATH = "/v1/messages"
JETBRAINS_GOOGLE_PATH_PREFIX = "/v1beta1/projects/jetbrains-grazie/locations/global/publishers/google/models/"

GRAZIE_AGENT_HEADER = '{"name":"junie:cli","version":" "}'
_logger = logging.getLogger(__name__)

ANTHROPIC_THINKING_BINDING_CONTROLS_BETA = "thinking-binding-controls-2026-08-01"
ANTHROPIC_PREFIX_MISMATCH_DROP_BLOCK = "drop_block"


def _merge_anthropic_beta_values(*values: str | None) -> str:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        for beta in value.split(","):
            beta = beta.strip()
            key = beta.lower()
            if beta and key not in seen:
                seen.add(key)
                merged.append(beta)
    return ",".join(merged)


# `disabled` turns thinking off (no signed blocks exist to rebind) and `between_tools`
# does not take a binding policy; attaching `block_binding` to either is a 400 on
# every host. Caller-supplied `block_binding` values always pass through untouched —
# only the bridge's own injection is gated here.
_ANTHROPIC_THINKING_NO_BINDING_TYPES = frozenset({"disabled", "between_tools"})


def anthropic_thinking_with_prefix_drop(thinking: dict[str, Any]) -> dict[str, Any]:
    """Return a thinking config that drops signed blocks after prefix rewrites.

    The rewrite source is not specific to any client: context-management extensions
    patch or hide earlier tool results as a matter of normal operation, and this
    bridge's own legacy conversions also reorder or merge content, so preserved
    thinking blocks can mismatch even without any client-side editing.
    """
    merged = copy.deepcopy(thinking)
    if str(merged.get("type") or "").strip().lower() in _ANTHROPIC_THINKING_NO_BINDING_TYPES:
        return merged
    binding = merged.get("block_binding")
    binding = copy.deepcopy(binding) if isinstance(binding, dict) else {}
    binding.setdefault("prefix_mismatch_behavior", ANTHROPIC_PREFIX_MISMATCH_DROP_BLOCK)
    merged["block_binding"] = binding
    return merged


def supports_anthropic_thinking_binding_controls(model_name: str | None) -> bool:
    """Whether a Claude 5 preserved-thinking model is known to accept block_binding.

    Mirrors the model-lineage census: strict prefix binding starts at Sonnet/Opus/Haiku
    5.5 and Fable/Mythos 5.1, all upper-bounded below a future 6.x generation that has
    to be re-verified. Bare major revisions (`claude-sonnet-5`) and date-stamped
    snapshots (`claude-sonnet-5-20251001`) predate binding and are excluded.
    """
    raw = str(model_name or "").strip().lower()
    if raw.startswith("jetbrains:"):
        raw = raw[len("jetbrains:") :].strip()
    base = raw.split("/")[-1].split(":")[-1].strip()
    match = re.match(r"^claude-(sonnet|opus|haiku|fable|mythos)-(\d+)(?:-(\d+))?(?:-|$)", base)
    if not match:
        return False
    family, major_text, minor_text = match.groups()
    if int(major_text) != 5 or minor_text is None or len(minor_text) > 2:
        return False
    minor = int(minor_text)
    if family in {"fable", "mythos"}:
        return minor >= 1
    return minor >= 5


def anthropic_thinking_for_model(model_name: str | None, thinking: dict[str, Any]) -> dict[str, Any]:
    if supports_anthropic_thinking_binding_controls(model_name):
        return anthropic_thinking_with_prefix_drop(thinking)
    return copy.deepcopy(thinking)


def infer_jetbrains_protocol(model_name: str | None) -> str:
    """Infer JetBrains Grazie protocol from a model identifier when protocol is omitted."""
    raw = str(model_name or "").strip().lower()
    if raw.startswith("jetbrains:"):
        raw = raw[len("jetbrains:") :].strip()
    base = raw.split("/")[-1].split(":")[-1].strip()
    if base.startswith("claude"):
        return JETBRAINS_ANTHROPIC_PROTOCOL
    if base.startswith("gemini"):
        return JETBRAINS_GOOGLE_PROTOCOL
    if base.startswith("grok"):
        return JETBRAINS_XAI_PROTOCOL
    return JETBRAINS_OPENAI_PROTOCOL


def _grazie_headers(
    llm_model: str,
    token: str,
    *,
    auth_mode: str | None = None,
    grazie_agent: str | None = None,
    anthropic_beta: str | None = None,
    model_name: str | None = None,
) -> dict[str, str]:
    """Grazie Gateway 라우팅 헤더를 생성한다."""
    effective_auth_mode = (auth_mode or os.getenv("JETBRAINS_AI_AUTH_MODE") or "bearer").strip().lower()
    effective_agent = (
        (grazie_agent if grazie_agent is not None else os.getenv("JETBRAINS_GRAZIE_AGENT")) or GRAZIE_AGENT_HEADER
    ).strip() or GRAZIE_AGENT_HEADER
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Grazie-Agent": effective_agent,
        "X-LLM-Model": llm_model,
        "X-Keep-Path": "true",
        "X-Accept-EAP-License": "false",
    }
    if effective_auth_mode in {"bearer", "authorization", ""}:
        headers["Authorization"] = f"Bearer {token}"
    elif effective_auth_mode in {"jwt", "grazie-jwt", "grazie_authenticate_jwt", "personal"}:
        headers["Grazie-Authenticate-JWT"] = token
    else:
        raise VertexAPIError(
            503,
            f"Unsupported JETBRAINS_AI_AUTH_MODE: {effective_auth_mode!r}.",
            code="provider_config_error",
        )
    if llm_model == "google":
        headers["X-Free-Google-Api"] = "true"
    if llm_model == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        # The binding-controls beta is attached only for models known to accept it;
        # other Anthropic rows get just the caller's own beta values, if any.
        beta = _merge_anthropic_beta_values(
            ANTHROPIC_THINKING_BINDING_CONTROLS_BETA if supports_anthropic_thinking_binding_controls(model_name) else None,
            anthropic_beta,
        )
        if beta:
            headers["anthropic-beta"] = beta
    return headers


async def effective_jetbrains_token(chat_client: Any, resolved_config: Mapping[str, Any] | None) -> str:
    cfg = resolved_config or {}
    token = str(cfg.get("api_key") or getattr(chat_client, "token", "") or "").strip()
    if token:
        return token
    request_token = getattr(chat_client, "_request_token", None)
    if request_token is None:
        raise VertexAPIError(503, "JETBRAINS_AI_TOKEN is not configured.", code="provider_config_error")
    return await request_token()


def _anthropic_thinking_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert replayed OpenAI-compatible thinking_blocks to Anthropic blocks."""
    blocks: list[dict[str, Any]] = []
    for block in message.get("thinking_blocks") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "thinking":
            thinking = block.get("thinking", "")
            signature = block.get("signature", "")
            if isinstance(thinking, str) and isinstance(signature, str) and (thinking or signature):
                blocks.append({"type": "thinking", "thinking": thinking, "signature": signature})
        elif block.get("type") == "redacted_thinking":
            data = block.get("data", "")
            if isinstance(data, str) and data:
                blocks.append({"type": "redacted_thinking", "data": data})
    return blocks


def validate_jetbrains_parameters(
    protocol: str,
    *,
    reasoning_effort: str | None = None,
    parallel_tool_calls: bool | None = None,
    response_format: dict[str, Any] | None = None,
) -> None:
    if reasoning_effort is not None:
        known = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
        supported = {
            JETBRAINS_OPENAI_PROTOCOL: known,
            JETBRAINS_XAI_PROTOCOL: {"low", "medium", "high", "xhigh"},
            JETBRAINS_ANTHROPIC_PROTOCOL: {"low", "medium", "high", "xhigh", "max"},
            JETBRAINS_GOOGLE_PROTOCOL: {"low", "medium", "high"},
        }.get(protocol)
        if supported is None:
            raise VertexAPIError(400, "reasoning_effort is not supported for this JetBrains protocol.", code="unsupported_parameter")
        if reasoning_effort not in supported:
            if reasoning_effort not in known:
                raise VertexAPIError(400, "Invalid reasoning_effort for JetBrains.", code="invalid_request_error")
            raise VertexAPIError(400, "reasoning_effort is not supported for this JetBrains protocol.", code="unsupported_parameter")
    if protocol in {JETBRAINS_ANTHROPIC_PROTOCOL, JETBRAINS_GOOGLE_PROTOCOL} and parallel_tool_calls is not None:
        raise VertexAPIError(400, "parallel_tool_calls is not supported for this JetBrains protocol.", code="unsupported_parameter")
    if protocol == JETBRAINS_ANTHROPIC_PROTOCOL and response_format is not None:
        raise VertexAPIError(400, "response_format is not supported for this JetBrains protocol.", code="unsupported_parameter")
    if (
        protocol in {JETBRAINS_OPENAI_PROTOCOL, JETBRAINS_XAI_PROTOCOL}
        and response_format is not None
        and response_format.get("type") == "json_schema"
        and not isinstance(response_format.get("json_schema"), dict)
    ):
        raise VertexAPIError(400, "Invalid json_schema response format.", code="invalid_request_error")


# Allowed message roles by target protocol. Tool results require a linkage ID;
# message metadata is rejected unless the target conversion preserves it.
JETBRAINS_MESSAGE_ROLES = {
    JETBRAINS_OPENAI_PROTOCOL: {"system", "developer", "user", "assistant", "tool"},
    JETBRAINS_XAI_PROTOCOL: {"system", "user", "assistant", "tool"},
    JETBRAINS_ANTHROPIC_PROTOCOL: {"system", "user", "assistant", "tool"},
    JETBRAINS_GOOGLE_PROTOCOL: {"system", "user", "assistant", "tool"},
}


def validate_jetbrains_messages(protocol: str, messages: list[dict[str, Any]]) -> None:
    from openai_compatible_bridge.core.images import validate_messages

    validate_messages(messages, "jetbrains", protocol)


class JetBrainsChatClient:
    """OpenAI Chat Completions client for JetBrains Grazie Gateway.

    Each provider (OpenAI, Anthropic, Grok, Google) uses a different endpoint.
    Routing is done via X-LLM-Model header.
    """

    provider_name = "jetbrains"
    provider_label = "JetBrains"

    def parse_usage(self, payload: Any, endpoint: str) -> NormalizedUsage | None:
        return parse_protocol_usage(payload, endpoint)

    def map_http_error(self, response: httpx.Response) -> VertexAPIError:
        return map_http_error_for_provider(self.provider_name, response)

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        auth_mode: str | None = None,
        grazie_agent: str | None = None,
        state_cache: ConversationStateCache | None = None,
    ) -> None:
        self.base_url = (base_url if base_url is not None else JETBRAINS_AI_BASE_URL).strip().rstrip("/")
        self.token = token if token is not None else JETBRAINS_AI_TOKEN
        self.auth_mode = auth_mode
        self.grazie_agent = grazie_agent
        self.state_cache = state_cache if state_cache is not None else get_default_conversation_state_cache()
        self._active_resolved_config: dict[str, Any] | None = None
        oauth_path = os.getenv("JETBRAINS_AI_OAUTH_FILE", "").strip()
        self.oauth_store = JetBrainsOAuthStore(oauth_path) if oauth_path and token is None and not self.token else None
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS), verify=build_tls_verify())

    async def close(self) -> None:
        await self.http.aclose()

    async def ping(self, *, timeout: float = 5.0) -> dict[str, Any]:
        """Check configured authentication and upstream reachability without exposing secrets."""
        unreachable = {
            "healthy": False,
            "reachable": False,
            "status_code": None,
            "latency_ms": 0.0,
        }
        if not self.base_url:
            return {
                **unreachable,
                "configured": False,
                "auth_ready": False,
                "error": "JETBRAINS_AI_BASE_URL is not configured.",
            }
        try:
            token = await self._request_token()
        except VertexAPIError as exc:
            return {
                **unreachable,
                "configured": exc.code != "provider_config_error",
                "auth_ready": False,
                "error": exc.message,
            }

        headers = _grazie_headers(
            "openai",
            token,
            auth_mode=self.auth_mode,
            grazie_agent=self.grazie_agent,
        )
        started = time.monotonic()
        try:
            resp = await self.http.head(f"{self.base_url}/", headers=headers, timeout=timeout)
        except httpx.TimeoutException:
            return {
                **unreachable,
                "configured": True,
                "auth_ready": True,
                "error": "JetBrains upstream ping timed out.",
            }
        except httpx.RequestError as exc:
            return {
                **unreachable,
                "configured": True,
                "auth_ready": True,
                "error": f"JetBrains upstream connection error ({type(exc).__name__}).",
            }
        latency_ms = round((time.monotonic() - started) * 1000.0, 1)
        base = {
            "configured": True,
            "reachable": True,
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
        }
        if resp.status_code in (401, 403):
            return {
                **base,
                "healthy": False,
                "auth_ready": False,
                "error": "JetBrains upstream rejected authentication.",
            }
        if resp.status_code >= 500:
            return {
                **base,
                "healthy": False,
                "auth_ready": True,
                "error": f"JetBrains upstream returned HTTP {resp.status_code}.",
            }
        return {
            **base,
            "healthy": True,
            "auth_ready": True,
            "error": None,
        }

    def _protocol(self, resolved_config: dict[str, Any] | None, *, model: str | None = None) -> str:
        cfg = resolved_config or {}
        protocol = cfg.get("protocol")
        if not protocol:
            protocol = infer_jetbrains_protocol(cfg.get("provider_model") or model)
        if protocol not in {
            JETBRAINS_OPENAI_PROTOCOL,
            JETBRAINS_ANTHROPIC_PROTOCOL,
            JETBRAINS_XAI_PROTOCOL,
            JETBRAINS_GOOGLE_PROTOCOL,
        }:
            raise VertexAPIError(
                503,
                f"Unsupported JetBrains protocol: {protocol}.",
                code="provider_config_error",
            )
        return protocol

    def _url_for_protocol(
        self,
        protocol: str,
        *,
        model: str | None = None,
        stream: bool = False,
    ) -> str:
        if not self.base_url:
            raise VertexAPIError(
                503,
                "JETBRAINS_AI_BASE_URL is not configured.",
                code="provider_config_error",
            )
        if protocol == JETBRAINS_OPENAI_PROTOCOL:
            return f"{self.base_url}{JETBRAINS_OPENAI_PATH}"
        if protocol == JETBRAINS_ANTHROPIC_PROTOCOL:
            return f"{self.base_url}{JETBRAINS_ANTHROPIC_PATH}"
        if protocol == JETBRAINS_XAI_PROTOCOL:
            return f"{self.base_url}{JETBRAINS_OPENAI_PATH}"
        if protocol == JETBRAINS_GOOGLE_PROTOCOL:
            if not model:
                raise VertexAPIError(
                    503,
                    "JetBrains Google protocol requires a provider model.",
                    code="provider_config_error",
                )
            encoded_model = quote(str(model), safe="")
            action = "streamGenerateContent?alt=sse" if stream else "generateContent"
            return f"{self.base_url}{JETBRAINS_GOOGLE_PATH_PREFIX}{encoded_model}:{action}"
        raise VertexAPIError(
            503,
            f"Unsupported JetBrains protocol: {protocol}.",
            code="provider_config_error",
        )

    def _llm_model_header(self, protocol: str) -> str:
        return {
            JETBRAINS_OPENAI_PROTOCOL: "openai",
            JETBRAINS_ANTHROPIC_PROTOCOL: "anthropic",
            JETBRAINS_XAI_PROTOCOL: "grok",
            JETBRAINS_GOOGLE_PROTOCOL: "google",
        }.get(protocol, "openai")

    def _headers(
        self,
        protocol: str,
        *,
        resolved_config: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> dict[str, str]:
        cfg = resolved_config if resolved_config is not None else (self._active_resolved_config or {})
        effective_token = (cfg.get("api_key") or self.token or "").strip()
        if not effective_token:
            raise VertexAPIError(
                503,
                "JETBRAINS_AI_TOKEN is not configured.",
                code="provider_config_error",
            )
        return _grazie_headers(
            self._llm_model_header(protocol),
            effective_token,
            auth_mode=cfg.get("auth_mode") or self.auth_mode,
            grazie_agent=cfg.get("grazie_agent") or self.grazie_agent,
            model_name=model or cfg.get("provider_model"),
        )

    async def _request_token(self) -> str:
        if self.token:
            return self.token
        if self.oauth_store is None:
            raise VertexAPIError(503, "JETBRAINS_AI_TOKEN is not configured.", code="provider_config_error")
        try:
            return await self.oauth_store.access_token()
        except JetBrainsOAuthError as exc:
            raise VertexAPIError(
                401,
                f"{exc} Re-authenticate with: interop auth login --output <oauth-file> --replace",
                code="provider_auth_error",
            ) from None

    @staticmethod
    def _build_openai_request_body(
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        stop: str | list[str] | None,
        response_format: dict[str, Any] | None,
        reasoning_effort: str | None = None,
        protocol: str = JETBRAINS_OPENAI_PROTOCOL,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        stream: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "input": _xai_input_messages(messages),
            "stream": stream,
        }
        if max_tokens is not None:
            body["max_output_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if stop is not None:
            body["stop"] = stop
        if reasoning_effort is not None:
            body["reasoning"] = {"effort": reasoning_effort}
        if protocol == JETBRAINS_OPENAI_PROTOCOL:
            # Stateless replay needs the encrypted reasoning payload the gateway omits by default.
            body["include"] = ["reasoning.encrypted_content"]
        if response_format is not None:
            format_type = response_format.get("type")
            if format_type == "json_object":
                body["text"] = {"format": {"type": "json_object"}}
            elif format_type == "json_schema":
                schema = response_format.get("json_schema")
                if not isinstance(schema, dict):
                    raise VertexAPIError(400, "Invalid json_schema response format.", code="invalid_request_error")
                body["text"] = {"format": {**schema, "type": "json_schema"}}
        if tools is not None:
            grazie_tools: list[dict[str, Any]] = []
            for t in tools:
                fn = t.get("function") if t.get("type") == "function" and isinstance(t.get("function"), dict) else t
                grazie_tools.append(
                    {
                        "type": "function",
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                    }
                )
            body["tools"] = grazie_tools
        if parallel_tool_calls is not None:
            body["parallel_tool_calls"] = parallel_tool_calls
        if tool_choice is not None:
            if isinstance(tool_choice, dict):
                fn_dict = tool_choice.get("function")
                name = fn_dict.get("name") if isinstance(fn_dict, dict) else tool_choice.get("name")
                if name:
                    body["tool_choice"] = {"type": "function", "name": name}
                else:
                    body["tool_choice"] = tool_choice
            elif isinstance(tool_choice, str):
                body["tool_choice"] = tool_choice
        return body

    @staticmethod
    def _build_anthropic_request_body(
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        stop: str | list[str] | None,
        stream: bool,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        chat_messages: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content")
            if role == "system":
                blocks = normalize_content(content)
                if any(block["type"] == "image" for block in blocks):
                    raise VertexAPIError(
                        400, "Images are supported only in user messages.",
                        code="invalid_request_error", stage="messages",
                    )
                text = "".join(block["text"] for block in blocks if block["type"] == "text")
                if text:
                    system_parts.append(text)
            elif role == "assistant":
                if isinstance(content, list) and any(
                    isinstance(block, dict) and block.get("type") in {"image_url", "input_image"}
                    for block in content
                ):
                    raise VertexAPIError(
                        400, "Images are supported only in user messages.",
                        code="invalid_request_error", stage="messages",
                    )
                tool_calls = message.get("tool_calls")
                thinking = _anthropic_thinking_blocks(message)
                if tool_calls or thinking:
                    blocks: list[dict[str, Any]] = list(thinking)
                    if content:
                        text = _extract_message_text(content)
                        if text:
                            blocks.append({"type": "text", "text": text})
                    for tc in tool_calls or []:
                        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                        raw_args = fn.get("arguments", "{}")
                        if isinstance(raw_args, str):
                            try:
                                input_dict = json.loads(raw_args) if raw_args.strip() else {}
                            except Exception:
                                input_dict = {}
                        elif isinstance(raw_args, dict):
                            input_dict = raw_args
                        else:
                            input_dict = {}
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc.get("id", ""),
                                "name": fn.get("name", ""),
                                "input": input_dict,
                            }
                        )
                    _append_anthropic_turn(chat_messages, "assistant", blocks)
                else:
                    _append_anthropic_turn(chat_messages, "assistant", content if content is not None else "")
            elif role == "tool":
                call_id = message.get("tool_call_id") or message.get("id") or ""
                if isinstance(content, (dict, list)):
                    content_text = json.dumps(content, ensure_ascii=False)
                else:
                    content_text = _extract_message_text(content) if content is not None else ""
                result_block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content_text,
                }
                if message.get("is_error"):
                    result_block["is_error"] = True
                _append_anthropic_turn(chat_messages, "user", [result_block])
            else:
                from openai_compatible_bridge.core.images import anthropic_image_content
                _append_anthropic_turn(chat_messages, "user", anthropic_image_content(content))

        if not chat_messages:
            chat_messages.append({"role": "user", "content": ""})
        body: dict[str, Any] = {
            "model": model,
            "messages": chat_messages,
            "max_tokens": max_tokens or 4096,
            "stream": stream,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if stop is not None:
            body["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
        if reasoning_effort is not None:
            body["output_config"] = {"effort": reasoning_effort}
        # Preserved-thinking Claude lines are adaptive by nature: an omitted `thinking`
        # already runs adaptively on them (5.6 cannot turn thinking off at all), so
        # making the default explicit does not change behavior — it only attaches the
        # binding policy that keeps rewritten prefixes from failing the request.
        if reasoning_effort is not None or supports_anthropic_thinking_binding_controls(model):
            body["thinking"] = anthropic_thinking_for_model(model, {"type": "adaptive"})
        if tools is not None:
            grazie_tools: list[dict[str, Any]] = []
            for t in tools:
                fn = t.get("function") if t.get("type") == "function" and isinstance(t.get("function"), dict) else t
                grazie_tools.append(
                    {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                    }
                )
            body["tools"] = grazie_tools

        anthropic_tool_choice: dict[str, Any] | None = None
        if tool_choice is not None:
            if tool_choice == "auto":
                anthropic_tool_choice = {"type": "auto"}
            elif tool_choice == "none":
                anthropic_tool_choice = {"type": "none"}
            elif tool_choice == "required":
                anthropic_tool_choice = {"type": "any"}
            elif isinstance(tool_choice, dict):
                fn_dict = tool_choice.get("function")
                name = fn_dict.get("name") if isinstance(fn_dict, dict) else tool_choice.get("name")
                if name and tool_choice.get("type") in (None, "function", "tool"):
                    anthropic_tool_choice = {"type": "tool", "name": name}
                else:
                    anthropic_tool_choice = dict(tool_choice)
        if anthropic_tool_choice is not None:
            body["tool_choice"] = anthropic_tool_choice
        return body

    @staticmethod
    def _build_google_request_body(
        *,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        stop: str | list[str] | None,
        response_format: dict[str, Any] | None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        state_cache: ConversationStateCache | None = None,
    ) -> dict[str, Any]:
        contents, system_parts = _google_contents_and_system(messages, state_cache=state_cache)
        body: dict[str, Any] = {"contents": contents}
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        generation_config: dict[str, Any] = {}
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = max_tokens
        if temperature is not None:
            generation_config["temperature"] = temperature
        if top_p is not None:
            generation_config["topP"] = top_p
        if stop is not None:
            generation_config["stopSequences"] = [stop] if isinstance(stop, str) else list(stop)
        if reasoning_effort is not None:
            generation_config["thinkingConfig"] = {"thinkingLevel": reasoning_effort.upper()}
        _apply_response_format(generation_config, response_format)
        if generation_config:
            body["generationConfig"] = generation_config
        google_tools = _google_tools(tools)
        if google_tools is not None:
            body["tools"] = google_tools
        tool_config = _google_tool_config(tool_choice)
        if tool_config is not None:
            body["toolConfig"] = tool_config
        return body

    def _build_request_body(
        self,
        *,
        protocol: str,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        stop: str | list[str] | None,
        response_format: dict[str, Any] | None,
        reasoning_effort: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        stream: bool = False,
    ) -> dict[str, Any]:
        validate_jetbrains_messages(protocol, messages)
        validate_jetbrains_parameters(
            protocol,
            reasoning_effort=reasoning_effort,
            parallel_tool_calls=parallel_tool_calls,
            response_format=response_format,
        )
        if protocol == JETBRAINS_OPENAI_PROTOCOL or protocol == JETBRAINS_XAI_PROTOCOL:
            return self._build_openai_request_body(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                response_format=response_format,
                reasoning_effort=reasoning_effort,
                protocol=protocol,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                stream=stream,
            )
        if protocol == JETBRAINS_ANTHROPIC_PROTOCOL:
            return self._build_anthropic_request_body(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                stream=stream,
                reasoning_effort=reasoning_effort,
                tools=tools,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            )
        if protocol == JETBRAINS_GOOGLE_PROTOCOL:
            return self._build_google_request_body(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
                response_format=response_format,
                reasoning_effort=reasoning_effort,
                tools=tools,
                tool_choice=tool_choice,
                state_cache=self.state_cache,
            )
        raise VertexAPIError(503, f"Unsupported protocol: {protocol}", code="provider_config_error")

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
        native_model = (resolved_config or {}).get("provider_model", model)
        protocol = self._protocol(resolved_config, model=native_model)
        url = self._url_for_protocol(protocol, model=native_model, stream=False)
        effective_headers_config = dict(resolved_config or {})
        if not (effective_headers_config.get("api_key") or self.token or "").strip():
            effective_headers_config["api_key"] = await self._request_token()
        headers = self._headers(protocol, resolved_config=effective_headers_config, model=native_model)
        body = self._build_request_body(
            protocol=protocol,
            model=native_model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            response_format=response_format,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            stream=False,
        )
        try:
            response = await self.http.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise VertexAPIError(504, f"JetBrains request timed out: {exc}", code="timeout") from exc
        except httpx.RequestError as exc:
            raise VertexAPIError(502, f"JetBrains connection error: {exc}", code="connection_error") from exc

        if response.status_code >= 400:
            raise self.map_http_error(response)

        try:
            payload = response.json()
        except Exception as exc:
            raise VertexAPIError(502, f"Invalid JSON from JetBrains: {exc}", code="bad_gateway") from exc

        if not isinstance(payload, dict) or payload.get("error") or payload.get("type") == "error" or payload.get("status") in {"failed", "cancelled"}:
            raise VertexAPIError(502, "JetBrains returned an upstream error.", code="bad_gateway")
        if protocol == JETBRAINS_ANTHROPIC_PROTOCOL and not isinstance(payload.get("content"), list):
            raise VertexAPIError(502, "Malformed JetBrains Anthropic response.", code="bad_gateway")
        if protocol in {JETBRAINS_OPENAI_PROTOCOL, JETBRAINS_XAI_PROTOCOL} and not isinstance(payload.get("output"), list):
            raise VertexAPIError(502, "Malformed JetBrains Responses response.", code="bad_gateway")

        if protocol == JETBRAINS_GOOGLE_PROTOCOL:
            return _google_response_result(payload, state_cache=self.state_cache)
        elif protocol == JETBRAINS_ANTHROPIC_PROTOCOL:
            # Anthropic response → OpenAI format
            content = payload.get("content", [])
            text_parts = []
            thinking_blocks = []
            tool_calls = None
            for block in content if isinstance(content, list) else []:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif block.get("type") == "thinking":
                        thinking_blocks.append({
                            "type": "thinking",
                            "thinking": block.get("thinking", ""),
                            "signature": block.get("signature", ""),
                        })
                    elif block.get("type") == "redacted_thinking":
                        thinking_blocks.append({"type": "redacted_thinking", "data": block.get("data", "")})
                    elif block.get("type") == "tool_use":
                        if tool_calls is None:
                            tool_calls = []
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(block.get("input", {})),
                            },
                        })
            transformations = input_transformations_summary(payload)
            if transformations is not None:
                _logger.info("jetbrains anthropic response reports input_transformations: %s (model=%s)", transformations, native_model)
            return {
                "text": "".join(text_parts) or None,
                "tool_calls": tool_calls,
                "finish_reason": "tool_calls" if tool_calls else (_map_finish_reason(payload.get("stop_reason")) or "stop"),
                "usage": _anthropic_usage(payload),
                **({"thinking_blocks": thinking_blocks} if thinking_blocks else {}),
            }
        else:
            # OpenAI Responses API → OpenAI Chat Completions format
            text = _xai_text(payload)
            tool_calls = None
            reasoning_items: list[dict[str, Any]] = []
            for item in payload.get("output", []) or []:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "reasoning":
                    reason: dict[str, Any] = {
                        "type": "reasoning",
                        "summary": item.get("summary") if isinstance(item.get("summary"), list) else [],
                    }
                    if item.get("id"):
                        reason["id"] = str(item["id"])
                    encrypted = item.get("encrypted_content")
                    if isinstance(encrypted, str) and encrypted:
                        reason["encrypted_content"] = encrypted
                    if isinstance(item.get("status"), str) and item["status"]:
                        reason["status"] = item["status"]
                    if reason.get("id") or reason.get("encrypted_content"):
                        reasoning_items.append(reason)
                elif item.get("type") == "function_call":
                    if tool_calls is None:
                        tool_calls = []
                    tool_calls.append({
                        "id": item.get("call_id", ""),
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": item.get("arguments", "{}"),
                        },
                    })
            usage = payload.get("usage", {})
            return {
                "text": text or None,
                "tool_calls": tool_calls,
                "finish_reason": "tool_calls" if tool_calls else (_map_finish_reason((payload.get("incomplete_details") or {}).get("reason")) or _map_finish_reason(payload.get("status")) or "stop"),
                "usage": {
                    "prompt_tokens": int(usage.get("input_tokens", 0) or 0),
                    "completion_tokens": int(usage.get("output_tokens", 0) or 0),
                    "total_tokens": int(usage.get("total_tokens", 0) or 0) or (int(usage.get("input_tokens", 0) or 0) + int(usage.get("output_tokens", 0) or 0)),
                },
                **( {"reasoning_items": reasoning_items} if reasoning_items else {} ),
            }

    async def stream_chat(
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
    ):

        native_model = (resolved_config or {}).get("provider_model", model)
        protocol = self._protocol(resolved_config, model=native_model)
        effective_config = {**(resolved_config or {}), "provider_model": native_model, "protocol": protocol}
        request_client = copy.copy(self)
        effective_token = ((resolved_config or {}).get("api_key") or self.token or "").strip()
        if not effective_token:
            effective_token = await self._request_token()
        request_client.token = effective_token
        prev_cfg = request_client._active_resolved_config
        request_client._active_resolved_config = effective_config
        try:
            async for event in ProtocolStream.stream_chat(
                request_client, model=native_model, messages=messages, max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, stop=stop,
                response_format=response_format, resolved_config=effective_config,
                tools=tools, tool_choice=tool_choice, parallel_tool_calls=parallel_tool_calls,
                reasoning_effort=reasoning_effort, _require_complete=True,
            ):
                yield event
        finally:
            request_client._active_resolved_config = prev_cfg
