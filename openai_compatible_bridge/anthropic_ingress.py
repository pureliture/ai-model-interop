"""Anthropic Messages ingress (POST /v1/messages) translation layer.

Claude Code / Claude Desktop이 말하는 Anthropic 규격을 bridge 내부의
OpenAI-shape 파이프라인으로 변환한다. 순수 함수만 두어 단위 테스트 가능하게 한다.
전송·과금·SSE 프레이밍은 main.py 라우트가 담당한다.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import uuid
from typing import Any

from fastapi.responses import JSONResponse

from openai_compatible_bridge.core.images import (
    ALLOWED_MIME_TYPES,
    MAX_IMAGE_BYTES,
    MAX_IMAGES,
    MAX_TOTAL_BYTES,
)

ANTHROPIC_VERSION = "2023-06-01"

# tool 호출을 지원하는 provider (live 기준).
PROVIDER_TOOL_SUPPORT = {"vertex": True, "foundry": True, "openai_compat": True, "openai_compatible": True, "jetbrains": True, "ollama": False}

# Desktop validator용 기본 context window. 레지스트리 alias별
# `context_length` 키로 override한다 (정확한 값은 운영자가 기입).
DEFAULT_CONTEXT_LENGTH = 128000


class AnthropicBadRequest(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def new_anthropic_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def anthropic_error_response(
    *,
    message: str,
    status_code: int,
    error_type: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"type": "error", "error": {"type": error_type, "message": message}},
    )


def map_status_to_anthropic_error_type(status_code: int) -> str:
    return {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        429: "rate_limit_error",
    }.get(status_code, "api_error" if status_code >= 500 else "invalid_request_error")


def _extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


def _system_to_text(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in system
            if not isinstance(block, dict) or block.get("type") in ("text", None) or "text" in block
        )
    raise AnthropicBadRequest("system must be a string or a list of text blocks.")


def _tool_result_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif block.get("type") in ("thinking", "redacted_thinking"):
                    continue
                elif "text" in block:
                    parts.append(str(block["text"]))
                else:
                    raise AnthropicBadRequest(
                        f"Unsupported tool_result block type: {block.get('type')!r}."
                    )
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def anthropic_messages_to_openai(messages: Any) -> list[dict[str, Any]]:
    """Anthropic messages 배열을 OpenAI-shape 배열로 변환한다.

    - assistant tool_use -> tool_calls
    - user tool_result -> role=tool 메시지 (is_error는 extra로 보존)
    - thinking/redacted_thinking -> 스킵
    - user image(base64) -> OpenAI image_url data URL, 그 외 미디어 -> 400
    """
    if not isinstance(messages, list) or not messages:
        raise AnthropicBadRequest("messages must be a non-empty array.")

    openai_messages: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise AnthropicBadRequest(f"messages[{index}] must be an object.")
        extra = set(message) - {"role", "content"}
        if extra:
            field = sorted(extra)[0]
            raise AnthropicBadRequest(f"messages[{index}].{field} cannot be represented in the chat protocol.")
        role = message.get("role")
        if role not in ("user", "assistant", "system"):
            raise AnthropicBadRequest(f"messages[{index}].role must be user, assistant, or system.")
        content = message.get("content")

        if role == "system":
            if isinstance(content, list):
                for block_index, block in enumerate(content):
                    if not isinstance(block, dict) or block.get("type") != "text" or set(block) - {"type", "text"}:
                        raise AnthropicBadRequest(f"messages[{index}].content[{block_index}] cannot be represented in chat protocol.")
            text = _extract_text(content)
            openai_messages.append({"role": "system", "content": text})
            continue

        if isinstance(content, str):
            openai_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise AnthropicBadRequest(f"messages[{index}].content must be a string or an array.")

        text_parts: list[str] = []
        user_blocks: list[dict[str, Any]] = []
        has_images = False
        tool_calls: list[dict[str, Any]] = []
        tool_messages: list[dict[str, Any]] = []
        for block_index, block in enumerate(content):
            if not isinstance(block, dict):
                raise AnthropicBadRequest(f"messages[{index}] content blocks must be objects.")
            block_type = block.get("type")
            if block_type == "text":
                extra = block.keys() - {"type", "text"}
                if extra:
                    raise AnthropicBadRequest(f"messages[{index}].content[{block_index}].{sorted(extra)[0]} cannot be represented in chat protocol.")
                text = str(block.get("text", ""))
                text_parts.append(text)
                user_blocks.append({"type": "text", "text": text})
            elif block_type == "image":
                path = f"messages[{index}].content[{block_index}]"
                if role != "user":
                    raise AnthropicBadRequest(f"{path}: image requires user role for chat protocol.")
                extra = block.keys() - {"type", "source"}
                if extra:
                    raise AnthropicBadRequest(f"{path}.{sorted(extra)[0]} cannot be represented in chat protocol.")
                source = block.get("source")
                if not isinstance(source, dict) or source.get("type") != "base64":
                    raise AnthropicBadRequest(f"{path}.source: only base64 is supported for chat protocol.")
                extra = source.keys() - {"type", "media_type", "data"}
                if extra:
                    raise AnthropicBadRequest(f"{path}.source.{sorted(extra)[0]} cannot be represented in chat protocol.")
                media_type, data = source.get("media_type"), source.get("data")
                if not isinstance(media_type, str) or not isinstance(data, str) or not data:
                    raise AnthropicBadRequest(f"{path}.source requires media_type and data for chat protocol.")
                user_blocks.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}})
                has_images = True
            elif block_type == "thinking" or block_type == "redacted_thinking":
                continue
            elif block_type == "tool_use":
                if role != "assistant":
                    raise AnthropicBadRequest("tool_use blocks must be in assistant messages.")
                name = block.get("name", "")
                raw_input = block.get("input", {})
                if not isinstance(name, str) or not name:
                    raise AnthropicBadRequest("tool_use blocks require a name.")
                if isinstance(raw_input, dict):
                    args_str = json.dumps(raw_input, ensure_ascii=False)
                elif isinstance(raw_input, str):
                    args_str = raw_input
                else:
                    raise AnthropicBadRequest("tool_use input must be an object.")
                tool_calls.append(
                    {
                        "id": str(block.get("id", "")),
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                )
            elif block_type == "tool_result":
                if role != "user":
                    raise AnthropicBadRequest("tool_result blocks must be in user messages.")
                tool_use_id = block.get("tool_use_id", "")
                if not tool_use_id:
                    raise AnthropicBadRequest("tool_result blocks require tool_use_id.")
                tool_message: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": str(tool_use_id),
                    "content": _tool_result_to_text(block.get("content", "")),
                }
                if block.get("is_error") is True:
                    tool_message["is_error"] = True
                tool_messages.append(tool_message)
            else:
                raise AnthropicBadRequest(f"Unsupported content block type: {block_type!r}.")

        if role == "assistant":
            text = "".join(text_parts)
            entry: dict[str, Any] = {"role": "assistant", "content": text if text or not tool_calls else None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            openai_messages.append(entry)
        else:
            text = "".join(text_parts)
            if has_images and tool_messages:
                raise AnthropicBadRequest(f"messages[{index}].content: mixed image and tool result cannot be represented in chat protocol.")
            if has_images:
                openai_messages.append({"role": "user", "content": user_blocks})
            elif text or not tool_messages:
                openai_messages.append({"role": "user", "content": text})
            openai_messages.extend(tool_messages)

    return openai_messages


def anthropic_tools_to_openai(tools: Any) -> list[dict[str, Any]] | None:
    if tools is None:
        return None
    if not isinstance(tools, list) or not tools:
        raise AnthropicBadRequest("tools must be a non-empty array when present.")
    openai_tools: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise AnthropicBadRequest(f"tools[{index}] must be an object.")
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise AnthropicBadRequest(f"tools[{index}].name must be a non-empty string.")
        input_schema = tool.get("input_schema", {})
        if not isinstance(input_schema, dict):
            raise AnthropicBadRequest(f"tools[{index}].input_schema must be an object.")
        entry: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": name,
                "description": str(tool.get("description", "")),
                "parameters": input_schema,
            },
        }
        openai_tools.append(entry)
    return openai_tools


def anthropic_tool_choice_to_openai(tool_choice: Any) -> str | dict[str, Any] | None:
    if tool_choice is None:
        return None
    if not isinstance(tool_choice, dict):
        raise AnthropicBadRequest("tool_choice must be an object.")
    choice_type = tool_choice.get("type")
    if choice_type == "auto":
        return "auto"
    if choice_type == "any":
        return "required"
    if choice_type == "none":
        return "none"
    if choice_type == "tool":
        name = (tool_choice.get("name") or tool_choice.get("tool", {}).get("name")
                if isinstance(tool_choice.get("tool"), dict) else tool_choice.get("name"))
        if not isinstance(name, str) or not name:
            raise AnthropicBadRequest("tool_choice of type tool requires a name.")
        return {"type": "function", "function": {"name": name}}
    raise AnthropicBadRequest(f"Unsupported tool_choice type: {choice_type!r}.")


def _validate_native_image_block(
    block: dict[str, Any],
    *,
    path: str,
    image_state: dict[str, int],
) -> None:
    source = block.get("source")
    if not isinstance(source, dict) or source.get("type") != "base64":
        raise AnthropicBadRequest(f"{path}.source: only base64 image sources are supported.")
    media_type = source.get("media_type")
    data = source.get("data")
    if not isinstance(media_type, str) or not isinstance(data, str) or not data:
        raise AnthropicBadRequest(f"{path}.source requires media_type and data.")
    if media_type.lower() not in ALLOWED_MIME_TYPES:
        raise AnthropicBadRequest(
            f"{path}.source.media_type must be one of: {', '.join(sorted(ALLOWED_MIME_TYPES))}."
        )
    compact_data = re.sub(r"\s+", "", data)
    try:
        decoded = base64.b64decode(compact_data, validate=True)
    except (binascii.Error, ValueError):
        raise AnthropicBadRequest(f"{path}.source.data is not valid base64.") from None
    if not decoded:
        raise AnthropicBadRequest(f"{path}.source.data is empty.")
    if len(decoded) > MAX_IMAGE_BYTES:
        raise AnthropicBadRequest(f"{path} exceeds {MAX_IMAGE_BYTES} decoded bytes.")
    image_state["count"] += 1
    if image_state["count"] > MAX_IMAGES:
        raise AnthropicBadRequest(f"At most {MAX_IMAGES} images are accepted per request.")
    image_state["bytes"] += len(decoded)
    if image_state["bytes"] > MAX_TOTAL_BYTES:
        raise AnthropicBadRequest(f"Total image bytes exceed {MAX_TOTAL_BYTES}.")


def _validate_native_tool_result_content(
    content: Any,
    *,
    path: str,
    role: str,
    image_state: dict[str, int],
) -> None:
    if content is None or isinstance(content, str):
        return
    if not isinstance(content, list):
        raise AnthropicBadRequest(f"{path}.content must be a string or an array.")
    for index, block in enumerate(content):
        block_path = f"{path}.content[{index}]"
        if not isinstance(block, dict):
            raise AnthropicBadRequest(f"{block_path} must be an object.")
        block_type = block.get("type")
        if block_type == "text":
            if not isinstance(block.get("text"), str):
                raise AnthropicBadRequest(f"{block_path}.text must be a string.")
        elif block_type == "image":
            if role != "user":
                raise AnthropicBadRequest(f"{block_path}: image requires user role.")
            _validate_native_image_block(block, path=block_path, image_state=image_state)
        elif isinstance(block.get("content"), (list, str)):
            _validate_native_tool_result_content(
                block.get("content"), path=block_path, role=role, image_state=image_state
            )


def validate_native_anthropic_messages(messages: Any) -> list[dict[str, Any]]:
    """Validate the minimum Anthropic-native message contract without converting it."""
    if not isinstance(messages, list) or not messages:
        raise AnthropicBadRequest("messages must be a non-empty array.")
    image_state = {"count": 0, "bytes": 0}
    for index, message in enumerate(messages):
        path = f"messages[{index}]"
        if not isinstance(message, dict):
            raise AnthropicBadRequest(f"{path} must be an object.")
        role = message.get("role")
        if role not in ("user", "assistant", "system"):
            raise AnthropicBadRequest(f"{path}.role must be user, assistant, or system.")
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise AnthropicBadRequest(f"{path}.content must be a string or an array.")
        for block_index, block in enumerate(content):
            block_path = f"{path}.content[{block_index}]"
            if not isinstance(block, dict):
                raise AnthropicBadRequest(f"{block_path} must be an object.")
            block_type = block.get("type")
            if block_type == "text":
                if not isinstance(block.get("text"), str):
                    raise AnthropicBadRequest(f"{block_path}.text must be a string.")
            elif block_type == "image":
                if role != "user":
                    raise AnthropicBadRequest(f"{block_path}: image requires user role.")
                _validate_native_image_block(block, path=block_path, image_state=image_state)
            elif block_type == "tool_use":
                if role != "assistant":
                    raise AnthropicBadRequest(f"{block_path}: tool_use requires assistant role.")
                if not isinstance(block.get("name"), str) or not block.get("name"):
                    raise AnthropicBadRequest(f"{block_path}.name must be a non-empty string.")
                if not isinstance(block.get("input", {}), dict):
                    raise AnthropicBadRequest(f"{block_path}.input must be an object.")
            elif block_type == "tool_result":
                if role != "user":
                    raise AnthropicBadRequest(f"{block_path}: tool_result requires user role.")
                if not block.get("tool_use_id"):
                    raise AnthropicBadRequest(f"{block_path}.tool_use_id is required.")
                _validate_native_tool_result_content(
                    block.get("content"), path=block_path, role=role, image_state=image_state
                )
            elif isinstance(block.get("content"), (list, str)):
                _validate_native_tool_result_content(
                    block.get("content"), path=block_path, role=role, image_state=image_state
                )
    return messages


def _validate_native_system(system: Any) -> None:
    if system is None or isinstance(system, str):
        return
    if not isinstance(system, list):
        raise AnthropicBadRequest("system must be a string or a list of text blocks.")
    for index, block in enumerate(system):
        if not isinstance(block, dict):
            raise AnthropicBadRequest(f"system[{index}] must be an object.")
        if block.get("type") == "text" and not isinstance(block.get("text"), str):
            raise AnthropicBadRequest(f"system[{index}].text must be a string.")


def parse_native_anthropic_messages_params(payload: Any) -> dict[str, Any]:
    """Validate Anthropic-native input while preserving provider-owned schema fields."""
    if not isinstance(payload, dict):
        raise AnthropicBadRequest("Request body must be a JSON object.")
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise AnthropicBadRequest("model must be a non-empty string.")
    messages = validate_native_anthropic_messages(payload.get("messages"))
    max_tokens = payload.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise AnthropicBadRequest("max_tokens must be a positive integer.")

    _validate_native_system(payload.get("system"))

    temperature = payload.get("temperature")
    if temperature is not None and not isinstance(temperature, (int, float)):
        raise AnthropicBadRequest("temperature must be a number.")
    top_p = payload.get("top_p")
    if top_p is not None and not isinstance(top_p, (int, float)):
        raise AnthropicBadRequest("top_p must be a number.")
    top_k = payload.get("top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int)):
        raise AnthropicBadRequest("top_k must be an integer.")
    stop = payload.get("stop_sequences")
    if stop is not None and not (
        isinstance(stop, str) or (isinstance(stop, list) and all(isinstance(s, str) for s in stop))
    ):
        raise AnthropicBadRequest("stop_sequences must be a string or an array of strings.")

    output_config = payload.get("output_config")
    if output_config is not None and not isinstance(output_config, dict):
        raise AnthropicBadRequest("output_config must be an object.")
    reasoning_effort = (output_config or {}).get("effort")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str)
        or reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}
    ):
        raise AnthropicBadRequest(
            "output_config.effort must be one of: low, medium, high, xhigh, max."
        )

    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise AnthropicBadRequest("stream must be a boolean.")
    tools = payload.get("tools")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(tool, dict) for tool in tools)):
        raise AnthropicBadRequest("tools must be an array of objects.")
    tool_choice = payload.get("tool_choice")
    if tool_choice is not None and not isinstance(tool_choice, dict):
        raise AnthropicBadRequest("tool_choice must be an object.")
    thinking = payload.get("thinking")
    if thinking is not None and not isinstance(thinking, dict):
        raise AnthropicBadRequest("thinking must be an object.")

    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
        "stop": stop,
        "stream": stream,
        "tools": tools,
        "tool_choice": tool_choice,
    }


def parse_anthropic_chat_params(payload: Any) -> dict[str, Any]:
    """POST /v1/messages body를 검증하고 내부 파라미터 dict로 변환한다."""
    if not isinstance(payload, dict):
        raise AnthropicBadRequest("Request body must be a JSON object.")
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise AnthropicBadRequest("model must be a non-empty string.")
    messages = anthropic_messages_to_openai(payload.get("messages"))
    max_tokens = payload.get("max_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise AnthropicBadRequest("max_tokens must be a positive integer.")

    system_text = _system_to_text(payload.get("system"))
    if system_text:
        messages = [{"role": "system", "content": system_text}, *messages]

    temperature = payload.get("temperature")
    if temperature is not None and not isinstance(temperature, (int, float)):
        raise AnthropicBadRequest("temperature must be a number.")
    top_p = payload.get("top_p")
    if top_p is not None and not isinstance(top_p, (int, float)):
        raise AnthropicBadRequest("top_p must be a number.")
    stop = payload.get("stop_sequences")
    if stop is not None and not (
        isinstance(stop, str) or (isinstance(stop, list) and all(isinstance(s, str) for s in stop))
    ):
        raise AnthropicBadRequest("stop_sequences must be a string or an array of strings.")

    output_config = payload.get("output_config")
    if output_config is not None and not isinstance(output_config, dict):
        raise AnthropicBadRequest("output_config must be an object.")
    reasoning_effort = (output_config or {}).get("effort")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str)
        or reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}
    ):
        raise AnthropicBadRequest(
            "output_config.effort must be one of: low, medium, high, xhigh, max."
        )

    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise AnthropicBadRequest("stream must be a boolean.")

    raw_tool_choice = payload.get("tool_choice")
    if isinstance(raw_tool_choice, dict) and "disable_parallel_tool_use" in raw_tool_choice:
        raise AnthropicBadRequest("tool_choice.disable_parallel_tool_use is not supported for this route protocol.")
    tool_choice = anthropic_tool_choice_to_openai(raw_tool_choice)

    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "reasoning_effort": reasoning_effort,
        "stop": stop,
        "stream": stream,
        "tools": anthropic_tools_to_openai(payload.get("tools")),
        "tool_choice": tool_choice,
    }


def _backconverted_anthropic_usage(usage: dict[str, Any]) -> dict[str, int]:
    """Rebuild Anthropic-shaped usage from the bridge's normalized internal usage.

    Internally `prompt_tokens` is the total input (uncached + cache read + cache
    creation); the Anthropic schema expects `input_tokens` to be the uncached
    remainder with cache counters separate, so the native counters — when the
    upstream reported them — are subtracted back out and re-emitted.
    """
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    output = int(usage.get("completion_tokens", 0) or 0)
    cache_read = usage.get("cache_read_input_tokens")
    cache_creation = usage.get("cache_creation_input_tokens")
    read_valid = cache_read if isinstance(cache_read, int) and not isinstance(cache_read, bool) and cache_read >= 0 else None
    creation_valid = cache_creation if isinstance(cache_creation, int) and not isinstance(cache_creation, bool) and cache_creation >= 0 else None
    result: dict[str, int] = {
        "input_tokens": max(0, prompt - (read_valid or 0) - (creation_valid or 0)),
        "output_tokens": output,
    }
    if read_valid is not None:
        result["cache_read_input_tokens"] = read_valid
    if creation_valid is not None:
        result["cache_creation_input_tokens"] = creation_valid
    return result


def openai_result_to_anthropic(
    result: dict[str, Any], *, model: str, message_id: str,
) -> dict[str, Any]:
    """내부 chat 결과 {text, tool_calls, finish_reason, usage}를 Anthropic 응답으로 변환."""
    content: list[dict[str, Any]] = []
    text = result.get("text")
    if text:
        content.append({"type": "text", "text": str(text)})
    for call in result.get("tool_calls") or []:
        fn = call.get("function", {}) if isinstance(call, dict) else {}
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except (TypeError, ValueError):
            parsed_args = {}
        if not isinstance(parsed_args, dict):
            parsed_args = {}
        content.append(
            {
                "type": "tool_use",
                "id": str(call.get("id", "")),
                "name": str(fn.get("name", "")),
                "input": parsed_args,
            }
        )
    finish = result.get("finish_reason") or "stop"
    if finish == "content_filter":
        stop_reason = "refusal"
    elif result.get("tool_calls"):
        stop_reason = "tool_use"
    elif finish in ("stop", "tool_calls"):
        stop_reason = "end_turn" if finish == "stop" else "tool_use"
    elif finish == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    usage = result.get("usage", {}) if isinstance(result.get("usage"), dict) else {}
    response = {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": _backconverted_anthropic_usage(usage),
    }
    if stop_reason == "refusal":
        response["stop_details"] = {"type": "refusal"}
    return response


def sse_event(payload: dict[str, Any]) -> str:
    event_type = payload.get("type")
    event_line = f"event: {event_type}\n" if isinstance(event_type, str) and event_type else ""
    return f"{event_line}data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class AnthropicStreamState:
    """provider 스트림 이벤트를 Anthropic SSE 이벤트 문자열로 변환하는 상태머신.

    provider 이벤트 shape: {"delta_text", "delta_tool_calls", "finish_reason", "usage"}.
    tool 델타는 버퍼링 후 종료 시점에 블록으로 방출한다 (live provider는
    tool 스트리밍을 하지 않으므로 정확성 우선).
    """

    def __init__(self, *, message_id: str, model: str) -> None:
        self.message_id = message_id
        self.model = model
        self.started = False
        self.text_open = False
        self.text_chars = 0
        self.tool_buffers: dict[int, dict[str, str]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.saw_event = False

    def _ensure_start(self) -> list[str]:
        if self.started:
            return []
        self.started = True
        return [
            sse_event(
                {
                    "type": "message_start",
                    "message": {
                        "id": self.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                }
            ),
        ]

    def _ensure_text_block(self) -> list[str]:
        if self.text_open:
            return []
        self.text_open = True
        return [
            sse_event(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
            )
        ]

    def feed(self, event: dict[str, Any]) -> list[str]:
        out = self._ensure_start()
        self.saw_event = True
        delta_text = event.get("delta_text", "") or ""
        if delta_text:
            out.extend(self._ensure_text_block())
            self.text_chars += len(delta_text)
            out.append(
                sse_event(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": delta_text},
                    }
                )
            )
        for position, call in enumerate(event.get("delta_tool_calls") or []):
            if not isinstance(call, dict):
                continue
            key = call.get("index", position)
            try:
                key = int(key)
            except (TypeError, ValueError):
                key = position
            buf = self.tool_buffers.setdefault(key, {"id": "", "name": "", "arguments": ""})
            if call.get("id"):
                buf["id"] = str(call["id"])
            fn = call.get("function", {}) if isinstance(call.get("function"), dict) else {}
            if fn.get("name"):
                buf["name"] = str(fn["name"])
            args = fn.get("arguments", "")
            if isinstance(args, str):
                buf["arguments"] += args
        if event.get("finish_reason") is not None:
            self.finish_reason = event["finish_reason"]
        if isinstance(event.get("usage"), dict):
            self.usage = event["usage"]
        return out

    def finish(self, *, prompt_tokens: int, completion_text: str) -> list[str]:
        out: list[str] = []
        if not self.started:
            out.extend(self._ensure_start())
        text_block_count = 1 if self.text_open else 0
        if self.text_open:
            out.append(sse_event({"type": "content_block_stop", "index": 0}))
            self.text_open = False
        for offset, key in enumerate(sorted(self.tool_buffers)):
            buf = self.tool_buffers[key]
            block_index = offset + text_block_count
            try:
                parsed = json.loads(buf["arguments"]) if buf["arguments"].strip() else {}
            except (TypeError, ValueError):
                parsed = {}
            if not isinstance(parsed, dict):
                parsed = {}
            out.append(
                sse_event(
                    {
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": buf["id"] or f"toolu_stream_{key}",
                            "name": buf["name"],
                            "input": {},
                        },
                    }
                )
            )
            out.append(
                sse_event(
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": buf["arguments"],
                        },
                    }
                )
            )
            out.append(sse_event({"type": "content_block_stop", "index": block_index}))
        if self.finish_reason == "content_filter":
            stop_reason = "refusal"
        elif self.finish_reason == "tool_calls":
            stop_reason = "tool_use"
        elif self.finish_reason == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"
        if isinstance(self.usage, dict):
            usage_obj = _backconverted_anthropic_usage(self.usage)
        else:
            usage_obj = {
                "input_tokens": prompt_tokens,
                "output_tokens": max(0, (len(completion_text) + 3) // 4) if completion_text else 0,
            }
        delta: dict[str, Any] = {"stop_reason": stop_reason, "stop_sequence": None}
        if stop_reason == "refusal":
            delta["stop_details"] = {"type": "refusal"}
        out.append(
            sse_event(
                {
                    "type": "message_delta",
                    "delta": delta,
                    "usage": usage_obj,
                }
            )
        )
        out.append(sse_event({"type": "message_stop"}))
        return out
