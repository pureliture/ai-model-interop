"""Thin Responses-tool parity adapter around LiteLLM's responses→chat transform.

LiteLLM owns the broad Responses request/response vocabulary.  This module keeps
only the product-specific tool contract in front of and behind that transform:
request-local logical tool keys, collision-safe exposed names, custom-tool
freeform payloads, and streamed tool-item identity restoration.
"""

from __future__ import annotations

import copy
import json
import uuid
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.responses.litellm_completion_transformation.handler import (
    LiteLLMCompletionTransformationHandler,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.llms.openai import ResponsesAPIStreamEvents
from litellm.types.utils import BaseLiteLLMOpenAIResponseObject

from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.core.tool_bindings import (
    LogicalToolKey,
    ToolBindingError,
    ToolBindingSet,
    build_tool_binding_set,
    canonical_namespace,
)
from openai_compatible_bridge.responses_ingress import (
    ResponsesBadRequest,
    parse_responses_chat_params,
    responses_tool_choice_to_openai,
    restore_tool_call,
    scan_additional_tools_batches,
)

_TOOL_ITEM_TYPES = {"function_call", "custom_tool_call"}
_TOOL_ARGUMENT_EVENT_TYPES = {
    ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA.value,
    ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE.value,
    ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA.value,
    ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DONE.value,
}
_TERMINAL_RESPONSE_EVENT_TYPES = {
    ResponsesAPIStreamEvents.RESPONSE_COMPLETED.value,
    ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE.value,
    ResponsesAPIStreamEvents.RESPONSE_FAILED.value,
}
_TRANSFORM_CONTROL_KEYS = frozenset({
    "custom_llm_provider",
    "api_key",
    "api_base",
    "client",
    "num_retries",
    "drop_params",
    "caller_input",
    "names_non_string_fields",
})
_EXACT_LEGACY_CHAT_KEYS = {
    "messages": "messages",
    "max_tokens": "max_tokens",
    "temperature": "temperature",
    "top_p": "top_p",
    "stop": "stop",
    "stream": "stream",
    "tools": "tools",
    "tool_choice": "tool_choice",
    "parallel_tool_calls": "parallel_tool_calls",
    "response_format": "response_format",
    "reasoning_effort": "reasoning_effort",
}


@dataclass(frozen=True, slots=True)
class PreparedToolParityRequest:
    """Responses input after bridge-owned pre-flattening for LiteLLM."""

    input: str | list[dict[str, Any]]
    responses_api_request: dict[str, Any]
    tool_bindings: ToolBindingSet
    custom_tool_names: frozenset[str]
    public_tools: tuple[dict[str, Any], ...]
    public_tool_choice: Any = None
    has_public_tool_choice: bool = False


@dataclass(frozen=True, slots=True)
class ToolParityChatRequest:
    """LiteLLM-transformed chat request reconciled to the legacy contract."""

    chat_request: dict[str, Any]
    prepared: PreparedToolParityRequest
    legacy_params: dict[str, Any]


def _copy_jsonish(value: Any) -> Any:
    return copy.deepcopy(value)


def _stringify_input_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return None


def _event_type(event: Any) -> str | None:
    value = event.get("type") if isinstance(event, Mapping) else getattr(event, "type", None)
    return getattr(value, "value", value) if value is not None else None


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _set_field(obj: Any, key: str, value: Any) -> None:
    if isinstance(obj, dict):
        obj[key] = value
        return
    try:
        setattr(obj, key, value)
    except Exception:
        object.__setattr__(obj, key, value)


def _clear_field(obj: Any, key: str) -> None:
    if isinstance(obj, dict):
        obj.pop(key, None)
        return
    try:
        setattr(obj, key, None)
    except Exception:
        try:
            object.__setattr__(obj, key, None)
        except Exception:
            pass


def _object_public_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return {str(key): _copy_jsonish(value) for key, value in obj.items()}
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            return dict(model_dump(mode="json", exclude_none=True))
        except TypeError:
            return dict(model_dump(exclude_none=True))
    return {
        key: _copy_jsonish(value)
        for key, value in getattr(obj, "__dict__", {}).items()
        if not key.startswith("_") and value is not None
    }


def _iter_output_items(response: Any) -> Iterable[Any]:
    output = _get_field(response, "output", [])
    if not isinstance(output, list):
        return ()
    return tuple(output)


def _is_custom_exposed_name(exposed_name: str, prepared: PreparedToolParityRequest) -> bool:
    binding = prepared.tool_bindings.exposed_to_binding.get(exposed_name)
    return (binding is not None and binding.key.kind == "custom") or exposed_name in prepared.custom_tool_names


def _normalize_custom_tool_payload(exposed_name: str, raw_payload: Any, prepared: PreparedToolParityRequest) -> Any:
    """Accept LiteLLM's ``content`` spelling as well as the bridge's ``input``.

    The adapter declares flattened custom tools with an ``input`` property, so
    conforming upstream calls already use the legacy spelling.  LiteLLM's own
    generic custom-tool conversion historically uses ``content``; accepting it
    here keeps the inverse mapping bidirectional without weakening the public
    schema, which remains custom-tool ``input``.
    """
    if not _is_custom_exposed_name(exposed_name, prepared):
        return raw_payload
    if isinstance(raw_payload, Mapping):
        if "input" in raw_payload or "content" not in raw_payload:
            return raw_payload
        return json.dumps({"input": raw_payload.get("content")}, ensure_ascii=False)
    if not isinstance(raw_payload, str):
        return raw_payload
    stripped = raw_payload.strip()
    if not stripped:
        return raw_payload
    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError):
        return raw_payload
    if isinstance(parsed, dict) and "input" not in parsed and "content" in parsed:
        return json.dumps({"input": parsed.get("content")}, ensure_ascii=False)
    return raw_payload


def _thought_signature_from_public_item(item: Any) -> str | None:
    fields = _get_field(item, "provider_specific_fields")
    if isinstance(fields, Mapping):
        signature = fields.get("thought_signature") or fields.get("thoughtSignature")
        if isinstance(signature, str) and signature:
            return signature
    call_id = _get_field(item, "call_id")
    if isinstance(call_id, str) and THOUGHT_SIGNATURE_SEPARATOR in call_id:
        signature = call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[1]
        if signature:
            return signature
    return None


def _strip_thought_signature_from_public_item(item: Any) -> None:
    """Keep LiteLLM's signature transport encoding out of Responses output."""
    for key in ("id", "call_id"):
        value = _get_field(item, key)
        if isinstance(value, str) and THOUGHT_SIGNATURE_SEPARATOR in value:
            _set_field(item, key, value.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0])
    fields = _get_field(item, "provider_specific_fields")
    if isinstance(fields, Mapping) and ("thought_signature" in fields or "thoughtSignature" in fields):
        retained = {
            key: _copy_jsonish(value)
            for key, value in fields.items()
            if key not in {"thought_signature", "thoughtSignature"}
        }
        if retained:
            _set_field(item, "provider_specific_fields", retained)
        else:
            _clear_field(item, "provider_specific_fields")


def _restore_item_in_place(item: Any, prepared: PreparedToolParityRequest) -> bool:
    item_type = _get_field(item, "type")
    if item_type not in _TOOL_ITEM_TYPES:
        return False
    exposed_name = _get_field(item, "name")
    if not isinstance(exposed_name, str) or not exposed_name:
        return False
    raw_payload = _get_field(item, "arguments")
    if raw_payload is None:
        raw_payload = _get_field(item, "input", "")
    restored = restore_tool_call(
        exposed_name=exposed_name,
        raw_arguments_or_input=_normalize_custom_tool_payload(exposed_name, raw_payload, prepared),
        bindings=prepared.tool_bindings,
        legacy_custom_names=set(prepared.custom_tool_names),
    )
    _set_field(item, "name", restored.name)
    if restored.namespace is None:
        _clear_field(item, "namespace")
    else:
        _set_field(item, "namespace", restored.namespace)

    if restored.item_type == "custom_tool_call":
        item_id = _get_field(item, "id")
        if isinstance(item_id, str) and item_id.startswith("fc_"):
            _set_field(item, "id", f"ctc_{item_id[3:]}")
        _set_field(item, "type", "custom_tool_call")
        _clear_field(item, "arguments")
        _set_field(item, "input", restored.input if restored.input is not None else "")
    else:
        _set_field(item, "type", "function_call")
        _clear_field(item, "input")
        _set_field(item, "arguments", restored.arguments if restored.arguments is not None else "")
    _strip_thought_signature_from_public_item(item)
    return True


def _dedupe_public_tools(tools: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tool in tools:
        copied = _copy_jsonish(dict(tool))
        try:
            fingerprint = json.dumps(copied, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError):
            fingerprint = repr(copied)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        result.append(copied)
    return tuple(result)


def _public_effective_tools(payload: Mapping[str, Any], additional_batches: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    entries: list[Mapping[str, Any]] = []
    top_level = payload.get("tools")
    if isinstance(top_level, list):
        entries.extend(tool for tool in top_level if isinstance(tool, Mapping))
    for batch in additional_batches:
        batch_tools = batch.get("tools")
        if isinstance(batch_tools, list):
            entries.extend(tool for tool in batch_tools if isinstance(tool, Mapping))
    return _dedupe_public_tools(entries)


def _logical_key_for_replayed_call(*, item_type: str, name: str, namespace: Any) -> LogicalToolKey:
    kind = "custom" if item_type == "custom_tool_call" else "function"
    canonical_ns = canonical_namespace(namespace)
    return LogicalToolKey(kind=kind, namespace=canonical_ns, name=name)


def _rewrite_input_tool_calls(input_value: Any, bindings: ToolBindingSet) -> tuple[Any, set[str]]:
    """Expose already-logical replayed calls as opaque flat names for LiteLLM.

    Without this step LiteLLM applies its own ``{namespace}__{name}`` naming and
    cannot inverse-map the bridge's collision-safe aliases.
    """
    if isinstance(input_value, str) or not isinstance(input_value, list):
        return input_value, set()

    rewritten_items: list[Any] = []
    custom_names: set[str] = set()
    for index, original_item in enumerate(input_value):
        if not isinstance(original_item, dict):
            rewritten_items.append(_copy_jsonish(original_item))
            continue
        item = _copy_jsonish(original_item)
        item_type = item.get("type")
        if item_type == "additional_tools":
            # The binding builder has already folded this batch into
            # responses_api_request["tools"].  Leaving the item in place would
            # make LiteLLM hoist it a second time with its lossy
            # ``{namespace}__{name}`` naming scheme.
            continue
        if item_type in ("item_reference", "reasoning"):
            rewritten_items.append(item)
            continue
        if item_type not in _TOOL_ITEM_TYPES:
            rewritten_items.append(item)
            continue

        raw_name = item.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            # Leave malformed input untouched; parse_responses_chat_params is the
            # validation authority and raises the product-facing error.
            rewritten_items.append(item)
            continue
        logical_key = _logical_key_for_replayed_call(
            item_type=item_type,
            name=raw_name,
            namespace=item.get("namespace"),
        )
        exposed_name = bindings.logical_to_exposed.get(logical_key)
        if exposed_name is None:
            # This mirrors responses_input_to_messages: a replayed namespaced
            # call must resolve through the request-local declaration set.
            if logical_key.namespace != "functions":
                raise ResponsesBadRequest(
                    f"input[{index}] ({item_type}) references undeclared logical tool "
                    f"{logical_key.namespace}.{logical_key.name!r}.",
                    param="input",
                )
            exposed_name = raw_name
        item["name"] = exposed_name
        item.pop("namespace", None)
        if not item.get("call_id"):
            item["call_id"] = str(item.get("id") or f"call_{uuid.uuid4().hex[:24]}")

        if item_type == "custom_tool_call":
            custom_names.add(exposed_name)
            raw_input = item.pop("input", "")
            input_string = _stringify_input_value(raw_input)
            item["arguments"] = json.dumps(
                {"input": input_string if input_string is not None else ""},
                ensure_ascii=False,
            )
            item["type"] = "function_call"
        rewritten_items.append(item)
    return rewritten_items, custom_names


def _responses_shaped_flat_tool(chat_tool: Mapping[str, Any]) -> dict[str, Any]:
    """Represent one pre-flattened bridge tool as a Responses function tool.

    ``build_tool_binding_set`` returns Chat Completions-shaped function wrappers
    because that is the legacy provider-neutral internal form.  LiteLLM's
    Responses transform expects Responses-shaped declarations, however; passing
    the nested wrapper through makes non-OpenAI provider encoders see an empty
    tool name.  All custom tools are already function-encoded at this boundary,
    so unnesting is lossless for the fields LiteLLM consumes.
    """
    function = chat_tool.get("function")
    if not isinstance(function, Mapping):
        return _copy_jsonish(dict(chat_tool))
    result: dict[str, Any] = {"type": "function"}
    for key, value in function.items():
        result[str(key)] = _copy_jsonish(value)
    for key, value in chat_tool.items():
        if key not in {"type", "function"}:
            result[str(key)] = _copy_jsonish(value)
    return result


def prepare_litellm_tool_parity_request(payload: Mapping[str, Any]) -> PreparedToolParityRequest:
    """Build the pre-flattened Responses input LiteLLM can transform safely."""
    input_value = payload.get("input")
    additional_batches = scan_additional_tools_batches(input_value)
    try:
        bindings = build_tool_binding_set(
            top_level_tools=payload.get("tools"),
            additional_tools_batches=additional_batches,
        )
    except ToolBindingError as exc:
        raise ResponsesBadRequest(exc.message, param=exc.param, code=exc.code) from exc

    rewritten_input, replayed_custom_names = _rewrite_input_tool_calls(input_value, bindings)
    responses_request = {
        key: _copy_jsonish(value)
        for key, value in payload.items()
        if key not in {"model", "input", "stream"}
    }
    if bindings.upstream_tools:
        responses_request["tools"] = [_responses_shaped_flat_tool(tool) for tool in bindings.upstream_tools]
    else:
        responses_request.pop("tools", None)
    rewritten_choice = responses_tool_choice_to_openai(
        payload.get("tool_choice"),
        tool_bindings=bindings,
    )
    if rewritten_choice is not None:
        responses_request["tool_choice"] = rewritten_choice
    else:
        responses_request.pop("tool_choice", None)

    return PreparedToolParityRequest(
        input=_copy_jsonish(rewritten_input),
        responses_api_request=responses_request,
        tool_bindings=bindings,
        custom_tool_names=frozenset(set(bindings.custom_exposed_names) | replayed_custom_names),
        public_tools=_public_effective_tools(payload, additional_batches),
        public_tool_choice=_copy_jsonish(payload.get("tool_choice")),
        has_public_tool_choice="tool_choice" in payload and payload.get("tool_choice") is not None,
    )


def build_tool_parity_chat_request(
    payload: Mapping[str, Any],
    *,
    state_cache: ConversationStateCache | None = None,
    model: str | None = None,
    custom_llm_provider: str | None = None,
    stream: bool | None = None,
    **litellm_transform_kwargs: Any,
) -> ToolParityChatRequest:
    """Run LiteLLM's transform and reconcile the product-owned tool/message contract.

    LiteLLM contributes broad Responses-item coverage.  The bridge retains a
    deliberately small boundary for exact ingress semantics: final chat
    ``messages``, flattened ``tools``/``tool_choice``, and scalar parameters are
    the same objects the legacy pipeline validates and sends today.
    """
    legacy_params = parse_responses_chat_params(dict(payload), state_cache=state_cache)
    prepared = prepare_litellm_tool_parity_request(payload)
    transformed = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model=model or str(legacy_params["model"]),
        input=prepared.input,
        responses_api_request=prepared.responses_api_request,
        custom_llm_provider=custom_llm_provider,
        stream=legacy_params["stream"] if stream is None else stream,
        **litellm_transform_kwargs,
    )
    chat_request = _copy_jsonish(transformed)
    for control_key in _TRANSFORM_CONTROL_KEYS:
        chat_request.pop(control_key, None)

    # Product-owned exact contract.  In particular this prevents LiteLLM's
    # provider-targeted message normalizations (structured text parts, image
    # detail defaults, empty-message dropping, reasoning representation) from
    # changing the semantics validated by the legacy ingress layer.
    effective_stream = legacy_params["stream"] if stream is None else stream
    for legacy_key, chat_key in _EXACT_LEGACY_CHAT_KEYS.items():
        value = effective_stream if legacy_key == "stream" else legacy_params.get(legacy_key)
        if value is None:
            chat_request.pop(chat_key, None)
        else:
            chat_request[chat_key] = _copy_jsonish(value)

    return ToolParityChatRequest(
        chat_request=chat_request,
        prepared=prepared,
        legacy_params=legacy_params,
    )


def _json_object_from_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, Mapping):
        return _copy_jsonish(dict(raw_arguments))
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
        except (TypeError, ValueError):
            return {}
        return _copy_jsonish(parsed) if isinstance(parsed, dict) else {}
    return {}


def _extract_litellm_tool_conversation_state(response: Any) -> dict[str, Any]:
    """Build the bridge's internal signed-tool replay state before public restore.

    The public Responses item must expose the clean logical call id.  The
    signature/native-part data is nevertheless needed if a later turn uses
    ``previous_response_id``; keeping it as a private sidecar mirrors the
    legacy split between assistant history and ``ConversationStateCache``.
    """
    tool_calls: list[dict[str, Any]] = []
    google_call_parts: dict[str, dict[str, Any]] = {}
    for item in _iter_output_items(response):
        if _get_field(item, "type") not in _TOOL_ITEM_TYPES:
            continue
        exposed_name = str(_get_field(item, "name", "") or "")
        raw_call_id = str(_get_field(item, "call_id", "") or "")
        clean_call_id = raw_call_id.split(THOUGHT_SIGNATURE_SEPARATOR, 1)[0]
        signature = _thought_signature_from_public_item(item)
        raw_arguments = _get_field(item, "arguments", _get_field(item, "input", ""))
        if isinstance(raw_arguments, str):
            arguments_text = raw_arguments
        else:
            try:
                arguments_text = json.dumps(raw_arguments, ensure_ascii=False)
            except (TypeError, ValueError):
                arguments_text = "{}"
        tool_call: dict[str, Any] = {
            "id": clean_call_id,
            "type": "function",
            "function": {"name": exposed_name, "arguments": arguments_text},
        }
        if signature:
            tool_call["extra_content"] = {"google": {"thought_signature": signature}}
        tool_calls.append(tool_call)

        function_call: dict[str, Any] = {
            "name": exposed_name,
            "args": _json_object_from_arguments(raw_arguments),
        }
        # LiteLLM synthesizes missing ids with a ``call_`` prefix.  Only a
        # non-synthetic clean id can be treated as Gemini's native strict id.
        if clean_call_id and not clean_call_id.startswith("call_"):
            function_call["id"] = clean_call_id
        part: dict[str, Any] = {"functionCall": function_call}
        if signature:
            part["thoughtSignature"] = signature
        if signature or "id" in function_call:
            google_call_parts[clean_call_id] = part
    return {"tool_calls": tool_calls, "google_call_parts": google_call_parts}


def _attach_tool_conversation_state(response: Any, state: Mapping[str, Any]) -> None:
    if not state.get("tool_calls"):
        return
    try:
        object.__setattr__(response, "_wave3_tool_conversation_state", _copy_jsonish(dict(state)))
    except Exception:
        pass


def tool_parity_conversation_state(response: Any) -> dict[str, Any]:
    """Return the private sidecar produced by ``run_litellm_tool_parity_response``."""
    state = getattr(response, "_wave3_tool_conversation_state", None)
    return _copy_jsonish(state) if isinstance(state, dict) else {"tool_calls": [], "google_call_parts": {}}


def restore_litellm_response_tool_items(response: Any, prepared: PreparedToolParityRequest) -> Any:
    """Restore logical tool identity on a non-streaming LiteLLM Responses object."""
    conversation_state = _extract_litellm_tool_conversation_state(response)
    restored_response = copy.deepcopy(response)
    for item in _iter_output_items(restored_response):
        _restore_item_in_place(item, prepared)
    output_items = _get_field(restored_response, "output")
    if isinstance(output_items, list):
        has_tool_item = any(
            _get_field(item, "type") in {"function_call", "custom_tool_call"} for item in output_items
        )
        if has_tool_item:
            filtered_items = []
            for item in output_items:
                if _get_field(item, "type") != "message":
                    filtered_items.append(item)
                    continue
                content = _get_field(item, "content")
                text = ""
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text = "".join(
                        str(_get_field(block, "text") or "")
                        for block in content
                        if isinstance(block, (dict, object))
                    )
                if text:
                    filtered_items.append(item)
            _set_field(restored_response, "output", filtered_items)
    if _get_field(restored_response, "tools") is not None:
        _set_field(restored_response, "tools", [_copy_jsonish(tool) for tool in prepared.public_tools])
    if prepared.has_public_tool_choice and _get_field(restored_response, "tool_choice") is not None:
        _set_field(restored_response, "tool_choice", _copy_jsonish(prepared.public_tool_choice))
    _attach_tool_conversation_state(restored_response, conversation_state)
    return restored_response


def _route_uses_gemini(model: str | None, custom_llm_provider: str | None) -> bool:
    provider = (custom_llm_provider or "").lower()
    if provider in {"gemini", "vertex_ai", "vertex_ai_beta", "vertex-ai"}:
        return True
    model_text = (model or "").lower()
    return model_text.startswith(("gemini/", "vertex_ai/", "vertex-ai/"))


def _legacy_google_tool_signature(tool_call: Mapping[str, Any]) -> str | None:
    extra = tool_call.get("extra_content")
    google = extra.get("google") if isinstance(extra, Mapping) else None
    signature = google.get("thought_signature") if isinstance(google, Mapping) else None
    if isinstance(signature, str) and signature:
        return signature
    native = tool_call.get("_google_part")
    if isinstance(native, Mapping):
        native_signature = native.get("thoughtSignature") or native.get("thought_signature")
        if isinstance(native_signature, str) and native_signature:
            return native_signature
    return None


def _legacy_google_native_call_id(tool_call: Mapping[str, Any]) -> str | None:
    native = tool_call.get("_google_part")
    if not isinstance(native, Mapping):
        return None
    function_call = native.get("functionCall") or native.get("function_call")
    if not isinstance(function_call, Mapping):
        return None
    native_id = function_call.get("id")
    return native_id if isinstance(native_id, str) and native_id else None


def _gemini_transport_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt bridge-native Google metadata to LiteLLM's replay metadata.

    The bridge stores Gemini signatures as ``extra_content.google`` and native
    parts as ``_google_part``.  LiteLLM instead reads
    ``provider_specific_fields.thought_signature`` (or an embedded tool id).
    This copy is transport-only; the canonical parity request remains the
    legacy shape.  Native Gemini call ids are rewritten consistently in the
    assistant call and matching tool result so strict functionResponse matching
    survives without changing client-visible ids.
    """
    copied = _copy_jsonish(messages)
    id_rewrites: dict[str, str] = {}
    for message in copied:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for tool_call in message.get("tool_calls") or []:
            if not isinstance(tool_call, dict):
                continue
            signature = _legacy_google_tool_signature(tool_call)
            if signature:
                fields = tool_call.get("provider_specific_fields")
                merged = dict(fields) if isinstance(fields, Mapping) else {}
                merged.setdefault("thought_signature", signature)
                tool_call["provider_specific_fields"] = merged
            native_id = _legacy_google_native_call_id(tool_call)
            current_id = tool_call.get("id")
            if native_id and isinstance(current_id, str) and current_id != native_id:
                id_rewrites[current_id] = native_id
                tool_call["id"] = native_id
    if id_rewrites:
        for message in copied:
            if not isinstance(message, dict) or message.get("role") != "tool":
                continue
            tool_call_id = message.get("tool_call_id")
            if isinstance(tool_call_id, str) and tool_call_id in id_rewrites:
                message["tool_call_id"] = id_rewrites[tool_call_id]
    return copied


async def run_prepared_litellm_tool_parity_response(
    result: ToolParityChatRequest,
    *,
    model: str | None = None,
    custom_llm_provider: str | None = None,
    stream: bool = False,
    previous_response_client_ids: tuple[str, ...] = (),
    completion_request_overrides: Mapping[str, Any] | None = None,
    **completion_kwargs: Any,
) -> Any:
    """Execute an already validated parity request through LiteLLM.

    ``completion_request_overrides`` is deliberately a transport-only overlay:
    callers may substitute a dispatch model or provider-specific envelope after
    the exact legacy chat contract has been fixed, without letting LiteLLM
    re-normalize messages, tools, or scalar parameters.
    """
    completion_request = _copy_jsonish(result.chat_request)
    completion_model = str(completion_request.get("model") or model or "")
    if _route_uses_gemini(completion_model, custom_llm_provider) and isinstance(completion_request.get("messages"), list):
        completion_request["messages"] = _gemini_transport_messages(completion_request["messages"])
    if completion_request_overrides:
        completion_request.update(_copy_jsonish(dict(completion_request_overrides)))
    if custom_llm_provider is not None:
        completion_request["custom_llm_provider"] = custom_llm_provider
    echoed_request = _copy_jsonish(result.prepared.responses_api_request)
    echoed_request.pop("previous_response_id", None)

    response = await LiteLLMCompletionTransformationHandler().async_response_api_handler(
        previous_response_client_ids,
        litellm_completion_request=completion_request,
        request_input=result.prepared.input,
        responses_api_request=echoed_request,
        **completion_kwargs,
    )
    if stream:
        return adapt_litellm_stream_events(response, result.prepared)
    return restore_litellm_response_tool_items(response, result.prepared)


async def run_litellm_tool_parity_response(
    payload: Mapping[str, Any],
    *,
    state_cache: ConversationStateCache | None = None,
    model: str | None = None,
    custom_llm_provider: str | None = None,
    stream: bool = False,
    previous_response_client_ids: tuple[str, ...] = (),
    completion_request_overrides: Mapping[str, Any] | None = None,
    **completion_kwargs: Any,
) -> Any:
    """Execute one Responses request through LiteLLM without losing bridge semantics.

    The handler's public ``response_api_handler`` always performs LiteLLM's own
    input-message normalization before transport.  This wrapper therefore uses
    LiteLLM's lower-level ``async_response_api_handler`` seam: the adapter first
    builds the exact legacy chat contract, LiteLLM owns provider transport and
    response decoding, and the request-local inverse binding restores tool
    identity afterwards.  ``previous_response_id`` is intentionally removed from
    LiteLLM's echo/session path because the bridge cache has already expanded it.
    """
    result = build_tool_parity_chat_request(
        payload,
        state_cache=state_cache,
        model=model,
        custom_llm_provider=custom_llm_provider,
        stream=stream,
    )
    return await run_prepared_litellm_tool_parity_response(
        result,
        model=model,
        custom_llm_provider=custom_llm_provider,
        stream=stream,
        previous_response_client_ids=previous_response_client_ids,
        completion_request_overrides=completion_request_overrides,
        **completion_kwargs,
    )


def _restore_terminal_response_event(event: Any, prepared: PreparedToolParityRequest) -> Any:
    copied = copy.deepcopy(event)
    response = _get_field(copied, "response")
    if response is not None:
        conversation_state = _extract_litellm_tool_conversation_state(response)
        for item in _iter_output_items(response):
            _restore_item_in_place(item, prepared)
        if _get_field(response, "tools") is not None:
            _set_field(response, "tools", [_copy_jsonish(tool) for tool in prepared.public_tools])
        if prepared.has_public_tool_choice and _get_field(response, "tool_choice") is not None:
            _set_field(response, "tool_choice", _copy_jsonish(prepared.public_tool_choice))
        _attach_tool_conversation_state(response, conversation_state)
    return copied


def _base_event(event_type: str, **fields: Any) -> BaseLiteLLMOpenAIResponseObject:
    return BaseLiteLLMOpenAIResponseObject(type=event_type, **fields)


@dataclass(slots=True)
class _PendingToolStreamItem:
    item_id: str
    output_index: int
    call_id: str
    exposed_name: str
    first_added_event: Any | None = None
    first_delta_event: Any | None = None
    first_done_event: Any | None = None
    item_done_event: Any | None = None
    final_item: Any | None = None
    argument_parts: list[str] = field(default_factory=list)
    final_arguments: str | None = None

    @property
    def payload(self) -> str:
        if self.final_arguments is not None:
            return self.final_arguments
        return "".join(self.argument_parts)


class ToolParityStreamAdapter:
    """Re-sequence LiteLLM tool stream events into the legacy contract.

    LiteLLM's completion-backed stream correctly preserves bytes/order, but its
    items contain upstream flat names.  Tool-item events are therefore buffered
    per item until the terminal response event; identity restoration is exact
    because the adapter uses the request-local inverse binding, never name
    heuristics.  Non-tool lifecycle and text events pass through immediately.
    """

    def __init__(self, prepared: PreparedToolParityRequest) -> None:
        self.prepared = prepared
        self._pending: dict[str, _PendingToolStreamItem] = {}
        self._order: list[str] = []
        self._flushed = False

    def _track(self, event: Any, item_id: str, output_index: int) -> _PendingToolStreamItem:
        state = self._pending.get(item_id)
        if state is None:
            item = _get_field(event, "item")
            state = _PendingToolStreamItem(
                item_id=item_id,
                output_index=output_index,
                call_id=str(_get_field(item, "call_id", "") or ""),
                exposed_name=str(_get_field(item, "name", "") or ""),
            )
            self._pending[item_id] = state
            self._order.append(item_id)
        return state

    def _is_tool_item_event(self, event: Any) -> bool:
        event_type = _event_type(event)
        if event_type not in {
            ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED.value,
            ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE.value,
        }:
            return False
        item = _get_field(event, "item")
        return _get_field(item, "type") in _TOOL_ITEM_TYPES

    def feed(self, event: Any) -> list[Any]:
        """Consume one LiteLLM event and return pass-through/emitted events."""
        event_type = _event_type(event)
        if self._is_tool_item_event(event):
            item = _get_field(event, "item")
            item_id = str(_get_field(event, "item_id", "") or _get_field(item, "id", "") or "")
            output_index = int(_get_field(event, "output_index", 0) or 0)
            if not item_id:
                item_id = str(_get_field(item, "call_id", "") or f"tool_item_{len(self._order)}")
            state = self._track(event, item_id, output_index)
            if event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED.value:
                if state.first_added_event is None:
                    state.first_added_event = copy.deepcopy(event)
                state.exposed_name = str(_get_field(item, "name", state.exposed_name) or state.exposed_name)
                state.call_id = str(_get_field(item, "call_id", state.call_id) or state.call_id)
            else:
                state.item_done_event = copy.deepcopy(event)
                state.final_item = copy.deepcopy(item)
                final_args = _get_field(item, "arguments", _get_field(item, "input"))
                if isinstance(final_args, str):
                    state.final_arguments = final_args
            return []

        if event_type in _TOOL_ARGUMENT_EVENT_TYPES:
            item_id = str(_get_field(event, "item_id", "") or "")
            if item_id in self._pending:
                state = self._pending[item_id]
                if event_type in {
                    ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA.value,
                    ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA.value,
                }:
                    delta = _get_field(event, "delta", "")
                    if isinstance(delta, str):
                        state.argument_parts.append(delta)
                    if state.first_delta_event is None:
                        state.first_delta_event = copy.deepcopy(event)
                else:
                    payload = _get_field(event, "arguments", _get_field(event, "input"))
                    if isinstance(payload, str):
                        state.final_arguments = payload
                    elif payload is not None:
                        try:
                            state.final_arguments = json.dumps(payload, ensure_ascii=False)
                        except (TypeError, ValueError):
                            state.final_arguments = str(payload)
                    if state.first_done_event is None:
                        state.first_done_event = copy.deepcopy(event)
                return []
            # Unbound argument events can occur for provider-invented calls not
            # represented in output_item.added.  Preserve them rather than dropping data.
            return [event]

        if event_type in _TERMINAL_RESPONSE_EVENT_TYPES:
            emitted = self.flush()
            emitted.append(_restore_terminal_response_event(event, self.prepared))
            return emitted
        return [event]

    def _restored_item_object(self, state: _PendingToolStreamItem, *, status: str) -> BaseLiteLLMOpenAIResponseObject:
        source = state.final_item if state.final_item is not None else _get_field(state.first_added_event, "item", {})
        item_data = _object_public_dict(source) if source is not None else {}
        item_id = str(item_data.get("id") or state.item_id or f"fc_{uuid.uuid4().hex[:24]}")
        call_id = str(item_data.get("call_id") or state.call_id or f"call_{uuid.uuid4().hex[:24]}")
        exposed_name = str(item_data.get("name") or state.exposed_name)
        restored = restore_tool_call(
            exposed_name=exposed_name,
            raw_arguments_or_input=_normalize_custom_tool_payload(exposed_name, state.payload, self.prepared),
            bindings=self.prepared.tool_bindings,
            legacy_custom_names=set(self.prepared.custom_tool_names),
        )
        item_data.update({
            "id": item_id,
            "type": restored.item_type,
            "status": status,
            "call_id": call_id,
            "name": restored.name,
        })
        if restored.namespace is not None:
            item_data["namespace"] = restored.namespace
        else:
            item_data.pop("namespace", None)
        if restored.item_type == "custom_tool_call":
            if item_id.startswith("fc_"):
                item_data["id"] = f"ctc_{item_id[3:]}"
            item_data.pop("arguments", None)
            item_data["input"] = "" if status == "in_progress" else (restored.input if restored.input is not None else "")
        else:
            item_data.pop("input", None)
            arguments = restored.arguments if restored.arguments is not None else ""
            if arguments.strip() == "":
                arguments = "{}"
            item_data["arguments"] = "" if status == "in_progress" else arguments
        item_object = BaseLiteLLMOpenAIResponseObject(**item_data)
        _strip_thought_signature_from_public_item(item_object)
        return item_object

    def _flush_one(self, state: _PendingToolStreamItem) -> list[Any]:
        added_item = self._restored_item_object(state, status="in_progress")
        done_item = self._restored_item_object(state, status="completed")
        output_index = state.output_index
        item_id = str(_get_field(added_item, "id", state.item_id))
        exposed_name = state.exposed_name or str(_get_field(done_item, "name", ""))
        restored = restore_tool_call(
            exposed_name=exposed_name,
            raw_arguments_or_input=_normalize_custom_tool_payload(exposed_name, state.payload, self.prepared),
            bindings=self.prepared.tool_bindings,
            legacy_custom_names=set(self.prepared.custom_tool_names),
        )
        events: list[Any] = [
            _base_event(
                ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED.value,
                output_index=output_index,
                item=added_item,
            )
        ]
        if restored.item_type == "custom_tool_call":
            payload = restored.input if restored.input is not None else ""
            delta_type = ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DELTA.value
            done_type = ResponsesAPIStreamEvents.CUSTOM_TOOL_CALL_INPUT_DONE.value
            done_field = "input"
        else:
            payload = restored.arguments if restored.arguments is not None else ""
            if payload.strip() == "":
                payload = "{}"
            delta_type = ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA.value
            done_type = ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE.value
            done_field = "arguments"
        if payload:
            events.append(_base_event(delta_type, item_id=item_id, output_index=output_index, delta=payload))
        events.append(_base_event(done_type, item_id=item_id, output_index=output_index, **{done_field: payload}))
        events.append(_base_event(
            ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE.value,
            output_index=output_index,
            item=done_item,
        ))
        return events

    def flush(self) -> list[Any]:
        if self._flushed:
            return []
        self._flushed = True
        emitted: list[Any] = []
        for item_id in self._order:
            state = self._pending.get(item_id)
            if state is not None:
                emitted.extend(self._flush_one(state))
        return emitted


async def adapt_litellm_stream_events(
    stream: AsyncIterator[Any],
    prepared: PreparedToolParityRequest,
) -> AsyncIterator[Any]:
    """Async iterator adapter for LiteLLM completion-backed Responses streams."""
    adapter = ToolParityStreamAdapter(prepared)
    async for event in stream:
        for emitted in adapter.feed(event):
            yield emitted
    for emitted in adapter.flush():
        yield emitted
