"""Request-scoped logical Responses tool to upstream flat tool bindings."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

MAX_EXPOSED_NAME_CHARS = 64
ALIAS_NAMESPACE_PART_CHARS = 20
ALIAS_NAME_PART_CHARS = 23
ALIAS_DIGEST_CHARS = 12
EXPOSED_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_MESSAGE_ROLES = {
    "unknown",
    "user",
    "assistant",
    "system",
    "critic",
    "discriminator",
    "developer",
    "tool",
}

UNSUPPORTED_DIRECT_TOOL_TYPES = frozenset(
    {
        "file_search",
        "computer",
        "computer_use_preview",
        "web_search",
        "web_search_2025_08_26",
        "mcp",
        "code_interpreter",
        "programmatic_tool_calling",
        "image_generation",
        "local_shell",
        "shell",
        "tool_search",
        "web_search_preview",
        "web_search_preview_2025_03_11",
        "apply_patch",
    }
)


class ToolBindingError(Exception):
    def __init__(self, message: str, *, param: str, code: str) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.code = code


@dataclass(frozen=True, slots=True)
class LogicalToolKey:
    kind: Literal["function", "custom"]
    namespace: str
    name: str


@dataclass(frozen=True, slots=True)
class ToolBinding:
    key: LogicalToolKey
    exposed_name: str
    definition_fingerprint: str
    source: Literal["tools", "additional_tools"]


@dataclass(frozen=True, slots=True)
class ToolBindingSet:
    bindings: tuple[ToolBinding, ...]
    logical_to_exposed: Mapping[LogicalToolKey, str]
    exposed_to_binding: Mapping[str, ToolBinding]
    upstream_tools: tuple[dict[str, Any], ...]
    custom_exposed_names: frozenset[str]


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_namespace(value: Any) -> str:
    if value is None or value == "" or value == "functions":
        return "functions"
    return value


def sanitize_exposed_part(value: str, max_chars: int) -> str:
    return "".join(
        ch if ("A" <= ch <= "Z" or "a" <= ch <= "z" or "0" <= ch <= "9" or ch in "_-") else "_"
        for ch in value
    )[:max_chars]


def stable_exposed_name(kind: Literal["function", "custom"], canonical_ns: str, logical_name: str) -> str:
    if canonical_ns == "functions":
        return logical_name
    material = canonical_json([kind, canonical_ns, logical_name]).encode("utf-8")
    digest = base64.urlsafe_b64encode(hashlib.sha256(material).digest()).decode("ascii").rstrip("=")[
        :ALIAS_DIGEST_CHARS
    ]
    prefix = "nsf" if kind == "function" else "nsc"
    ns_part = sanitize_exposed_part(canonical_ns, ALIAS_NAMESPACE_PART_CHARS)
    name_part = sanitize_exposed_part(logical_name, ALIAS_NAME_PART_CHARS)
    return f"{prefix}__{ns_part}__{name_part}__{digest}"


def validate_additional_tools_batch(batch: Any, *, param: str = "input") -> None:
    if not isinstance(batch, Mapping):
        raise ToolBindingError(
            "additional_tools entries must be objects.",
            param=param,
            code="invalid_request_error",
        )
    if "id" not in batch:
        raise ToolBindingError(
            "additional_tools without an id is an incremental tool declaration; incremental tool declarations are unsupported by this bridge mode.",
            param=param,
            code="unsupported_parameter",
        )
    batch_id = batch.get("id")
    if not isinstance(batch_id, str) or not batch_id:
        raise ToolBindingError(
            "additional_tools.id must be a non-empty string when provided.",
            param=param,
            code="invalid_request_error",
        )
    role = batch.get("role")
    if not isinstance(role, str) or role not in _MESSAGE_ROLES:
        raise ToolBindingError(
            "additional_tools.role must be a valid Responses message role string.",
            param=param,
            code="invalid_request_error",
        )
    if role != "developer":
        raise ToolBindingError(
            f"additional_tools role {role!r} cannot be represented without losing provenance in this bridge mode.",
            param=param,
            code="unsupported_parameter",
        )
    if not isinstance(batch.get("tools"), list):
        raise ToolBindingError(
            "additional_tools.tools must be an array.",
            param=param,
            code="invalid_request_error",
        )


def additional_tools_batch_fingerprint(batch: Mapping[str, Any]) -> str:
    material = {key: value for key, value in batch.items() if key != "id"}
    return hashlib.sha256(canonical_json(material).encode("utf-8")).hexdigest()


def _json_fingerprint(value: Any, *, param: str) -> str:
    try:
        encoded = canonical_json(value).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ToolBindingError(
            "Tool definitions must be JSON-serializable without NaN values.",
            param=param,
            code="invalid_request_error",
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _normalized_original_tool_definition(
    tool: Mapping[str, Any],
    *,
    kind: Literal["function", "custom"],
    allow_nested_function: bool,
) -> dict[str, Any]:
    if kind == "function" and allow_nested_function and isinstance(tool.get("function"), Mapping):
        fields = dict(tool["function"])
        outer = {key: value for key, value in tool.items() if key not in {"type", "function"}}
    else:
        fields = {key: value for key, value in tool.items() if key != "type"}
        outer = {}
    return {"fields": fields, "outer": outer}


def _function_fields(
    tool: Mapping[str, Any],
    *,
    allow_nested_function: bool,
) -> Mapping[str, Any]:
    if allow_nested_function and isinstance(tool.get("function"), Mapping):
        return tool["function"]
    return tool


def _description_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _validate_tool_name(value: Any, *, param: str) -> str:
    if not isinstance(value, str) or value == "":
        raise ToolBindingError(
            "Tool declarations require a non-empty string name.",
            param=param,
            code="invalid_request_error",
        )
    return value


def _validate_namespace_declaration(entry: Mapping[str, Any], *, param: str) -> tuple[str, list[Any]]:
    name = entry.get("name")
    if not isinstance(name, str) or name == "":
        raise ToolBindingError(
            "namespace tool declarations require a non-empty string name.",
            param=param,
            code="invalid_request_error",
        )
    if not isinstance(entry.get("description"), str):
        raise ToolBindingError(
            "namespace tool declarations require a string description.",
            param=param,
            code="invalid_request_error",
        )
    children = entry.get("tools")
    if not isinstance(children, list) or not children:
        raise ToolBindingError(
            "namespace tool declarations require a non-empty tools array.",
            param=param,
            code="invalid_request_error",
        )
    return name, children


def _collect_declaration(
    declarations: list[dict[str, Any]],
    *,
    raw_tool: Any,
    kind: Literal["function", "custom"],
    namespace: str,
    source: Literal["tools", "additional_tools"],
    allow_nested_function: bool,
    param: str,
) -> None:
    if not isinstance(raw_tool, Mapping):
        raise ToolBindingError(
            "Tool entries must be objects.",
            param=param,
            code="invalid_request_error",
        )
    fields = _function_fields(raw_tool, allow_nested_function=allow_nested_function)
    logical_name = _validate_tool_name(fields.get("name"), param=param)
    if kind == "function":
        parameters = fields.get("parameters")
        if parameters is not None and not isinstance(parameters, Mapping):
            raise ToolBindingError(
                "function tool parameters must be a JSON Schema object.",
                param=param,
                code="invalid_request_error",
            )
    normalized = _normalized_original_tool_definition(
        raw_tool,
        kind=kind,
        allow_nested_function=allow_nested_function,
    )
    declarations.append(
        {
            "kind": kind,
            "namespace": canonical_namespace(namespace),
            "name": logical_name,
            "fields": fields,
            "normalized": normalized,
            "source": source,
            "param": param,
        }
    )


def _collect_tool_entry(
    declarations: list[dict[str, Any]],
    *,
    entry: Any,
    namespace: str,
    source: Literal["tools", "additional_tools"],
    inside_namespace: bool,
    param: str,
) -> None:
    if not isinstance(entry, Mapping):
        raise ToolBindingError(
            "Tool entries must be objects.",
            param=param,
            code="invalid_request_error",
        )
    entry_type = entry.get("type")
    if entry_type == "namespace":
        if inside_namespace:
            raise ToolBindingError(
                "Nested namespace tool declarations are not valid Responses tool declarations.",
                param=param,
                code="invalid_request_error",
            )
        ns_name, children = _validate_namespace_declaration(entry, param=param)
        for child in children:
            if not isinstance(child, Mapping):
                raise ToolBindingError(
                    "namespace child tool entries must be objects.",
                    param=param,
                    code="invalid_request_error",
                )
            child_type = child.get("type")
            if child_type not in {"function", "custom"}:
                raise ToolBindingError(
                    "namespace child tools must be function or custom tools.",
                    param=param,
                    code="invalid_request_error",
                )
            _collect_declaration(
                declarations,
                raw_tool=child,
                kind=child_type,
                namespace=ns_name,
                source=source,
                allow_nested_function=False,
                param=param,
            )
        return

    if entry_type in {"function", "custom"}:
        _collect_declaration(
            declarations,
            raw_tool=entry,
            kind=entry_type,
            namespace=namespace,
            source=source,
            allow_nested_function=source == "tools" and not inside_namespace,
            param=param,
        )
        return

    if inside_namespace:
        raise ToolBindingError(
            "namespace child tools must be function or custom tools.",
            param=param,
            code="invalid_request_error",
        )
    if isinstance(entry_type, str) and entry_type in UNSUPPORTED_DIRECT_TOOL_TYPES:
        raise ToolBindingError(
            f"tool type {entry_type!r} is valid Responses input but is not supported by this flattening bridge mode.",
            param=param,
            code="unsupported_parameter",
        )
    raise ToolBindingError(
        f"Unknown or malformed tool type in tool declaration: {entry_type!r}.",
        param=param,
        code="invalid_request_error",
    )


def _upstream_tool_for_binding(
    *,
    binding: ToolBinding,
    fields: Mapping[str, Any],
) -> dict[str, Any]:
    key = binding.key
    original_description = _description_text(fields.get("description"))
    if key.namespace == "functions":
        description = original_description
    else:
        hint = f"[Call exactly as: {binding.exposed_name}. Logical tool: {key.namespace}.{key.name}.]"
        description = f"{hint} {original_description}" if original_description else hint

    if key.kind == "function":
        parameters = fields.get("parameters")
        return {
            "type": "function",
            "function": {
                "name": binding.exposed_name,
                "description": description,
                "parameters": parameters if isinstance(parameters, Mapping) else {"type": "object", "properties": {}},
            },
        }

    if key.namespace == "functions" and not description:
        description = (
            f"Freeform custom tool '{binding.exposed_name}'. Provide the raw text payload in the 'input' string argument."
        )
    return {
        "type": "function",
        "function": {
            "name": binding.exposed_name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": f"Raw freeform text input for {binding.exposed_name}.",
                    }
                },
                "required": ["input"],
                "additionalProperties": False,
            },
        },
    }


def build_tool_binding_set(
    *,
    top_level_tools: Any,
    additional_tools_batches: Sequence[Mapping[str, Any]],
) -> ToolBindingSet:
    if top_level_tools is None:
        top_entries: list[Any] = []
    elif isinstance(top_level_tools, list):
        top_entries = top_level_tools
    else:
        raise ToolBindingError(
            "tools must be an array.",
            param="tools",
            code="invalid_request_error",
        )

    unique_batches: dict[str, Mapping[str, Any]] = {}
    for batch in additional_tools_batches:
        validate_additional_tools_batch(batch)
        try:
            fingerprint = additional_tools_batch_fingerprint(batch)
        except (TypeError, ValueError) as exc:
            raise ToolBindingError(
                "additional_tools entries must be JSON-serializable without NaN values.",
                param="input",
                code="invalid_request_error",
            ) from exc
        unique_batches.setdefault(fingerprint, batch)
    if len(unique_batches) > 1:
        raise ToolBindingError(
            "multiple non-identical additional_tools batches are unsupported because incremental redefinition or removal semantics cannot be flattened safely.",
            param="input",
            code="unsupported_parameter",
        )

    declarations: list[dict[str, Any]] = []
    for index, entry in enumerate(top_entries):
        _collect_tool_entry(
            declarations,
            entry=entry,
            namespace="functions",
            source="tools",
            inside_namespace=False,
            param=f"tools[{index}]",
        )

    for batch in unique_batches.values():
        for index, entry in enumerate(batch.get("tools") or []):
            _collect_tool_entry(
                declarations,
                entry=entry,
                namespace="functions",
                source="additional_tools",
                inside_namespace=False,
                param="input",
            )

    bindings_by_key: dict[LogicalToolKey, ToolBinding] = {}
    kinds_by_namespace_name: dict[tuple[str, str], str] = {}
    exposed_to_binding: dict[str, ToolBinding] = {}
    ordered_bindings: list[ToolBinding] = []
    upstream_tools: list[dict[str, Any]] = []

    for declaration in declarations:
        kind = declaration["kind"]
        namespace = declaration["namespace"]
        logical_name = declaration["name"]
        param = declaration["param"]
        key = LogicalToolKey(kind=kind, namespace=namespace, name=logical_name)
        fingerprint = _json_fingerprint(
            {
                "kind": kind,
                "namespace": namespace,
                "name": logical_name,
                "definition": declaration["normalized"],
            },
            param=param,
        )

        existing = bindings_by_key.get(key)
        if existing is not None:
            if existing.definition_fingerprint == fingerprint:
                continue
            raise ToolBindingError(
                f"conflicting redefinition for tool {namespace}.{logical_name} ({kind}).",
                param=param,
                code="invalid_request_error",
            )

        namespace_name = (namespace, logical_name)
        existing_kind = kinds_by_namespace_name.get(namespace_name)
        if existing_kind is not None and existing_kind != kind:
            raise ToolBindingError(
                f"tool {namespace}.{logical_name} is declared as both function and custom; codex routing cannot distinguish these declarations.",
                param=param,
                code="unsupported_parameter",
            )
        kinds_by_namespace_name[namespace_name] = kind

        exposed_name = stable_exposed_name(kind, namespace, logical_name)
        if not EXPOSED_NAME_RE.fullmatch(exposed_name):
            raise ToolBindingError(
                f"tool {namespace}.{logical_name} cannot be represented as an upstream function name matching ^[A-Za-z0-9_-]{{1,64}}$.",
                param=param,
                code="unsupported_parameter",
            )
        binding = ToolBinding(
            key=key,
            exposed_name=exposed_name,
            definition_fingerprint=fingerprint,
            source=declaration["source"],
        )
        exposed_existing = exposed_to_binding.get(exposed_name)
        if exposed_existing is not None and exposed_existing.key != key:
            raise ToolBindingError(
                f"distinct logical tools generate the same upstream exposed name {exposed_name!r}.",
                param=param,
                code="unsupported_parameter",
            )

        bindings_by_key[key] = binding
        exposed_to_binding[exposed_name] = binding
        ordered_bindings.append(binding)
        upstream_tools.append(
            _upstream_tool_for_binding(
                binding=binding,
                fields=declaration["fields"],
            )
        )

    bindings_tuple = tuple(ordered_bindings)
    logical_to_exposed = MappingProxyType({binding.key: binding.exposed_name for binding in bindings_tuple})
    exposed_map = MappingProxyType({binding.exposed_name: binding for binding in bindings_tuple})
    custom_exposed = frozenset(binding.exposed_name for binding in bindings_tuple if binding.key.kind == "custom")
    return ToolBindingSet(
        bindings=bindings_tuple,
        logical_to_exposed=logical_to_exposed,
        exposed_to_binding=exposed_map,
        upstream_tools=tuple(upstream_tools),
        custom_exposed_names=custom_exposed,
    )
