"""Contract tests for request-scoped Responses tool bindings."""

from __future__ import annotations

import pytest

from openai_compatible_bridge.core.tool_bindings import (
    EXPOSED_NAME_RE,
    ToolBindingError,
    build_tool_binding_set,
    canonical_namespace,
    stable_exposed_name,
)


def _function(name: str, description: str = "test tool", **extra):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {}},
        **extra,
    }


def _custom(name: str, description: str = "custom tool", **extra):
    return {"type": "custom", "name": name, "description": description, **extra}


def _namespace(name: str, tools: list[dict], description: str = "namespace"):
    return {"type": "namespace", "name": name, "description": description, "tools": tools}


def _batch(tools: list[dict], *, batch_id: str = "batch-1", **extra):
    return {"type": "additional_tools", "id": batch_id, "role": "developer", "tools": tools, **extra}


def _build_with_children(children: list[dict], *, namespace: str = "collaboration", top_level_tools=None):
    return build_tool_binding_set(
        top_level_tools=top_level_tools,
        additional_tools_batches=[_batch([_namespace(namespace, children)])],
    )


def test_alias_golden_vectors() -> None:
    function_alias = stable_exposed_name("function", "collaboration", "spawn_agent")
    custom_alias = stable_exposed_name("custom", "editor", "apply_patch")

    assert function_alias == "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v"
    assert custom_alias == "nsc__editor__apply_patch__LHurvS9-GEW0"
    assert EXPOSED_NAME_RE.fullmatch(function_alias)
    assert EXPOSED_NAME_RE.fullmatch(custom_alias)
    assert len(function_alias) <= 64
    assert len(custom_alias) <= 64


def test_canonical_namespace() -> None:
    assert canonical_namespace(None) == "functions"
    assert canonical_namespace("") == "functions"
    assert canonical_namespace("functions") == "functions"
    assert canonical_namespace("Functions") == "Functions"
    assert canonical_namespace(" collaboration") == " collaboration"
    assert canonical_namespace("collaboration") == "collaboration"


def test_nondefault_alias_and_default_bare_are_collision_independent() -> None:
    only_one = _build_with_children(
        [_function("spawn_agent")],
        top_level_tools=[_function("exec", "default tool")],
    )
    with_collision_shape = build_tool_binding_set(
        top_level_tools=[_function("exec", "default tool")],
        additional_tools_batches=[
            _batch([
                _namespace("collaboration", [_function("spawn_agent")]),
                _namespace("operations", [_function("spawn_agent")]),
            ])
        ],
    )

    assert only_one.logical_to_exposed[next(key for key in only_one.logical_to_exposed if key.namespace == "functions")] == "exec"
    assert only_one.logical_to_exposed[next(key for key in only_one.logical_to_exposed if key.namespace == "collaboration")] == (
        "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v"
    )
    collaboration_key = next(key for key in with_collision_shape.logical_to_exposed if key.namespace == "collaboration")
    assert with_collision_shape.logical_to_exposed[collaboration_key] == "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v"


def test_same_bare_name_across_namespaces_both_survive() -> None:
    bindings = build_tool_binding_set(
        top_level_tools=None,
        additional_tools_batches=[
            _batch([
                _namespace("collaboration", [_function("spawn_agent")]),
                _namespace("operations", [_function("spawn_agent")]),
            ])
        ],
    )

    exposed_names = [tool["function"]["name"] for tool in bindings.upstream_tools]
    assert len(exposed_names) == 2
    assert len(set(exposed_names)) == 2
    assert all(name.startswith("nsf__") for name in exposed_names)


def test_duplicate_conflict_matrix() -> None:
    duplicate_child = _function("spawn_agent", "same definition")
    deduped = _build_with_children([duplicate_child, dict(duplicate_child)])
    assert len(deduped.bindings) == 1

    with pytest.raises(ToolBindingError) as redefinition:
        _build_with_children([
            _function("spawn_agent", "first definition"),
            _function("spawn_agent", "different definition"),
        ])
    assert redefinition.value.code == "invalid_request_error"

    with pytest.raises(ToolBindingError) as kind_collision:
        _build_with_children([
            _function("spawn_agent"),
            _custom("spawn_agent"),
        ])
    assert kind_collision.value.code == "unsupported_parameter"

    alias = stable_exposed_name("function", "collaboration", "spawn_agent")
    with pytest.raises(ToolBindingError) as exposed_collision:
        _build_with_children(
            [_function("spawn_agent")],
            top_level_tools=[_function(alias, "collision with generated alias")],
        )
    assert exposed_collision.value.code == "unsupported_parameter"


def test_additional_tools_identical_batches_dedupe_and_nonidentical_batches_fail() -> None:
    batch_a = _batch([_namespace("collaboration", [_function("spawn_agent")])], batch_id="id-a")
    batch_b = _batch([_namespace("collaboration", [_function("spawn_agent")])], batch_id="id-b")
    deduped = build_tool_binding_set(top_level_tools=None, additional_tools_batches=[batch_a, batch_b])
    assert len(deduped.bindings) == 1

    changed = _batch(
        [_namespace("collaboration", [_function("spawn_agent", "different")])],
        batch_id="id-c",
    )
    with pytest.raises(ToolBindingError) as exc:
        build_tool_binding_set(top_level_tools=None, additional_tools_batches=[batch_a, changed])
    assert exc.value.code == "unsupported_parameter"


def test_default_namespace_bare_name_must_be_upstream_representable() -> None:
    with pytest.raises(ToolBindingError) as exc:
        build_tool_binding_set(
            top_level_tools=[_function("not.valid")],
            additional_tools_batches=(),
        )
    assert exc.value.code == "unsupported_parameter"


def test_unicode_nondefault_names_are_sanitized_but_remain_exactly_inverse_mapped() -> None:
    bindings = _build_with_children(
        [_function("spawn agent/유니코드")],
        namespace="협업 tools",
    )

    assert len(bindings.bindings) == 1
    binding = bindings.bindings[0]
    assert EXPOSED_NAME_RE.fullmatch(binding.exposed_name)
    assert binding.key.namespace == "협업 tools"
    assert binding.key.name == "spawn agent/유니코드"
    assert bindings.exposed_to_binding[binding.exposed_name] == binding


def test_malformed_and_unsupported_direct_tool_types_are_distinct() -> None:
    with pytest.raises(ToolBindingError) as unsupported:
        build_tool_binding_set(
            top_level_tools=[{"type": "tool_search"}],
            additional_tools_batches=(),
        )
    assert unsupported.value.code == "unsupported_parameter"

    with pytest.raises(ToolBindingError) as malformed:
        build_tool_binding_set(
            top_level_tools=[{"type": "not_a_schema_type", "name": "x"}],
            additional_tools_batches=(),
        )
    assert malformed.value.code == "invalid_request_error"
