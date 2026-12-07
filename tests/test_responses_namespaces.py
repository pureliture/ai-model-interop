"""P0 contract tests for namespace-aware Responses ingress/egress."""

from __future__ import annotations

import json
import logging

import pytest

from openai_compatible_bridge.responses_ingress import (
    ResponsesBadRequest,
    ResponsesStreamState,
    openai_result_to_responses,
    parse_responses_chat_params,
)

FUNCTION_ALIAS = "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v"
CUSTOM_ALIAS = "nsc__editor__apply_patch__LHurvS9-GEW0"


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


def _spawn_batch(**extra):
    return _batch([_namespace("collaboration", [_function("spawn_agent", "Spawn a worker")])], **extra)


def _custom_batch():
    return _batch([_namespace("editor", [_custom("apply_patch", "Apply edits")])])


def _parse_with_batch(batch, *, input_items=None, **payload):
    items = input_items if input_items is not None else [batch, {"type": "message", "role": "user", "content": "go"}]
    return parse_responses_chat_params({"model": "jetbrains:gpt-6.1-terra", "input": items, **payload})


def _parse_sse_frames(chunks: list[str]) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for block in "".join(chunks).strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_obj = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_obj = json.loads(line[len("data:") :].strip())
        frames.append((event_name, data_obj))
    return frames


def test_two_pass_historical_call_rewrite_before_declaration() -> None:
    params = _parse_with_batch(
        _spawn_batch(),
        input_items=[
            {
                "type": "function_call",
                "call_id": "call_spawn_1",
                "name": "spawn_agent",
                "namespace": "collaboration",
                "arguments": '{"task":"inspect"}',
            },
            {"type": "function_call_output", "call_id": "call_spawn_1", "output": "started"},
            _spawn_batch(),
            {"type": "message", "role": "user", "content": "continue"},
        ],
    )

    assistant = params["messages"][0]
    assert assistant["tool_calls"][0]["id"] == "call_spawn_1"
    assert assistant["tool_calls"][0]["function"]["name"] == FUNCTION_ALIAS
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"task":"inspect"}'


def test_undeclared_nondefault_historical_call_is_invalid_request() -> None:
    with pytest.raises(ResponsesBadRequest) as exc:
        parse_responses_chat_params(
            {
                "model": "jetbrains:gpt-6.1-terra",
                "input": [
                    {
                        "type": "function_call",
                        "call_id": "call_missing",
                        "name": "spawn_agent",
                        "namespace": "collaboration",
                        "arguments": "{}",
                    },
                    {"type": "message", "role": "user", "content": "go"},
                ],
            }
        )
    assert exc.value.code == "invalid_request_error"


def test_bare_historical_call_does_not_infer_nondefault_namespace() -> None:
    params = _parse_with_batch(
        _spawn_batch(),
        input_items=[
            {"type": "function_call", "call_id": "call_bare", "name": "spawn_agent", "arguments": "{}"},
            _spawn_batch(),
            {"type": "message", "role": "user", "content": "go"},
        ],
    )

    assert params["messages"][0]["tool_calls"][0]["function"]["name"] == "spawn_agent"


def test_nonstream_restore_function_namespace() -> None:
    params = _parse_with_batch(_spawn_batch())
    resp = openai_result_to_responses(
        {
            "text": None,
            "tool_calls": [
                {"id": "call_spawn_1", "type": "function", "function": {"name": FUNCTION_ALIAS, "arguments": '{"task":"inspect"}'}}
            ],
            "finish_reason": "tool_calls",
        },
        model="jetbrains:gpt-6.1-terra",
        custom_tool_names=params["custom_tool_names"],
        tool_bindings=params["_responses_tool_bindings"],
    )

    item = resp["output"][0]
    assert item["type"] == "function_call"
    assert item["name"] == "spawn_agent"
    assert item["namespace"] == "collaboration"
    assert item["arguments"] == '{"task":"inspect"}'


def test_nonstream_restore_custom_namespace_and_raw_input() -> None:
    params = _parse_with_batch(_custom_batch())
    raw_input = "*** Begin Patch\n*** End Patch"
    resp = openai_result_to_responses(
        {
            "text": None,
            "tool_calls": [
                {"id": "call_patch_1", "type": "function", "function": {"name": CUSTOM_ALIAS, "arguments": json.dumps({"input": raw_input})}}
            ],
            "finish_reason": "tool_calls",
        },
        model="jetbrains:gpt-6.1-terra",
        custom_tool_names=params["custom_tool_names"],
        tool_bindings=params["_responses_tool_bindings"],
    )

    item = resp["output"][0]
    assert item["type"] == "custom_tool_call"
    assert item["name"] == "apply_patch"
    assert item["namespace"] == "editor"
    assert item["input"] == raw_input
    assert "arguments" not in item


def test_default_namespace_output_omits_namespace() -> None:
    batch = _batch([_namespace("functions", [_function("exec", "Run a command")])])
    params = _parse_with_batch(batch)
    assert params["tools"][0]["function"]["name"] == "exec"

    resp = openai_result_to_responses(
        {
            "text": None,
            "tool_calls": [{"id": "call_exec", "type": "function", "function": {"name": "exec", "arguments": "{}"}}],
        },
        model="jetbrains:gpt-6.1-terra",
        custom_tool_names=params["custom_tool_names"],
        tool_bindings=params["_responses_tool_bindings"],
    )
    item = resp["output"][0]
    assert item["type"] == "function_call"
    assert item["name"] == "exec"
    assert "namespace" not in item


def test_stream_restore_consistency_for_added_done_and_completed() -> None:
    batch = _batch([
        _namespace("collaboration", [_function("spawn_agent", "Spawn a worker")]),
        _namespace("editor", [_custom("apply_patch", "Apply edits")]),
    ])
    params = _parse_with_batch(batch)
    state = ResponsesStreamState(
        response_id="resp_ns_stream",
        model="jetbrains:gpt-6.1-terra",
        custom_tool_names=params["custom_tool_names"],
        tool_bindings=params["_responses_tool_bindings"],
    )
    chunks = state.on_event(
        {
            "delta_tool_calls": [
                {"index": 0, "id": "call_spawn", "function": {"name": FUNCTION_ALIAS, "arguments": '{"task":"x"}'}},
                {"index": 1, "id": "call_patch", "function": {"name": CUSTOM_ALIAS, "arguments": '{"input":"patch text"}'}},
            ],
            "finish_reason": "tool_calls",
        }
    )
    chunks.extend(state.finalize())
    frames = _parse_sse_frames(chunks)

    added = [payload["item"] for event, payload in frames if event == "response.output_item.added" and payload.get("item", {}).get("type") in {"function_call", "custom_tool_call"}]
    done = [payload["item"] for event, payload in frames if event == "response.output_item.done" and payload.get("item", {}).get("type") in {"function_call", "custom_tool_call"}]
    completed_response = frames[-1][1]["response"]
    completed = [item for item in completed_response["output"] if item.get("type") in {"function_call", "custom_tool_call"}]

    def projection(items):
        return [(item["type"], item["name"], item.get("namespace")) for item in items]

    assert projection(added) == projection(done) == projection(completed) == [
        ("function_call", "spawn_agent", "collaboration"),
        ("custom_tool_call", "apply_patch", "editor"),
    ]
    assert completed[1]["input"] == "patch text"


def test_unknown_hallucinated_name_is_not_fuzzy_restored(caplog) -> None:
    params = _parse_with_batch(_spawn_batch())
    secret_arguments = '{"task":"secret argument payload"}'
    with caplog.at_level(logging.WARNING, logger="openai_compatible_bridge.responses_ingress"):
        resp = openai_result_to_responses(
            {
                "text": None,
                "tool_calls": [
                    {"id": "call_hallucinated", "type": "function", "function": {"name": "collaboration_spawn_agent", "arguments": secret_arguments}}
                ],
            },
            model="jetbrains:gpt-6.1-terra",
            custom_tool_names=params["custom_tool_names"],
            tool_bindings=params["_responses_tool_bindings"],
        )

    item = resp["output"][0]
    assert item["type"] == "function_call"
    assert item["name"] == "collaboration_spawn_agent"
    assert "namespace" not in item
    assert "responses_tool_call_unbound" in caplog.text
    assert secret_arguments not in caplog.text


def test_identical_additional_tools_batches_dedupe() -> None:
    first = _spawn_batch(batch_id="batch-a")
    second = _spawn_batch(batch_id="batch-b")
    params = _parse_with_batch(first, input_items=[first, second, "go"])

    assert len(params["_responses_tool_bindings"].bindings) == 1
    assert [tool["function"]["name"] for tool in params["tools"]] == [FUNCTION_ALIAS]


def test_nonidentical_additional_tools_batches_are_unsupported() -> None:
    first = _spawn_batch(batch_id="batch-a")
    changed = _spawn_batch(batch_id="batch-b", world_state_revision=2)
    with pytest.raises(ResponsesBadRequest) as exc:
        parse_responses_chat_params(
            {"model": "jetbrains:gpt-6.1-terra", "input": [first, changed, "go"]}
        )
    assert exc.value.code == "unsupported_parameter"


def test_idless_additional_tools_is_unsupported_incremental_and_malformed_id_is_invalid() -> None:
    idless = _spawn_batch()
    del idless["id"]
    with pytest.raises(ResponsesBadRequest) as unsupported:
        parse_responses_chat_params({"model": "jetbrains:gpt-6.1-terra", "input": [idless, "go"]})
    assert unsupported.value.code == "unsupported_parameter"
    assert "incremental tool declarations are unsupported" in unsupported.value.message

    for malformed_id in (None, "", 3):
        malformed = _spawn_batch(batch_id=malformed_id)
        with pytest.raises(ResponsesBadRequest) as invalid:
            parse_responses_chat_params({"model": "jetbrains:gpt-6.1-terra", "input": [malformed, "go"]})
        assert invalid.value.code == "invalid_request_error"


def test_additional_tools_role_validation_and_supported_role_boundary() -> None:
    valid_but_unsupported = _spawn_batch(role="user")
    with pytest.raises(ResponsesBadRequest) as unsupported:
        parse_responses_chat_params({"model": "jetbrains:gpt-6.1-terra", "input": [valid_but_unsupported, "go"]})
    assert unsupported.value.code == "unsupported_parameter"

    malformed = _spawn_batch(role="not-a-role")
    with pytest.raises(ResponsesBadRequest) as invalid:
        parse_responses_chat_params({"model": "jetbrains:gpt-6.1-terra", "input": [malformed, "go"]})
    assert invalid.value.code == "invalid_request_error"


@pytest.mark.parametrize("location", ["top_level", "additional_tools"])
def test_direct_tool_search_is_unsupported_before_provider(location) -> None:
    batch = _batch([_namespace("collaboration", [_function("spawn_agent")])])
    payload = {"model": "jetbrains:gpt-6.1-terra", "input": [batch, "go"]}
    if location == "top_level":
        payload["tools"] = [{"type": "tool_search"}]
    else:
        batch["tools"].append({"type": "tool_search"})

    with pytest.raises(ResponsesBadRequest) as exc:
        parse_responses_chat_params(payload)
    assert exc.value.code == "unsupported_parameter"


@pytest.mark.parametrize("tool_type", ["web_search", "mcp", "shell", "programmatic_tool_calling"])
def test_direct_hosted_and_program_tools_are_unsupported(tool_type) -> None:
    with pytest.raises(ResponsesBadRequest) as exc:
        parse_responses_chat_params(
            {
                "model": "jetbrains:gpt-6.1-terra",
                "input": "go",
                "tools": [{"type": tool_type}],
            }
        )
    assert exc.value.code == "unsupported_parameter"


def test_tool_search_inside_namespace_is_malformed_not_unsupported() -> None:
    batch = _batch([_namespace("collaboration", [{"type": "tool_search"}])])
    with pytest.raises(ResponsesBadRequest) as exc:
        parse_responses_chat_params({"model": "jetbrains:gpt-6.1-terra", "input": [batch, "go"]})
    assert exc.value.code == "invalid_request_error"


def test_tool_choice_resolution_namespace_unique_ambiguous_and_unknown() -> None:
    unique_params = _parse_with_batch(
        _spawn_batch(),
        tool_choice={"type": "function", "name": "spawn_agent"},
    )
    assert unique_params["tool_choice"] == {"type": "function", "function": {"name": FUNCTION_ALIAS}}

    ambiguous_batch = _batch([
        _namespace("collaboration", [_function("spawn_agent")]),
        _namespace("operations", [_function("spawn_agent")]),
    ])
    namespace_params = _parse_with_batch(
        ambiguous_batch,
        tool_choice={"type": "function", "name": "spawn_agent", "namespace": "collaboration"},
    )
    assert namespace_params["tool_choice"] == {"type": "function", "function": {"name": FUNCTION_ALIAS}}

    with pytest.raises(ResponsesBadRequest) as ambiguous:
        _parse_with_batch(
            ambiguous_batch,
            tool_choice={"type": "function", "name": "spawn_agent"},
        )
    assert ambiguous.value.code == "invalid_request_error"

    with pytest.raises(ResponsesBadRequest) as unknown:
        _parse_with_batch(
            _spawn_batch(),
            tool_choice={"type": "function", "name": "does_not_exist"},
        )
    assert unknown.value.code == "invalid_request_error"


def test_tool_choice_custom_and_default_precedence() -> None:
    custom_params = _parse_with_batch(
        _custom_batch(),
        tool_choice={"type": "custom", "name": "apply_patch"},
    )
    assert custom_params["tool_choice"] == {"type": "function", "function": {"name": CUSTOM_ALIAS}}

    default_and_nondefault = _batch([_namespace("collaboration", [_function("exec", "namespaced exec")])])
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [default_and_nondefault, "go"],
            "tools": [_function("exec", "default exec")],
            "tool_choice": {"type": "function", "name": "exec"},
        }
    )
    assert params["tool_choice"] == {"type": "function", "function": {"name": "exec"}}

    object_auto = _parse_with_batch(_spawn_batch(), tool_choice={"type": "auto"})
    assert object_auto["tool_choice"] == {"type": "auto"}


def test_legacy_flat_and_nested_tools_without_additional_tools_regression() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": "go",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "nested_exec",
                        "description": "Nested legacy shape",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {"type": "custom", "name": "apply_patch", "description": "Patch files"},
            ],
        }
    )

    assert [tool["function"]["name"] for tool in params["tools"]] == ["nested_exec", "apply_patch"]
    assert params["custom_tool_names"] == {"apply_patch"}
    assert params["tools"][1]["function"]["parameters"]["required"] == ["input"]


def test_top_level_namespace_declaration_uses_same_binding_rules() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": "go",
            "tools": [_namespace("collaboration", [_function("spawn_agent", "Spawn a worker")])],
        }
    )

    assert [tool["function"]["name"] for tool in params["tools"]] == [FUNCTION_ALIAS]
    assert params["tools"][0]["function"]["description"].startswith(
        f"[Call exactly as: {FUNCTION_ALIAS}. Logical tool: collaboration.spawn_agent.]"
    )


def test_functions_namespace_child_and_top_level_direct_exact_duplicate_dedupe() -> None:
    shared = _function("exec", "Run a command")
    batch = _batch([_namespace("functions", [dict(shared)])])
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [batch, "go"],
            "tools": [dict(shared)],
        }
    )

    assert len(params["_responses_tool_bindings"].bindings) == 1
    assert [tool["function"]["name"] for tool in params["tools"]] == ["exec"]


def test_historical_custom_call_rewrite_uses_exposed_custom_name() -> None:
    params = _parse_with_batch(
        _custom_batch(),
        input_items=[
            {
                "type": "custom_tool_call",
                "call_id": "call_patch_1",
                "name": "apply_patch",
                "namespace": "editor",
                "input": "patch text",
            },
            _custom_batch(),
            {"type": "message", "role": "user", "content": "continue"},
        ],
    )

    call = params["messages"][0]["tool_calls"][0]["function"]
    assert call["name"] == CUSTOM_ALIAS
    assert json.loads(call["arguments"]) == {"input": "patch text"}
    assert CUSTOM_ALIAS in params["custom_tool_names"]
