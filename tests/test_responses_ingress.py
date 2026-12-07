"""Unit tests for OpenAI Responses API ingress/egress (`responses_ingress.py`)."""

from __future__ import annotations

import json

import pytest

from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.core.images import validate_messages
from openai_compatible_bridge.responses_ingress import (
    ResponsesBadRequest,
    ResponsesStreamState,
    extract_custom_tool_input,
    new_response_id,
    openai_result_to_responses,
    parse_responses_chat_params,
)


def _parse_sse_frames(chunks: list[str]) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    raw = "".join(chunks)
    for block in raw.strip().split("\n\n"):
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


def test_parse_responses_instructions_developer_and_history_items() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:claude-sonnet-4-5",
            "instructions": "Base system prompt",
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "AGENTS.md rules"}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Refactor UserService"}],
                },
                {
                    "type": "reasoning",
                    "id": "rs_123",
                    "summary": [{"type": "summary_text", "text": "thinking..."}],
                    "encrypted_content": "enc_xyz",
                },
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_shell_1",
                    "name": "shell",
                    "arguments": '{"command":["ls"]}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_shell_1",
                    "output": "UserService.py\n",
                },
                {
                    "type": "message",
                    "role": "developer",
                    "content": "Mid-turn environment update",
                },
            ],
            "store": True,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "cache-1",
            "truncation": "auto",
        }
    )

    assert params["model"] == "jetbrains:claude-sonnet-4-5"
    messages = params["messages"]
    assert messages[0] == {
        "role": "system",
        "content": "Base system prompt",
    }
    assert messages[1] == {"role": "developer", "content": "AGENTS.md rules"}
    assert messages[2] == {"role": "user", "content": "Refactor UserService"}
    assert messages[3] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_shell_1",
                "type": "function",
                "function": {"name": "shell", "arguments": '{"command":["ls"]}'},
            }
        ],
        "thinking_blocks": [
            {
                "type": "reasoning_item",
                "id": "rs_123",
                "encrypted_content": "enc_xyz",
                "summary": [{"type": "summary_text", "text": "thinking..."}],
            }
        ],
    }
    assert messages[4] == {
        "role": "tool",
        "tool_call_id": "call_shell_1",
        "content": "UserService.py\n",
    }
    assert messages[5] == {"role": "developer", "content": "Mid-turn environment update"}


def test_parse_responses_replayed_assistant_status_is_ignored() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "done"}],
                },
                {"type": "message", "role": "user", "content": "next"},
            ],
        }
    )

    assert params["messages"] == [
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "next"},
    ]


def test_parse_responses_replayed_output_text_annotations_are_ignored() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "done", "annotations": []}
                    ],
                }
            ],
        }
    )

    assert params["messages"] == [{"role": "assistant", "content": "done"}]


def test_parse_responses_input_image_detail_and_file_id_are_dropped() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,YQ==",
                            "detail": "auto",
                            "file_id": "file-1",
                        }
                    ],
                }
            ],
        }
    )

    assert params["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}
            ],
        }
    ]
    validate_messages(params["messages"], "jetbrains", "openai_responses")


def test_parse_responses_flat_and_custom_tools_and_reverse_mapping() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:claude-sonnet-4-5",
            "input": "Fix the bug in app.py",
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "description": "Execute shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                },
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch to files",
                },
            ],
            "parallel_tool_calls": False,
            "reasoning": {"effort": "high"},
        }
    )

    assert params["reasoning_effort"] == "high"
    assert params["parallel_tool_calls"] is False
    assert params["custom_tool_names"] == {"apply_patch"}
    assert len(params["tools"]) == 2
    assert params["tools"][0] == {
        "type": "function",
        "function": {
            "name": "exec_command",
            "description": "Execute shell command",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    }
    assert params["tools"][1]["type"] == "function"
    assert params["tools"][1]["function"]["name"] == "apply_patch"
    assert params["tools"][1]["function"]["parameters"]["properties"]["input"]["type"] == "string"

    # Non-streaming response converts apply_patch back to custom_tool_call
    patch_text = "*** Begin Patch\n*** Update File: app.py\n@@\n-old\n+new\n*** End Patch"
    resp = openai_result_to_responses(
        {
            "text": "Applying patch now.",
            "tool_calls": [
                {
                    "id": "call_patch_1",
                    "type": "function",
                    "function": {
                        "name": "apply_patch",
                        "arguments": json.dumps({"input": patch_text}),
                    },
                },
                {
                    "id": "call_exec_1",
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        "arguments": '{"cmd":"pytest"}',
                    },
                },
            ],
            "finish_reason": "tool_calls",
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        },
        model="jetbrains:claude-sonnet-4-5",
        response_id=new_response_id(),
        custom_tool_names=params["custom_tool_names"],
    )

    assert resp["object"] == "response"
    assert resp["status"] == "completed"
    assert len(resp["output"]) == 3
    assert resp["output"][0]["type"] == "message"
    assert resp["output"][0]["content"][0]["text"] == "Applying patch now."
    assert resp["output"][1]["type"] == "custom_tool_call"
    assert resp["output"][1]["call_id"] == "call_patch_1"
    assert resp["output"][1]["name"] == "apply_patch"
    assert resp["output"][1]["input"] == patch_text
    assert resp["output"][2]["type"] == "function_call"
    assert resp["output"][2]["call_id"] == "call_exec_1"
    assert resp["output"][2]["name"] == "exec_command"
    assert resp["output"][2]["arguments"] == '{"cmd":"pytest"}'


def test_parse_responses_previous_response_id_and_custom_tool_output() -> None:
    cache = ConversationStateCache(maxsize=16, ttl_seconds=60)
    cache.save_response(
        "resp_prev_1",
        messages=[
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Patch app.py"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_patch_1",
                        "type": "function",
                        "function": {"name": "apply_patch", "arguments": '{"input":"patch"}'},
                    }
                ],
            },
        ],
        custom_tool_names={"apply_patch"},
    )

    params = parse_responses_chat_params(
        {
            "model": "jetbrains:claude-sonnet-4-5",
            "previous_response_id": "resp_prev_1",
            "instructions": "Sys",
            "input": [
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_patch_1",
                    "output": "Success. Updated 1 file.",
                }
            ],
        },
        state_cache=cache,
    )

    assert params["custom_tool_names"] == {"apply_patch"}
    assert len(params["messages"]) == 4
    assert params["messages"][0] == {"role": "system", "content": "Sys"}
    assert params["messages"][3] == {
        "role": "tool",
        "tool_call_id": "call_patch_1",
        "content": "Success. Updated 1 file.",
    }

    with pytest.raises(ResponsesBadRequest) as exc:
        parse_responses_chat_params(
            {
                "model": "jetbrains:claude-sonnet-4-5",
                "previous_response_id": "resp_missing",
                "input": "hello",
            },
            state_cache=cache,
        )
    assert exc.value.param == "previous_response_id"


def test_parse_responses_rejects_unmappable_reasoning_effort() -> None:
    with pytest.raises(ResponsesBadRequest) as exc:
        parse_responses_chat_params(
            {
                "model": "jetbrains:claude-sonnet-4-5",
                "input": "hello",
                "reasoning": {"effort": "ultracode"},
            }
        )
    assert exc.value.code == "unsupported_parameter"


def test_responses_stream_state_text_function_and_custom_tool_events() -> None:
    state = ResponsesStreamState(
        response_id="resp_stream_1",
        model="jetbrains:claude-sonnet-4-5",
        custom_tool_names={"apply_patch"},
    )
    chunks: list[str] = []
    chunks.extend(state.on_event({"delta_text": "Hello ", "finish_reason": None, "usage": None}))
    chunks.extend(state.on_event({"delta_text": "world!", "finish_reason": None, "usage": None}))
    chunks.extend(
        state.on_event(
            {
                "delta_text": "",
                "delta_tool_calls": [
                    {
                        "index": 0,
                        "id": "call_fn_1",
                        "function": {"name": "shell", "arguments": '{"cmd":'},
                    },
                    {
                        "index": 1,
                        "id": "call_patch_1",
                        "function": {"name": "apply_patch", "arguments": '{"input":"*** Begin Patch"}'},
                    },
                ],
                "finish_reason": None,
                "usage": None,
            }
        )
    )
    chunks.extend(
        state.on_event(
            {
                "delta_text": "",
                "delta_tool_calls": [
                    {
                        "index": 0,
                        "function": {"arguments": '"ls"}'},
                    }
                ],
                "finish_reason": "tool_calls",
                "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
            }
        )
    )
    chunks.extend(state.finalize())

    frames = _parse_sse_frames(chunks)
    event_names = [name for name, _ in frames]
    assert event_names[0] == "response.created"
    assert event_names[1] == "response.in_progress"
    assert "response.output_item.added" in event_names
    assert "response.content_part.added" in event_names
    assert "response.output_text.delta" in event_names
    assert "response.output_text.done" in event_names
    assert "response.function_call_arguments.delta" in event_names
    assert "response.function_call_arguments.done" in event_names
    assert "response.custom_tool_call_input.delta" in event_names
    assert "response.custom_tool_call_input.done" in event_names
    assert event_names[-1] == "response.completed"

    completed_payload = frames[-1][1]["response"]
    assert completed_payload["status"] == "completed"
    assert completed_payload["usage"] == {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25}
    assert len(completed_payload["output"]) == 3
    assert completed_payload["output"][0]["type"] == "message"
    assert completed_payload["output"][0]["content"][0]["text"] == "Hello world!"
    assert completed_payload["output"][1]["type"] == "function_call"
    assert completed_payload["output"][1]["arguments"] == '{"cmd":"ls"}'
    assert completed_payload["output"][2]["type"] == "custom_tool_call"
    assert completed_payload["output"][2]["input"] == "*** Begin Patch"

    history_msg = state.assistant_turn_message()
    assert history_msg["role"] == "assistant"
    assert history_msg["content"] == "Hello world!"
    assert len(history_msg["tool_calls"]) == 2


def test_reasoning_items_precede_message_in_responses_output() -> None:
    result = {
        "text": "the answer",
        "tool_calls": None,
        "finish_reason": "stop",
        "usage": {"input_tokens": 3, "output_tokens": 2},
        "reasoning_items": [
            {"id": "rs_1", "encrypted_content": "enc_1", "summary": []},
        ],
    }

    resp = openai_result_to_responses(result, model="jetbrains:gpt-6-astra")

    assert resp["output"][0]["type"] == "reasoning"
    assert resp["output"][0]["id"] == "rs_1"
    assert resp["output"][0]["encrypted_content"] == "enc_1"
    assert resp["output"][0]["summary"] == []
    assert resp["output"][1]["type"] == "message"
    assert resp["output"][1]["content"][0]["text"] == "the answer"


def test_stream_emits_reasoning_item_before_text() -> None:
    state = ResponsesStreamState(response_id="resp_r", model="jetbrains:gpt-6-astra")
    chunks = state.on_event(
        {
            "delta_text": "",
            "reasoning_items": [
                {"id": "rs_1", "encrypted_content": "enc_1", "summary": []}
            ],
            "finish_reason": None,
            "usage": None,
        }
    )
    chunks.extend(
        state.on_event({"delta_text": "hi", "finish_reason": None, "usage": None})
    )
    chunks.extend(state.finalize())

    frames = _parse_sse_frames(chunks)
    names = [name for name, _ in frames]
    added_index = names.index("response.output_item.added")
    done_index = names.index("response.output_item.done")
    assert frames[added_index][1]["item"]["type"] == "reasoning"
    assert frames[done_index][1]["item"]["encrypted_content"] == "enc_1"
    assert added_index < names.index("response.output_text.delta")

    completed = frames[-1][1]["response"]
    assert completed["output"][0]["type"] == "reasoning"
    assert completed["output"][1]["type"] == "message"

    history = state.assistant_turn_message()
    assert history["thinking_blocks"][0]["type"] == "reasoning_item"
    assert history["thinking_blocks"][0]["id"] == "rs_1"


def test_additional_tools_hoist_bare_names_descriptions_and_merge_with_tools() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {
                    "type": "additional_tools",
                    "tools": [
                        {
                            "name": "multi_agent",
                            "tools": [
                                {
                                    "type": "function",
                                    "name": "exec",
                                    "description": "Execute a command.",
                                    "parameters": {"type": "object", "properties": {}},
                                },
                                {
                                    "type": "function",
                                    "name": "spawn_agent",
                                    "description": "Spawn a worker.",
                                    "parameters": {"type": "object", "properties": {}},
                                },
                            ],
                        }
                    ],
                },
                {"type": "message", "role": "user", "content": "run the task"},
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "read_file",
                    "description": "Read a file.",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        }
    )

    names = [tool["function"]["name"] for tool in params["tools"]]
    assert names == ["read_file", "exec", "spawn_agent"]
    assert params["tools"][1]["function"]["description"] == (
        "[Tool name to call: exec] Execute a command. (Part of the multi_agent tool group.)"
    )
    assert params["tools"][2]["function"]["description"] == (
        "[Tool name to call: spawn_agent] Spawn a worker. (Part of the multi_agent tool group.)"
    )


def test_additional_tools_empty_namespace_omits_group_suffix() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {
                    "type": "additional_tools",
                    "tools": [
                        {
                            "name": "",
                            "tools": [
                                {"type": "function", "name": "exec", "description": "Run."}
                            ],
                        }
                    ],
                },
                "go",
            ],
        }
    )

    exec_tool = params["tools"][0]["function"]
    assert exec_tool["description"] == "[Tool name to call: exec] Run."


def test_additional_tools_invalid_entries_are_dropped_and_logged_without_pii(caplog) -> None:
    import logging

    with caplog.at_level(logging.WARNING, logger="openai_compatible_bridge.responses_ingress"):
        params = parse_responses_chat_params(
            {
                "model": "jetbrains:gpt-6.1-terra",
                "input": [
                    {
                        "type": "additional_tools",
                        "tools": [
                            "not-a-namespace",
                            {
                                "name": "tools_ns",
                                "tools": [
                                    "not-a-tool",
                                    {"type": "function", "name": "", "description": "empty secret"},
                                    {"type": "function", "name": "foo.bar", "description": "dotted secret"},
                                    {"type": "function", "name": "bad name", "description": "space secret"},
                                    {"type": "function", "name": "ns/tool", "description": "slash secret"},
                                    {"type": "function", "name": "exec", "description": "valid secret description"},
                                ],
                            },
                        ],
                    },
                    "go",
                ],
            }
        )

    assert [tool["function"]["name"] for tool in params["tools"]] == ["exec"]
    hoist_records = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("{") and "responses_additional_tools_hoisted" in record.getMessage()
    ]
    assert hoist_records
    payload = hoist_records[-1]
    assert payload["event"] == "responses_additional_tools_hoisted"
    assert payload["hoisted_count"] == 1
    assert payload["dropped_count"] == 6
    assert payload["namespaces"] == ["tools_ns"]
    assert payload["hoisted_tools"] == ["exec"]
    reasons = [entry["reason"] for entry in payload["dropped"]]
    assert reasons == ["invalid_namespace", "invalid_tool", "empty_name", "invalid_name", "invalid_name", "invalid_name"]
    assert "secret" not in caplog.text
    assert "foo.bar" not in caplog.text
    assert "bad name" not in caplog.text
    assert "ns/tool" not in caplog.text


def test_additional_tools_duplicate_names_are_deduplicated(caplog) -> None:
    import logging

    with caplog.at_level(logging.WARNING, logger="openai_compatible_bridge.responses_ingress"):
        params = parse_responses_chat_params(
            {
                "model": "jetbrains:gpt-6.1-terra",
                "input": [
                    {
                        "type": "additional_tools",
                        "tools": [
                            {"name": "one", "tools": [{"type": "function", "name": "exec", "description": "first"}]},
                            {"name": "two", "tools": [
                                {"type": "function", "name": "exec", "description": "duplicate"},
                                {"type": "function", "name": "read_file", "description": "top-level duplicate"},
                            ]},
                        ],
                    },
                    "go",
                ],
                "tools": [
                    {"type": "function", "name": "read_file", "description": "top-level", "parameters": {"type": "object", "properties": {}}},
                ],
            }
        )

    names = [tool["function"]["name"] for tool in params["tools"]]
    assert names == ["read_file", "exec"]
    assert params["tools"][1]["function"]["description"] == "[Tool name to call: exec] first (Part of the one tool group.)"
    dedup_records = [
        json.loads(record.getMessage())
        for record in caplog.records
        if "responses_additional_tools_deduplicated" in record.getMessage()
    ]
    assert dedup_records[-1]["dropped_count"] == 2
    assert dedup_records[-1]["dropped"] == [
        {"reason": "duplicate_name", "tool": "exec"},
        {"reason": "duplicate_name", "tool": "read_file"},
    ]


def test_additional_tools_duplicate_custom_shadowed_by_top_level_is_not_custom() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {
                    "type": "additional_tools",
                    "tools": [
                        {"name": "agent", "tools": [{"type": "custom", "name": "apply_patch", "description": "patch"}]}
                    ],
                },
                "go",
            ],
            "tools": [
                {"type": "function", "name": "apply_patch", "description": "ordinary function", "parameters": {"type": "object", "properties": {}}}
            ],
        }
    )

    assert [tool["function"]["name"] for tool in params["tools"]] == ["apply_patch"]
    assert "apply_patch" not in params["custom_tool_names"]


def test_additional_tools_custom_tools_are_tracked() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {
                    "type": "additional_tools",
                    "tools": [
                        {"name": "patching", "tools": [{"type": "custom", "name": "apply_patch", "description": "patch files"}]}
                    ],
                },
                "go",
            ],
        }
    )

    assert params["custom_tool_names"] == {"apply_patch"}
    assert params["tools"][0]["function"]["name"] == "apply_patch"
    assert params["tools"][0]["function"]["parameters"]["required"] == ["input"]
    assert params["tools"][0]["function"]["description"].startswith("[Tool name to call: apply_patch] ")


def test_message_item_id_is_allowed_on_user_assistant_and_developer_messages() -> None:
    params = parse_responses_chat_params(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "input": [
                {"type": "message", "id": "msg_dev", "role": "developer", "content": "rules"},
                {"type": "message", "id": "msg_user", "role": "user", "content": "hello"},
                {"type": "message", "id": "msg_assistant", "role": "assistant", "content": "hi"},
                {"type": "message", "role": "user", "content": "next"},
            ],
        }
    )

    assert params["messages"] == [
        {"role": "developer", "content": "rules"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "next"},
    ]


def test_late_reasoning_after_open_message_closes_message_without_output_index_collision() -> None:
    state = ResponsesStreamState(response_id="resp_late_reasoning", model="jetbrains:gpt-6.1-terra")
    chunks = state.on_event({"delta_text": "partial", "finish_reason": None, "usage": None})
    chunks.extend(
        state.on_event(
            {
                "delta_text": "",
                "reasoning_items": [{"id": "rs_late", "encrypted_content": "enc_late", "summary": []}],
                "finish_reason": None,
                "usage": None,
            }
        )
    )
    chunks.extend(state.finalize())

    frames = _parse_sse_frames(chunks)
    item_events = [
        payload for name, payload in frames
        if name in {"response.output_item.added", "response.output_item.done"}
    ]
    message_indexes = [event["output_index"] for event in item_events if event["item"]["type"] == "message"]
    reasoning_indexes = [event["output_index"] for event in item_events if event["item"]["type"] == "reasoning"]
    assert set(message_indexes) == {0}
    assert set(reasoning_indexes) == {1}
    reasoning_added = next(
        payload for name, payload in frames
        if name == "response.output_item.added" and payload["item"]["type"] == "reasoning"
    )
    assert reasoning_added["output_index"] == 1
    completed = frames[-1][1]["response"]
    assert [item["type"] for item in completed["output"]] == ["message", "reasoning"]
