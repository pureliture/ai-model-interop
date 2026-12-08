"""Wave 0 Spike E: Responses tool/namespace/custom-tool parity in LiteLLM 1.111.1."""

import json

import httpx
import pytest
from litellm.responses.additional_tools import hoist_additional_tools
from litellm.responses.litellm_completion_transformation.handler import LiteLLMCompletionTransformationHandler
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig

from openai_compatible_bridge.core.tool_bindings import stable_exposed_name
from test_wave0_spike_helpers import make_async_client, run_async

NAMESPACE_TOOLS = [
    {
        "type": "namespace",
        "name": "collaboration",
        "description": "multi-agent tools",
        "tools": [
            {
                "type": "function",
                "name": "spawn_agent",
                "description": "spawn",
                "parameters": {"type": "object", "properties": {"task": {"type": "string"}}},
            }
        ],
    },
    {"type": "custom", "name": "apply_patch", "description": "Patch files"},
]


def _hoisted_input_and_tools(drop_params=True):
    request_input = [
        {"type": "message", "role": "user", "content": "hello"},
        {
            "type": "additional_tools",
            "tools": [
                {
                    "type": "function",
                    "name": "extra_tool",
                    "description": "extra",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        },
    ]
    hoisted = hoist_additional_tools(request_input, NAMESPACE_TOOLS, drop_params=drop_params)
    return hoisted.input, list(hoisted.tools), hoisted


def test_additional_tools_are_hoisted_and_namespace_tools_are_flattened_for_chat():
    request_input, tools, hoisted = _hoisted_input_and_tools()
    assert [item["type"] for item in request_input] == ["message"]
    assert [tool["name"] for tool in hoisted.hoisted] == ["extra_tool"]

    transformed = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        "upstream-chat",
        request_input,
        {"tools": tools},
        custom_llm_provider="openai",
        stream=False,
    )

    names = [tool["function"]["name"] for tool in transformed["tools"]]
    assert names == ["collaboration__spawn_agent", "apply_patch", "extra_tool"]
    custom_schema = transformed["tools"][1]["function"]["parameters"]
    assert custom_schema["required"] == ["content"]
    assert custom_schema["properties"]["content"]["type"] == "string"
    assert names[0] != stable_exposed_name("function", "collaboration", "spawn_agent")


def test_tool_choice_namespace_is_not_flattened_to_the_upstream_tool_name_pinned_gap():
    transformed = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        "upstream-chat",
        [{"type": "message", "role": "user", "content": "hello"}],
        {
            "tools": NAMESPACE_TOOLS,
            "tool_choice": {"type": "function", "name": "spawn_agent", "namespace": "collaboration"},
        },
        custom_llm_provider="openai",
        stream=False,
    )

    assert transformed["tools"][0]["function"]["name"] == "collaboration__spawn_agent"
    assert transformed["tool_choice"] == {"type": "function", "function": {"name": "spawn_agent"}}


def test_response_items_restore_namespace_and_custom_apply_patch_content_to_input():
    tools = NAMESPACE_TOOLS
    request = {"tools": tools, "parallel_tool_calls": True}
    chat_response = {
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "created": 1,
        "model": "upstream-chat",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_ns",
                            "type": "function",
                            "function": {"name": "collaboration__spawn_agent", "arguments": json.dumps({"task": "x"})},
                        },
                        {
                            "id": "call_patch",
                            "type": "function",
                            "function": {
                                "name": "apply_patch",
                                "arguments": json.dumps({"content": "*** Begin Patch\n*** End Patch"}),
                            },
                        },
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }

    response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        "hello", request, chat_response
    )

    namespace_call, patch_call = response.output
    assert namespace_call.type == "function_call"
    assert namespace_call.name == "spawn_agent"
    assert namespace_call.namespace == "collaboration"
    assert namespace_call.arguments == json.dumps({"task": "x"})
    assert patch_call.type == "custom_tool_call"
    assert patch_call.name == "apply_patch"
    assert patch_call.input == "*** Begin Patch\n*** End Patch"
    assert not hasattr(patch_call, "arguments")


def test_same_bare_name_across_namespaces_restores_by_qualified_upstream_name():
    tools = [
        {
            "type": "namespace",
            "name": namespace,
            "description": namespace,
            "tools": [
                {
                    "type": "function",
                    "name": "lookup",
                    "description": namespace,
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        }
        for namespace in ("alpha", "beta")
    ]
    chat_response = {
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "created": 1,
        "model": "upstream-chat",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_beta",
                            "type": "function",
                            "function": {"name": "beta__lookup", "arguments": "{}"},
                        }
                    ],
                },
            }
        ],
    }

    response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        "hello", {"tools": tools}, chat_response
    )

    assert response.output[0].name == "lookup"
    assert response.output[0].namespace == "beta"


def test_streaming_bridge_restores_namespace_and_emits_canonical_tool_event_sequence():
    def sse(event_type: str, payload: dict) -> bytes:
        return f"event: {event_type}\ndata: {json.dumps({'type': event_type, **payload}, separators=(',', ':'))}\n\n".encode()

    message = {
        "id": "msg_stream",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
    upstream_sse = b"".join(
        [
            sse("message_start", {"message": message}),
            sse(
                "content_block_start",
                {
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_stream",
                        "name": "collaboration__spawn_agent",
                        "input": {},
                    },
                },
            ),
            sse("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"task":'}}),
            sse("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": '"x"}'}}),
            sse("content_block_stop", {"index": 0}),
            sse(
                "message_delta",
                {"delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 2}},
            ),
            sse("message_stop", {}),
        ]
    )
    captured: list[dict] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode()))
            return httpx.Response(200, content=upstream_sse, headers={"content-type": "text/event-stream"})

        client = make_async_client(responder)
        try:
            pending = LiteLLMCompletionTransformationHandler().response_api_handler(
                model="claude-sonnet-4-6",
                input="hello",
                responses_api_request={"tools": NAMESPACE_TOOLS[:1], "tool_choice": "auto"},
                custom_llm_provider="anthropic",
                stream=True,
                _is_async=True,
                api_key="placeholder-api-key",
                api_base="https://anthropic-proxy.test/anthropic",
                client=client,
                num_retries=0,
            )
            stream = await pending
            return [event async for event in stream]
        finally:
            await client.close()

    events = run_async(scenario())
    event_types = [event.type.value for event in events]
    assert event_types == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    added_item = events[2].item
    done_item = events[6].item
    assert added_item.name == "spawn_agent"
    assert added_item.namespace == "collaboration"
    assert done_item.name == "spawn_agent"
    assert done_item.namespace == "collaboration"
    assert events[5].arguments == '{"task":"x"}'
    assert captured[0]["tools"][0]["name"] == "collaboration__spawn_agent"
