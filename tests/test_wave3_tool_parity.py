"""Wave 3 gate: legacy tool parity through the thin LiteLLM adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.litellm_tool_parity import (
    build_tool_parity_chat_request,
    prepare_litellm_tool_parity_request,
    run_litellm_tool_parity_response,
    tool_parity_conversation_state,
)
from openai_compatible_bridge.responses_ingress import ResponsesBadRequest, parse_responses_chat_params
from test_wave0_spike_helpers import (
    gemini_generate_content_payload,
    make_async_client,
    openai_chat_completion_payload,
    run_async,
    sse_bytes,
)

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "wave3" / "tool-parity" / "golden-cases.json"
ANTHROPIC_MODEL = "claude-sonnet-4-6"
ANTHROPIC_BASE = "https://anthropic-proxy.test/anthropic"
COLLABORATION_SPAWN_ALIAS = "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v"
OPERATIONS_SPAWN_ALIAS = "nsf__operations__spawn_agent__eFRUUWRXBHjV"
EDITOR_PATCH_ALIAS = "nsc__editor__apply_patch__LHurvS9-GEW0"


def _fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text())


def _case(case_id: str) -> dict[str, Any]:
    return next(case for case in _fixture()["cases"] if case["id"] == case_id)


def _invalid_case(case_id: str) -> dict[str, Any]:
    return next(case for case in _fixture()["invalid_cases"] if case["id"] == case_id)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _event_type(event: Any) -> str:
    value = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
    return str(getattr(value, "value", value))


def _namespace_payload(*, custom: bool = False, both_same_bare: bool = False) -> dict[str, Any]:
    if custom:
        return {
            "model": "gpt-test",
            "input": "patch it",
            "tools": [
                {
                    "type": "namespace",
                    "name": "editor",
                    "description": "editor tools",
                    "tools": [{"type": "custom", "name": "apply_patch", "description": "Apply a patch"}],
                }
            ],
        }
    if both_same_bare:
        return _case("same-bare-name-across-namespaces")["payload"]
    return _case("namespace-function-tool-choice")["payload"]


async def _run_litellm_nonstream(payload: dict[str, Any], upstream_payload: dict[str, Any], captured: list[dict[str, Any]]) -> Any:
    def responder(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=upstream_payload)

    client = make_async_client(responder)
    try:
        return await run_litellm_tool_parity_response(
            payload,
            model=ANTHROPIC_MODEL,
            custom_llm_provider="anthropic",
            stream=False,
            api_key="placeholder-api-key",
            api_base=ANTHROPIC_BASE,
            client=client,
            num_retries=0,
        )
    finally:
        await client.close()


async def _run_litellm_stream(payload: dict[str, Any], upstream_sse: bytes) -> list[Any]:
    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=upstream_sse, headers={"content-type": "text/event-stream"})

    client = make_async_client(responder)
    try:
        stream = await run_litellm_tool_parity_response(
            payload,
            model=ANTHROPIC_MODEL,
            custom_llm_provider="anthropic",
            stream=True,
            api_key="placeholder-api-key",
            api_base=ANTHROPIC_BASE,
            client=client,
            num_retries=0,
        )
        return [event async for event in stream]
    finally:
        await client.close()


def _anthropic_tool_payload(*tool_uses: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "msg_tool",
        "type": "message",
        "role": "assistant",
        "model": ANTHROPIC_MODEL,
        "content": list(tool_uses),
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


def _tool_use(*, name: str, input_object: dict[str, Any], tool_id: str = "toolu_1") -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": input_object}


def _anthropic_tool_sse(*, name: str, partial_json_chunks: list[str], tool_id: str = "toolu_1") -> bytes:
    message = {
        "id": "msg_stream",
        "type": "message",
        "role": "assistant",
        "model": ANTHROPIC_MODEL,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
    chunks = [
        sse_bytes("message_start", {"message": message}),
        sse_bytes(
            "content_block_start",
            {"index": 0, "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}}},
        ),
    ]
    chunks.extend(
        sse_bytes("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": partial}})
        for partial in partial_json_chunks
    )
    chunks.extend(
        [
            sse_bytes("content_block_stop", {"index": 0}),
            sse_bytes(
                "message_delta",
                {"delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 2}},
            ),
            sse_bytes("message_stop", {}),
        ]
    )
    return b"".join(chunks)


def test_wave3_golden_fixture_covers_entry_gate_cases() -> None:
    fixture = _fixture()
    assert fixture["schema"] == "wave3-tool-parity-v1"
    case_ids = {case["id"] for case in fixture["cases"]}
    invalid_ids = {case["id"] for case in fixture["invalid_cases"]}
    assert {
        "namespace-function-tool-choice",
        "custom-tool-replay",
        "additional-tools-hoist",
        "same-bare-name-across-namespaces",
        "default-and-nondefault-namespace-pass",
        "legacy-message-serialization-fidelity",
    } <= case_ids
    assert {
        "ambiguous-bare-tool-choice",
        "same-logical-name-function-and-custom",
        "exposed-name-collision-is-rejected",
    } <= invalid_ids
    assert len(case_ids) == len(fixture["cases"])
    assert len(invalid_ids) == len(fixture["invalid_cases"])


@pytest.mark.parametrize(
    "case_id",
    [
        "namespace-function-tool-choice",
        "custom-tool-replay",
        "additional-tools-hoist",
        "same-bare-name-across-namespaces",
        "default-and-nondefault-namespace-pass",
        "legacy-message-serialization-fidelity",
    ],
)
def test_litellm_adapter_matches_golden_serialized_chat_request(case_id: str) -> None:
    case = _case(case_id)
    result = build_tool_parity_chat_request(case["payload"], custom_llm_provider="openai")

    assert result.chat_request == case["expected_chat_request"]
    assert _canonical_json(result.chat_request) == _canonical_json(case["expected_chat_request"])
    assert "custom_llm_provider" not in result.chat_request
    assert "api_key" not in result.chat_request
    assert "api_base" not in result.chat_request


@pytest.mark.parametrize(
    "case_id",
    [
        "namespace-function-tool-choice",
        "custom-tool-replay",
        "additional-tools-hoist",
        "same-bare-name-across-namespaces",
        "default-and-nondefault-namespace-pass",
        "legacy-message-serialization-fidelity",
    ],
)
def test_litellm_adapter_preserves_legacy_contract_fields_exactly(case_id: str) -> None:
    payload = _case(case_id)["payload"]
    legacy = parse_responses_chat_params(dict(payload))
    result = build_tool_parity_chat_request(payload, custom_llm_provider="openai")

    for key in (
        "messages",
        "max_tokens",
        "temperature",
        "top_p",
        "stop",
        "stream",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
        "reasoning_effort",
    ):
        if legacy[key] is None:
            assert key not in result.chat_request or key in {"stream"}
        else:
            assert result.chat_request[key] == legacy[key]


def _openai_wire_equivalent_expected(expected_chat_request: dict[str, Any]) -> dict[str, Any]:
    """Normalize only OpenAI SDK serializations that are semantically identical.

    The SDK omits ``stream=False`` and may omit nullable assistant ``content``
    when ``tool_calls`` is present.  Both omissions are defined no-ops for the
    chat-completions schema; every tool, message, and scalar payload field must
    otherwise be byte-equivalent after canonical JSON serialization.
    """
    expected = json.loads(_canonical_json(expected_chat_request))
    expected["model"] = "upstream-chat"
    if expected.get("stream") is False:
        expected.pop("stream")
    for message in expected.get("messages", []):
        if message.get("role") == "assistant" and message.get("tool_calls") and message.get("content") is None:
            message.pop("content", None)
    return expected


async def _capture_openai_wire(payload: dict[str, Any]) -> dict[str, Any]:
    captured: list[dict[str, Any]] = []

    def responder(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=openai_chat_completion_payload())

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(responder))
    openai_client = AsyncOpenAI(api_key="test-key", base_url="https://openai.test/v1", http_client=http_client)
    try:
        await run_litellm_tool_parity_response(
            payload,
            model="upstream-chat",
            custom_llm_provider="openai",
            client=openai_client,
            num_retries=0,
        )
    finally:
        await openai_client.close()
        await http_client.aclose()
    assert len(captured) == 1
    return captured[0]


@pytest.mark.parametrize(
    "case_id",
    [
        "namespace-function-tool-choice",
        "custom-tool-replay",
        "additional-tools-hoist",
        "same-bare-name-across-namespaces",
        "default-and-nondefault-namespace-pass",
        "legacy-message-serialization-fidelity",
    ],
)
def test_openai_wire_matches_golden_serialized_request(case_id: str) -> None:
    case = _case(case_id)
    captured = run_async(_capture_openai_wire(case["payload"]))

    assert captured == _openai_wire_equivalent_expected(case["expected_chat_request"])
    assert _canonical_json(captured) == _canonical_json(_openai_wire_equivalent_expected(case["expected_chat_request"]))
    if case_id == "additional-tools-hoist":
        assert len(captured["tools"]) == 1
        assert captured["tools"][0]["function"]["name"] == OPERATIONS_SPAWN_ALIAS
        assert captured["tools"][0]["function"]["name"] != "operations__spawn_agent"


def test_preflattened_alias_is_opaque_and_not_litellm_namespace_flattened() -> None:
    payload = _case("namespace-function-tool-choice")["payload"]
    prepared = prepare_litellm_tool_parity_request(payload)

    tools = prepared.responses_api_request["tools"]
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["name"] == COLLABORATION_SPAWN_ALIAS
    assert tools[0]["name"] != "collaboration__spawn_agent"
    assert "namespace" not in tools[0]
    assert prepared.responses_api_request["tool_choice"] == {
        "type": "function",
        "function": {"name": COLLABORATION_SPAWN_ALIAS},
    }


@pytest.mark.parametrize(
    "case_id",
    [
        "ambiguous-bare-tool-choice",
        "same-logical-name-function-and-custom",
        "exposed-name-collision-is-rejected",
    ],
)
def test_invalid_golden_cases_keep_legacy_error_semantics(case_id: str) -> None:
    case = _invalid_case(case_id)
    expected = case["expected_error"]
    with pytest.raises(ResponsesBadRequest) as excinfo:
        build_tool_parity_chat_request(case["payload"], custom_llm_provider="openai")

    exc = excinfo.value
    assert exc.param == expected["param"]
    assert exc.code == expected["code"]
    assert exc.message == expected["message"]
    assert expected["message_contains"] in exc.message


def test_legacy_message_normalization_wins_over_litellm_message_normalization() -> None:
    result = build_tool_parity_chat_request(
        _case("legacy-message-serialization-fidelity")["payload"],
        custom_llm_provider="openai",
    )
    messages = result.chat_request["messages"]

    assert messages[1] == {"role": "user", "content": "alphabeta"}
    assert messages[3] == {"role": "user", "content": ""}
    assert all(not isinstance(message.get("content"), list) for message in messages)


def test_anthropic_wire_receives_opaque_collision_safe_tool_name() -> None:
    captured: list[dict[str, Any]] = []
    upstream = _anthropic_tool_payload(
        _tool_use(name=COLLABORATION_SPAWN_ALIAS, input_object={"task": "x"}),
    )

    restored = run_async(_run_litellm_nonstream(_namespace_payload(), upstream, captured))

    assert captured[0]["tools"][0]["name"] == COLLABORATION_SPAWN_ALIAS
    assert captured[0]["tools"][0]["name"] != "collaboration__spawn_agent"
    assert captured[0]["tools"][0]["input_schema"]["type"] == "object"
    tool_item = restored.output[0]
    assert tool_item.type == "function_call"
    assert tool_item.name == "spawn_agent"
    assert tool_item.namespace == "collaboration"
    assert json.loads(tool_item.arguments) == {"task": "x"}
    assert restored.tools[0]["type"] == "namespace"
    assert restored.tools[0]["name"] == "collaboration"
    assert restored.tool_choice == _namespace_payload()["tool_choice"]


def test_nonstream_custom_tool_input_is_restored_from_wrapped_json_arguments() -> None:
    captured: list[dict[str, Any]] = []
    upstream = _anthropic_tool_payload(
        _tool_use(name=EDITOR_PATCH_ALIAS, input_object={"input": "*** Begin Patch\n*** End Patch"}),
    )

    restored = run_async(_run_litellm_nonstream(_namespace_payload(custom=True), upstream, captured))
    tool_item = restored.output[0]

    assert captured[0]["tools"][0]["name"] == EDITOR_PATCH_ALIAS
    assert tool_item.type == "custom_tool_call"
    assert tool_item.name == "apply_patch"
    assert tool_item.namespace == "editor"
    assert tool_item.input == "*** Begin Patch\n*** End Patch"
    assert not getattr(tool_item, "arguments", None)


def test_nonstream_custom_tool_accepts_litellm_content_spelling() -> None:
    captured: list[dict[str, Any]] = []
    upstream = _anthropic_tool_payload(
        _tool_use(name=EDITOR_PATCH_ALIAS, input_object={"content": "*** patch via content"}),
    )

    restored = run_async(_run_litellm_nonstream(_namespace_payload(custom=True), upstream, captured))
    tool_item = restored.output[0]

    assert tool_item.type == "custom_tool_call"
    assert tool_item.input == "*** patch via content"


def test_nonstream_same_bare_names_restore_to_distinct_namespaces() -> None:
    captured: list[dict[str, Any]] = []
    upstream = _anthropic_tool_payload(
        _tool_use(name=COLLABORATION_SPAWN_ALIAS, input_object={"task": "a"}, tool_id="toolu_collab"),
        _tool_use(name=OPERATIONS_SPAWN_ALIAS, input_object={"task": "b"}, tool_id="toolu_ops"),
    )

    restored = run_async(_run_litellm_nonstream(_namespace_payload(both_same_bare=True), upstream, captured))

    assert [(item.namespace, item.name) for item in restored.output] == [
        ("collaboration", "spawn_agent"),
        ("operations", "spawn_agent"),
    ]
    assert {captured[0]["tools"][0]["name"], captured[0]["tools"][1]["name"]} == {
        COLLABORATION_SPAWN_ALIAS,
        OPERATIONS_SPAWN_ALIAS,
    }


def test_streaming_function_tool_events_are_resequenced_and_restored() -> None:
    upstream_sse = _anthropic_tool_sse(
        name=COLLABORATION_SPAWN_ALIAS,
        partial_json_chunks=['{"task":', '"x"}'],
    )

    events = run_async(_run_litellm_stream(_namespace_payload(), upstream_sse))
    event_types = [_event_type(event) for event in events]

    assert event_types == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    added = events[2].item
    done = events[5].item
    assert added.type == "function_call"
    assert added.name == "spawn_agent"
    assert added.namespace == "collaboration"
    assert added.arguments == ""
    assert events[3].delta == '{"task":"x"}'
    assert events[4].arguments == '{"task":"x"}'
    assert done.name == "spawn_agent"
    assert done.namespace == "collaboration"
    assert done.arguments == '{"task":"x"}'
    terminal_item = events[-1].response.output[0]
    assert terminal_item.name == "spawn_agent"
    assert terminal_item.namespace == "collaboration"


def test_streaming_custom_tool_events_use_input_events_and_restore_namespace() -> None:
    upstream_sse = _anthropic_tool_sse(
        name=EDITOR_PATCH_ALIAS,
        partial_json_chunks=['{"input":"*** patch"}'],
        tool_id="toolu_custom",
    )

    events = run_async(_run_litellm_stream(_namespace_payload(custom=True), upstream_sse))
    event_types = [_event_type(event) for event in events]

    assert event_types == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.custom_tool_call_input.delta",
        "response.custom_tool_call_input.done",
        "response.output_item.done",
        "response.completed",
    ]
    added = events[2].item
    done = events[5].item
    assert added.type == "custom_tool_call"
    assert added.input == ""
    assert events[3].delta == "*** patch"
    assert events[4].input == "*** patch"
    assert done.type == "custom_tool_call"
    assert done.name == "apply_patch"
    assert done.namespace == "editor"
    assert done.input == "*** patch"
    terminal_item = events[-1].response.output[0]
    assert terminal_item.type == "custom_tool_call"
    assert terminal_item.name == "apply_patch"
    assert terminal_item.namespace == "editor"


def test_previous_response_and_google_signature_state_survive_exactly() -> None:
    cache = ConversationStateCache()
    google_part = {
        "functionCall": {"name": "lookup", "args": {}},
        "thoughtSignature": "signature-abc",
    }
    prior_messages = [
        {"role": "user", "content": "first question"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_google",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "_google_part": google_part,
                }
            ],
        },
    ]
    cache.save_response("resp_prev", messages=prior_messages, custom_tool_names=set())
    payload = {
        "model": "gpt-test",
        "previous_response_id": "resp_prev",
        "input": [{"type": "message", "role": "user", "content": "continue"}],
    }

    legacy = parse_responses_chat_params(payload, state_cache=cache)
    result = build_tool_parity_chat_request(payload, state_cache=cache, custom_llm_provider="openai")

    assert result.chat_request["messages"] == legacy["messages"]
    assert result.chat_request["messages"][:2] == prior_messages
    assert result.chat_request["messages"][1]["tool_calls"][0]["_google_part"] == google_part
    assert result.chat_request["messages"][-1] == {"role": "user", "content": "continue"}


def test_item_reference_state_survives_exactly() -> None:
    cache = ConversationStateCache()
    referenced_messages = [
        {"role": "user", "content": "referenced question"},
        {"role": "assistant", "content": "referenced answer"},
    ]
    cache.save_response("resp_ref", messages=referenced_messages, custom_tool_names=set())
    payload = {
        "model": "gpt-test",
        "input": [
            {"type": "item_reference", "id": "resp_ref"},
            {"type": "message", "role": "user", "content": "continue"},
        ],
    }

    legacy = parse_responses_chat_params(payload, state_cache=cache)
    result = build_tool_parity_chat_request(payload, state_cache=cache, custom_llm_provider="openai")

    assert result.chat_request["messages"] == legacy["messages"]
    assert result.chat_request["messages"][:2] == referenced_messages
    assert result.chat_request["messages"][-1] == {"role": "user", "content": "continue"}


def test_gemini_thought_signature_roundtrip_uses_clean_public_id_and_signed_wire() -> None:
    payload = {
        "model": "gpt-test",
        "input": "look it up",
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "Lookup",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    }
    signed_upstream = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {"name": "lookup", "args": {"x": 1}, "id": "native_call"},
                            "thoughtSignature": "signature-abc",
                        }
                    ],
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }
    first_captured: list[dict[str, Any]] = []

    async def first_call() -> Any:
        def responder(request: httpx.Request) -> httpx.Response:
            first_captured.append(json.loads(request.content.decode()))
            return httpx.Response(200, json=signed_upstream)

        client = make_async_client(responder)
        try:
            return await run_litellm_tool_parity_response(
                payload,
                model="gemini/gemini-3-pro",
                api_key="placeholder-google-key",
                api_base="https://google-proxy.test/google",
                client=client,
                num_retries=0,
            )
        finally:
            await client.close()

    first_response = run_async(first_call())
    public_item = first_response.output[0]
    assert public_item.call_id == "native_call"
    assert "__thought__" not in public_item.call_id
    assert "__thought__" not in public_item.id
    assert getattr(public_item, "provider_specific_fields", None) is None

    state = tool_parity_conversation_state(first_response)
    assert state["tool_calls"][0]["id"] == "native_call"
    assert state["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "signature-abc"}}
    assert state["google_call_parts"]["native_call"]["thoughtSignature"] == "signature-abc"
    assert state["google_call_parts"]["native_call"]["functionCall"]["id"] == "native_call"

    cache = ConversationStateCache()
    cache.save_response(
        "resp_signed",
        messages=[
            {"role": "user", "content": "look it up"},
            {"role": "assistant", "content": None, "tool_calls": state["tool_calls"]},
        ],
        custom_tool_names=set(),
    )
    for call_id, part in state["google_call_parts"].items():
        cache.save_google_call_part(call_id, part)
    continuation_payload = {
        "model": "gpt-test",
        "previous_response_id": "resp_signed",
        "input": [
            {"type": "function_call_output", "call_id": "native_call", "output": "done"},
            {"type": "message", "role": "user", "content": "continue"},
        ],
    }
    second_captured: list[dict[str, Any]] = []

    async def second_call() -> Any:
        def responder(request: httpx.Request) -> httpx.Response:
            second_captured.append(json.loads(request.content.decode()))
            return httpx.Response(200, json=gemini_generate_content_payload())

        client = make_async_client(responder)
        try:
            return await run_litellm_tool_parity_response(
                continuation_payload,
                state_cache=cache,
                model="gemini/gemini-3-pro",
                api_key="placeholder-google-key",
                api_base="https://google-proxy.test/google",
                client=client,
                num_retries=0,
            )
        finally:
            await client.close()

    run_async(second_call())
    contents = second_captured[0]["contents"]
    model_parts = next(content["parts"] for content in contents if content.get("role") == "model")
    function_part = next(part for part in model_parts if "function_call" in part or "functionCall" in part)
    function_call = function_part.get("function_call") or function_part.get("functionCall")
    assert function_part["thoughtSignature"] == "signature-abc"
    assert function_call["id"] == "native_call"
    response_parts = [part for content in contents if content.get("role") == "user" for part in content["parts"]]
    function_response_part = next(part for part in response_parts if "function_response" in part or "functionResponse" in part)
    function_response = function_response_part.get("function_response") or function_response_part.get("functionResponse")
    assert function_response["id"] == "native_call"
