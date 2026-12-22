"""End-to-end FastAPI route tests for POST /v1/responses (Codex -> Claude / Gemini / GPT)."""

from __future__ import annotations

import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient


class _FakeProvider:
    async def close(self) -> None:
        pass


def _make_app(jetbrains_client: JetBrainsChatClient):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jetbrains_client,
        cost_accounting_factory=lambda: None,
    )


def test_codex_to_claude_non_stream_and_sse_stream() -> None:
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        assert request.headers["x-llm-model"] == "anthropic"
        body = json.loads(request.content.decode())
        captured_bodies.append(body)
        if body.get("stream"):
            sse = (
                'data: {"type":"message_start","message":{"usage":{"input_tokens":11}}}\n\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Refactored "}}\n\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"UserService."}}\n\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}\n\n'
                'data: {"type":"message_stop"}\n\n'
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Refactored UserService."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 11, "output_tokens": 7},
            },
        )

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = _make_app(jb)

    try:
        with TestClient(app) as client:
            # Non-streaming
            res = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-5-6",
                    "instructions": "You are Codex.",
                    "input": "Analyze UserService.",
                    "reasoning": {"effort": "high"},
                    "max_output_tokens": 2048,
                },
            )
            assert res.status_code == 200, res.text
            data = res.json()
            assert data["object"] == "response"
            assert data["status"] == "completed"
            assert data["output_text"] == "Refactored UserService."
            assert data["output"][0]["type"] == "message"
            assert data["output"][0]["content"][0]["text"] == "Refactored UserService."
            assert data["usage"] == {
                "input_tokens": 11,
                "output_tokens": 7,
                "total_tokens": 18,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            }

            # Verify upstream Anthropic request passes effort through without budget/max_tokens rewrite
            assert captured_bodies[0]["system"] == "You are Codex."
            assert captured_bodies[0]["output_config"] == {"effort": "high"}
            assert captured_bodies[0]["thinking"] == {
                "type": "adaptive",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            }
            assert captured_bodies[0]["max_tokens"] == 2048

            # SSE streaming
            with client.stream(
                "POST",
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-4-5",
                    "instructions": "You are Codex.",
                    "input": "Analyze UserService.",
                    "stream": True,
                },
            ) as stream_res:
                assert stream_res.status_code == 200
                raw_sse = stream_res.read().decode()

            events = [
                line[len("event:") :].strip()
                for line in raw_sse.splitlines()
                if line.startswith("event:")
            ]
            assert events[0] == "response.created"
            assert events[1] == "response.in_progress"
            assert "response.output_item.added" in events
            assert "response.content_part.added" in events
            assert "response.output_text.delta" in events
            assert "response.output_text.done" in events
            assert "response.output_item.done" in events
            assert events[-1] == "response.completed"
    finally:
        asyncio.run(jb.close())


def test_responses_route_nonstream_echoes_sdk_contract_tool_fields() -> None:
    from openai.types.responses import Response

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "tool contract ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            },
        )

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = _make_app(jb)
    tools = [{
        "type": "function",
        "name": "lookup",
        "description": "Look up a value.",
        "parameters": {"type": "object", "properties": {}},
    }]

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-4-5",
                    "input": "hello",
                    "tools": tools,
                    "tool_choice": {"type": "function", "name": "lookup"},
                },
            )
        assert response.status_code == 200, response.text
        data = response.json()
        validated = Response.model_validate(data)
        assert validated.parallel_tool_calls is True
        assert validated.tool_choice.type == "function"
        assert validated.tool_choice.name == "lookup"
        assert len(validated.tools) == 1
        assert validated.tools[0].name == "lookup"
        assert validated.usage.input_tokens_details.cached_tokens == 0
        assert validated.usage.output_tokens_details.reasoning_tokens == 0
    finally:
        asyncio.run(jb.close())


def test_codex_to_claude_apply_patch_custom_tool_and_previous_response_id() -> None:
    captured_bodies: list[dict] = []
    patch_payload = "*** Begin Patch\n*** Update File: src/user.py\n@@\n-pass\n+return True\n*** End Patch"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured_bodies.append(body)
        if len(captured_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call_patch_01",
                            "name": "apply_patch",
                            "input": {"input": patch_payload},
                        }
                    ],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 20, "output_tokens": 15},
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Patch applied and verified."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 35, "output_tokens": 10},
            },
        )

    state_cache = ConversationStateCache(maxsize=32, ttl_seconds=300)
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token", state_cache=state_cache)
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = _make_app(jb)

    try:
        with TestClient(app) as client:
            app.state.conversation_state = state_cache
            # Turn 1: Codex sends freeform custom tool `apply_patch` + consecutive developer/user items
            turn1 = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-4-5",
                    "instructions": "System instructions",
                    "input": [
                        {"type": "message", "role": "developer", "content": "AGENTS.md context"},
                        {"type": "message", "role": "user", "content": "Fix src/user.py"},
                        {"type": "message", "role": "developer", "content": "Permissions: workspace-write"},
                    ],
                    "tools": [
                        {"type": "custom", "name": "apply_patch", "description": "Patch files"},
                    ],
                },
            )
            assert turn1.status_code == 400
            error = turn1.json()["error"]
            assert error["type"] == error["code"] == "invalid_request_error"
            assert error["param"] == "messages[1].role"
            assert "developer" in error["message"]
            assert "anthropic_messages" in error["message"]
            assert not captured_bodies
            retry = json.loads(turn1.request.content)
            retry["input"] = [item for item in retry["input"] if item.get("role") != "developer"]
            turn1 = client.post("/v1/responses", json=retry)
            assert turn1.status_code == 200, turn1.text
            t1_data = turn1.json()
            resp_id_1 = t1_data["id"]
            assert t1_data["output"][0] == {
                "id": t1_data["output"][0]["id"],
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": "call_patch_01",
                "name": "apply_patch",
                "input": patch_payload,
            }

            # Verify the representable retry still maps tools (parallel_tool_calls unsupported -> 400).
            assert len(captured_bodies[0]["messages"]) == 1
            assert captured_bodies[0]["messages"][0]["role"] == "user"
            assert "Fix src/user.py" in captured_bodies[0]["messages"][0]["content"]
            assert captured_bodies[0]["tools"][0]["name"] == "apply_patch"
            assert "tool_choice" not in captured_bodies[0]

            # parallel_tool_calls on Anthropic protocol is rejected, not mapped.
            parallel_rejected = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-4-5",
                    "input": "hi",
                    "tools": [{"type": "custom", "name": "apply_patch", "description": "Patch files"}],
                    "parallel_tool_calls": False,
                },
            )
            assert parallel_rejected.status_code == 400, parallel_rejected.text
            assert parallel_rejected.json()["error"]["code"] == "unsupported_parameter"

            # Turn 2: Codex continues using previous_response_id and custom_tool_call_output
            turn2 = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-4-5",
                    "previous_response_id": resp_id_1,
                    "input": [
                        {
                            "type": "custom_tool_call_output",
                            "call_id": "call_patch_01",
                            "output": "Success. Updated the following files:\nM src/user.py",
                        }
                    ],
                },
            )
            assert turn2.status_code == 200, turn2.text
            t2_data = turn2.json()
            assert t2_data["output_text"] == "Patch applied and verified."
            # Upstream Turn 2 should have 3 messages: user -> assistant (tool_use) -> user (tool_result)
            assert len(captured_bodies[1]["messages"]) == 3
            assert captured_bodies[1]["messages"][1]["role"] == "assistant"
            assert captured_bodies[1]["messages"][1]["content"][0]["type"] == "tool_use"
            assert captured_bodies[1]["messages"][2]["role"] == "user"
            assert captured_bodies[1]["messages"][2]["content"][0]["type"] == "tool_result"
            assert captured_bodies[1]["messages"][2]["content"][0]["tool_use_id"] == "call_patch_01"

            # Expired/unknown previous_response_id returns HTTP 400
            bad_prev = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-4-5",
                    "previous_response_id": "resp_does_not_exist",
                    "input": "continue",
                },
            )
            assert bad_prev.status_code == 400
            assert bad_prev.json()["error"]["param"] == "previous_response_id"

            # Unmappable reasoning effort returns HTTP 400
            bad_effort = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:claude-sonnet-4-5",
                    "input": "hi",
                    "reasoning": {"effort": "ultracode"},
                },
            )
            assert bad_effort.status_code == 400
            assert bad_effort.json()["error"]["code"] == "unsupported_parameter"
    finally:
        asyncio.run(jb.close())


def _mocked_jetbrains(handler):
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return jb


def _sse_data(payload: dict) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def test_responses_stream_upstream_http_400_is_json_error_not_sse() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"message": "maximum context length exceeded", "code": "context_length_exceeded"}},
        )

    jb = _mocked_jetbrains(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={"model": "jetbrains:gpt-6.1-terra", "input": "hello", "stream": True},
            )
        assert response.status_code == 400
        assert response.headers["content-type"].startswith("application/json")
        error = response.json()["error"]
        assert error["message"] == "maximum context length exceeded"
        assert error["code"] == "context_length_exceeded"
        assert error["type"] == "invalid_request_error"
    finally:
        asyncio.run(jb.close())


def test_responses_oauth_refresh_failure_is_401_for_stream_and_non_stream() -> None:
    class FailingStore:
        async def access_token(self):
            from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError

            raise JetBrainsOAuthError("OAuth 갱신이 실패했습니다.")

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="")
    jb.oauth_store = FailingStore()
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            for stream in (True, False):
                response = client.post(
                    "/v1/responses",
                    json={"model": "jetbrains:gpt-6.1-terra", "input": "hello", "stream": stream},
                )
                assert response.status_code == 401
                error = response.json()["error"]
                assert error["type"] == "authentication_error"
                assert error["code"] == "provider_auth_error"
                assert "Re-authenticate with: interop auth login --output <oauth-file> --replace" in error["message"]
    finally:
        asyncio.run(jb.close())


def test_responses_multi_turn_stream_tool_output_and_reasoning_replay() -> None:
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured_bodies.append(body)
        if len(captured_bodies) == 1:
            upstream = "".join([
                _sse_data({"type": "response.output_item.done", "output_index": 0, "item": {
                    "id": "rs_turn1", "type": "reasoning", "status": "completed", "summary": [],
                    "encrypted_content": "encrypted-turn-1",
                }}),
                _sse_data({"type": "response.output_item.added", "output_index": 1, "item": {
                    "id": "fc_item_1", "type": "function_call", "call_id": "call_exec_1", "name": "exec",
                }}),
                _sse_data({"type": "response.function_call_arguments.delta", "output_index": 1,
                           "item_id": "fc_item_1", "delta": "{\"cmd\":\"pytest\"}"}),
                _sse_data({"type": "response.completed", "response": {
                    "status": "completed",
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                }}),
            ])
            return httpx.Response(200, text=upstream, headers={"content-type": "text/event-stream"})
        upstream = "".join([
            _sse_data({"type": "response.output_item.done", "output_index": 0, "item": {
                "id": "rs_turn2", "type": "reasoning", "status": "completed", "summary": [],
                "encrypted_content": "encrypted-turn-2",
            }}),
            _sse_data({"type": "response.output_text.delta", "delta": "Tests passed."}),
            _sse_data({"type": "response.completed", "response": {
                "status": "completed",
                "usage": {"input_tokens": 18, "output_tokens": 7, "total_tokens": 25},
            }}),
        ])
        return httpx.Response(200, text=upstream, headers={"content-type": "text/event-stream"})

    state_cache = ConversationStateCache(maxsize=32, ttl_seconds=300)
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token", state_cache=state_cache)
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            app.state.conversation_state = state_cache
            with client.stream(
                "POST",
                "/v1/responses",
                json={"model": "jetbrains:gpt-6.1-terra", "input": "run tests", "stream": True},
            ) as first:
                assert first.status_code == 200
                first_sse = first.read().decode()
            first_frames = [json.loads(line[5:].strip()) for line in first_sse.splitlines() if line.startswith("data:")]
            completed = next(frame["response"] for frame in first_frames if frame.get("type") == "response.completed")
            assert any(item.get("type") == "function_call" and item.get("name") == "exec" for item in completed["output"])
            assert any(item.get("type") == "reasoning" and item.get("encrypted_content") == "encrypted-turn-1" for item in completed["output"])

            with client.stream(
                "POST",
                "/v1/responses",
                json={
                    "model": "jetbrains:gpt-6.1-terra",
                    "previous_response_id": completed["id"],
                    "input": [
                        {"type": "function_call_output", "call_id": "call_exec_1", "output": "all green"},
                        {"type": "message", "role": "user", "content": "report the result"},
                    ],
                    "stream": True,
                },
            ) as second:
                assert second.status_code == 200
                second_sse = second.read().decode()
    finally:
        asyncio.run(jb.close())

    assert len(captured_bodies) == 2
    replayed = captured_bodies[1]["input"]
    assert any(
        item.get("type") == "reasoning"
        and item.get("id") == "rs_turn1"
        and item.get("encrypted_content") == "encrypted-turn-1"
        for item in replayed
    )
    assert any(
        item.get("type") == "function_call"
        and item.get("call_id") == "call_exec_1"
        and item.get("name") == "exec"
        for item in replayed
    )
    assert any(
        item.get("type") == "function_call_output"
        and item.get("call_id") == "call_exec_1"
        and item.get("output") == "all green"
        for item in replayed
    )
    second_frames = [json.loads(line[5:].strip()) for line in second_sse.splitlines() if line.startswith("data:")]
    second_completed = next(frame["response"] for frame in second_frames if frame.get("type") == "response.completed")
    message_item = next(item for item in second_completed["output"] if item.get("type") == "message")
    assert message_item["content"][0]["text"] == "Tests passed."
    assert any(item.get("type") == "reasoning" and item.get("encrypted_content") == "encrypted-turn-2" for item in second_completed["output"])


def test_responses_base64_input_image_is_forwarded_to_grazie() -> None:
    captured_bodies: list[dict] = []
    image_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "image received"}]}],
            "usage": {"input_tokens": 20, "output_tokens": 3, "total_tokens": 23},
        })

    jb = _mocked_jetbrains(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:gpt-6.1-terra",
                    "input": [{
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "describe this"},
                            {"type": "input_image", "image_url": image_url},
                        ],
                    }],
                },
            )
        assert response.status_code == 200, response.text
    finally:
        asyncio.run(jb.close())

    content = captured_bodies[0]["input"][0]["content"]
    assert {"type": "input_image", "image_url": image_url} in content
