"""FastAPI boundary tests for namespace flattening round-trips."""

from __future__ import annotations

import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from openai_compatible_bridge.main import _responses_generate_kwargs, create_app
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient
from openai_compatible_bridge.responses_ingress import parse_responses_chat_params

FUNCTION_ALIAS = "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v"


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


def _mocked_jetbrains(handler):
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return jb


def _namespace_batch() -> dict:
    return {
        "type": "additional_tools",
        "id": "static-tools-1",
        "role": "developer",
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "description": "Collaboration tools",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "description": "Spawn a worker",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            }
        ],
    }


def _payload(**extra) -> dict:
    return {
        "model": "jetbrains:gpt-6.1-terra",
        "input": [_namespace_batch(), {"type": "message", "role": "user", "content": "delegate the task"}],
        **extra,
    }


def _sse_data(payload: dict) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _sse_frames(raw_sse: str) -> list[dict]:
    return [json.loads(line[5:].strip()) for line in raw_sse.splitlines() if line.startswith("data:")]


def test_route_provider_boundary_uses_flat_exact_alias_and_restores_namespace() -> None:
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        captured_bodies.append(json.loads(request.content.decode()))
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_spawn_1",
                        "name": FUNCTION_ALIAS,
                        "arguments": '{"task":"inspect"}',
                    }
                ],
                "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
            },
        )

    jb = _mocked_jetbrains(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json=_payload())
        assert response.status_code == 200, response.text
    finally:
        asyncio.run(jb.close())

    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    assert [tool["name"] for tool in body["tools"]] == [FUNCTION_ALIAS]
    assert all(tool["type"] == "function" for tool in body["tools"])
    assert not any(tool.get("type") == "namespace" for tool in body["tools"])
    assert "_responses_tool_bindings" not in json.dumps(body)

    item = response.json()["output"][0]
    assert item["type"] == "function_call"
    assert item["name"] == "spawn_agent"
    assert item["namespace"] == "collaboration"
    assert item["arguments"] == '{"task":"inspect"}'


def test_responses_generate_kwargs_do_not_leak_private_bindings() -> None:
    params = parse_responses_chat_params(_payload())
    kwargs = _responses_generate_kwargs(
        params=params,
        provider_model="gpt-6.1-terra",
        resolved_config={"provider": "jetbrains"},
        provider="jetbrains",
    )

    assert "_responses_tool_bindings" in params
    assert "_responses_tool_bindings" not in kwargs
    assert kwargs["tools"][0]["function"]["name"] == FUNCTION_ALIAS


def test_stream_route_restores_same_namespace_in_added_done_and_completed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        upstream = "".join(
            [
                _sse_data({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": "fc_upstream_1",
                        "type": "function_call",
                        "call_id": "call_spawn_1",
                        "name": FUNCTION_ALIAS,
                    },
                }),
                _sse_data({
                    "type": "response.function_call_arguments.delta",
                    "output_index": 0,
                    "item_id": "fc_upstream_1",
                    "delta": '{"task":"inspect"}',
                }),
                _sse_data({
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
                    },
                }),
            ]
        )
        return httpx.Response(200, text=upstream, headers={"content-type": "text/event-stream"})

    jb = _mocked_jetbrains(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json=_payload(stream=True)) as response:
                assert response.status_code == 200, response.read().decode()
                raw_sse = response.read().decode()
    finally:
        asyncio.run(jb.close())

    frames = _sse_frames(raw_sse)
    added = [frame["item"] for frame in frames if frame.get("type") == "response.output_item.added" and frame.get("item", {}).get("type") == "function_call"]
    done = [frame["item"] for frame in frames if frame.get("type") == "response.output_item.done" and frame.get("item", {}).get("type") == "function_call"]
    completed_response = next(frame["response"] for frame in frames if frame.get("type") == "response.completed")
    completed = [item for item in completed_response["output"] if item.get("type") == "function_call"]

    def projection(items):
        return [(item["type"], item["name"], item.get("namespace")) for item in items]

    assert projection(added) == projection(done) == projection(completed) == [
        ("function_call", "spawn_agent", "collaboration")
    ]


def test_direct_tool_search_returns_400_before_provider_call() -> None:
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={"output": []})

    payload = _payload()
    batch = payload["input"][0]
    batch["tools"].append({"type": "tool_search"})

    jb = _mocked_jetbrains(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json=payload)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "unsupported_parameter"
    finally:
        asyncio.run(jb.close())

    assert captured_bodies == []
