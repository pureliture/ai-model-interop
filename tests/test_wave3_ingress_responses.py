"""Wave 3 endpoint tests for non-native Responses ingress through LiteLLM."""

from __future__ import annotations

import json

import google.auth
import httpx
import pytest
from fastapi.testclient import TestClient

import openai_compatible_bridge.providers.vertex as vertex_mod
from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting, NormalizedUsage
from openai_compatible_bridge.core.features import (
    litellm_bridge_messages_enabled,
    litellm_bridge_responses_enabled,
)
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.openai_compatible import OpenAICompatibleChatClient
from openai_compatible_bridge.providers.vertex import VertexChatClient

COLLABORATION_SPAWN_ALIAS = "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v"


class _FakeProvider:
    async def close(self) -> None:
        pass


class _RecordingAccounting(DisabledCostAccounting):
    def __init__(self) -> None:
        self.records: list[NormalizedUsage | None] = []

    async def before_attempt(self, provider: str):
        return object()

    def record_attempt(self, reservation, usage) -> None:
        self.records.append(usage)


class _FakeAdcCredentials:
    token = "wave3-adc-token"
    expired = False
    valid = True

    def refresh(self, request) -> None:
        return None


def _make_vertex_client(handler) -> VertexChatClient:
    client = VertexChatClient()
    transport = httpx.MockTransport(handler)
    client.http = httpx.AsyncClient(transport=transport)
    client.litellm_transport = transport
    return client


def _register_openai_alias(monkeypatch) -> None:
    monkeypatch.setitem(
        vertex_mod.MODEL_REGISTRY,
        "wave3:openai",
        {
            "provider": "openai_compatible",
            "kind": "chat",
            "provider_model": "glm-5.3",
            "base_url": "https://go.test/v1/",
            "api_key": "secret-key",
        },
    )


def _register_vertex_alias(monkeypatch) -> None:
    monkeypatch.setitem(
        vertex_mod.MODEL_REGISTRY,
        "wave3:gemini",
        {
            "api": "generateContent",
            "kind": "chat",
            "location": "us-central1",
            "vertex_model": "gemini-2.5-flash",
        },
    )


def _make_client(legacy_handler, litellm_handler) -> OpenAICompatibleChatClient:
    client = OpenAICompatibleChatClient()
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler))
    client.litellm_transport = httpx.MockTransport(litellm_handler)
    return client


def _make_app(client, *, accounting=None, vertex_client=None):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=(lambda: vertex_client) if vertex_client is not None else _FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        openai_compatible_chat_client_factory=lambda: client,
        cost_accounting_factory=lambda: accounting,
    )


def _completion_payload(*, text: str = "bridge ok") -> dict:
    return {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
    }


def _sse_chunk(*, delta: dict, finish_reason: str | None = None, usage: dict | None = None) -> bytes:
    chunk = {
        "id": "chatcmpl-upstream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "glm-5.3",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        chunk["usage"] = usage
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


def _sse_events(body: str) -> list[dict]:
    events = []
    for line in body.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[len("data: ") :]))
    return events


def _validate_responses_stream_contract(events: list[dict]) -> None:
    from openai.types.responses import ResponseStreamEvent
    from pydantic import TypeAdapter

    adapter = TypeAdapter(ResponseStreamEvent)
    sequence_numbers: list[int] = []
    for event in events:
        adapter.validate_python(event)
        sequence_numbers.append(event["sequence_number"])
    assert sequence_numbers == sorted(sequence_numbers)
    assert len(sequence_numbers) == len(set(sequence_numbers))


def _namespace_payload() -> dict:
    return {
        "model": "wave3:openai",
        "input": [{"type": "message", "role": "user", "content": "spawn a worker"}],
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "description": "collaboration tools",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "description": "Spawn an agent",
                        "parameters": {
                            "type": "object",
                            "properties": {"task": {"type": "string"}},
                            "required": ["task"],
                        },
                    }
                ],
            }
        ],
        "tool_choice": {"type": "function", "name": "spawn_agent", "namespace": "collaboration"},
    }


def test_wave3_bridge_flags_default_off(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_BRIDGE_RESPONSES", raising=False)
    monkeypatch.delenv("LITELLM_BRIDGE_MESSAGES", raising=False)
    assert litellm_bridge_responses_enabled() is False
    assert litellm_bridge_messages_enabled() is False


@pytest.mark.parametrize("stream", [False, True])
def test_responses_vertex_parallel_tool_calls_false_fails_before_provider(monkeypatch, stream: bool) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    monkeypatch.delenv("VERTEX_DISABLED", raising=False)
    monkeypatch.delenv("VERTEX_CHAT_DISABLED", raising=False)
    monkeypatch.setattr(vertex_mod, "VERTEX_PROJECT", None)
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (_FakeAdcCredentials(), "wave3-adc-project"))
    _register_vertex_alias(monkeypatch)
    provider_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        provider_requests.append(request)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "vertex ok"}], "role": "model"}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )

    vertex_client = _make_vertex_client(handler)

    with TestClient(_make_app(_FakeProvider(), vertex_client=vertex_client)) as test_client:
        response = test_client.post(
            "/v1/responses",
            json={
                "model": "wave3:gemini",
                "input": "hello",
                "stream": stream,
                "tools": [
                    {
                        "type": "function",
                        "name": "lookup",
                        "description": "Look up a value.",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
                "parallel_tool_calls": False,
            },
        )

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "unsupported_parameter"
    assert error["param"] == "parallel_tool_calls"
    assert error["message"] == "parallel_tool_calls=false is not supported for Vertex tools."
    assert provider_requests == []


def test_responses_vertex_tool_choice_none_allows_parallel_tool_calls_false(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    monkeypatch.delenv("VERTEX_DISABLED", raising=False)
    monkeypatch.delenv("VERTEX_CHAT_DISABLED", raising=False)
    monkeypatch.setattr(vertex_mod, "VERTEX_PROJECT", None)
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (_FakeAdcCredentials(), "wave3-adc-project"))
    _register_vertex_alias(monkeypatch)
    provider_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        provider_requests.append(request)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "vertex ok"}], "role": "model"}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )

    vertex_client = _make_vertex_client(handler)

    with TestClient(_make_app(_FakeProvider(), vertex_client=vertex_client)) as test_client:
        response = test_client.post(
            "/v1/responses",
            json={
                "model": "wave3:gemini",
                "input": "hello",
                "stream": False,
                "tools": [
                    {
                        "type": "function",
                        "name": "lookup",
                        "description": "Look up a value.",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
                "tool_choice": "none",
                "parallel_tool_calls": False,
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["parallel_tool_calls"] is False
    assert len(provider_requests) == 1
    wire_body = json.loads(provider_requests[0].content)
    assert wire_body["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}


def test_responses_flag_off_uses_legacy_transport(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_BRIDGE_RESPONSES", raising=False)
    _register_openai_alias(monkeypatch)
    hits = {"legacy": 0, "litellm": 0}

    def legacy_handler(request):
        hits["legacy"] += 1
        return httpx.Response(200, json=_completion_payload(text="legacy ok"))

    def litellm_handler(request):
        hits["litellm"] += 1
        return httpx.Response(200, json=_completion_payload())

    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client)) as test_client:
        response = test_client.post("/v1/responses", json={"model": "wave3:openai", "input": "hello"})

    assert response.status_code == 200
    assert response.json()["output"][0]["content"][0]["text"] == "legacy ok"
    assert hits == {"legacy": 1, "litellm": 0}


def test_responses_nonstream_wire_response_usage_and_auth(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    _register_openai_alias(monkeypatch)
    hits = {"legacy": 0, "litellm": 0}
    wire: list[dict] = []
    accounting = _RecordingAccounting()

    def legacy_handler(request):
        hits["legacy"] += 1
        return httpx.Response(200, json=_completion_payload(text="legacy ok"))

    def litellm_handler(request):
        hits["litellm"] += 1
        assert request.headers["authorization"] == "Bearer secret-key"
        wire.append(json.loads(request.content))
        return httpx.Response(200, json=_completion_payload())

    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client, accounting=accounting)) as test_client:
        response = test_client.post("/v1/responses", json={"model": "wave3:openai", "input": "hello"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"].startswith("resp_")
    assert payload["model"] == "wave3:openai"
    assert payload["output"][0]["content"] == [
        {"type": "output_text", "text": "bridge ok", "annotations": []}
    ]
    assert payload["usage"] == {
        "input_tokens": 4,
        "output_tokens": 6,
        "total_tokens": 10,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    assert wire == [{"model": "glm-5.3", "messages": [{"role": "user", "content": "hello"}]}]
    assert hits == {"legacy": 0, "litellm": 1}
    assert accounting.records[-1] == NormalizedUsage(prompt_tokens=4, completion_tokens=6, total_tokens=10)


def test_responses_streaming_events_usage_and_public_model(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    _register_openai_alias(monkeypatch)
    usage = {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}
    upstream = (
        _sse_chunk(delta={"role": "assistant", "content": "hel"})
        + _sse_chunk(delta={"content": "lo"})
        + _sse_chunk(delta={}, finish_reason="stop", usage=usage)
        + b"data: [DONE]\n\n"
    )

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        body = json.loads(request.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        return httpx.Response(200, content=upstream, headers={"content-type": "text/event-stream"})

    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client)) as test_client:
        with test_client.stream(
            "POST", "/v1/responses", json={"model": "wave3:openai", "input": "hello", "stream": True}
        ) as response:
            body = "".join(response.iter_text())

    assert response.status_code == 200
    events = _sse_events(body)
    _validate_responses_stream_contract(events)
    assert [event["type"] for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert "".join(event.get("delta", "") for event in events if event["type"] == "response.output_text.delta") == "hello"
    assert events[0]["response"]["id"].startswith("resp_")
    assert events[-1]["response"]["id"] == events[0]["response"]["id"]
    assert events[-1]["response"]["model"] == "wave3:openai"
    assert events[-1]["response"]["usage"]["input_tokens"] == 3
    assert events[-1]["response"]["usage"]["output_tokens"] == 5


def test_responses_streaming_length_terminal_is_incomplete_sdk_contract(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    _register_openai_alias(monkeypatch)
    usage = {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}
    upstream = (
        _sse_chunk(delta={"role": "assistant", "content": "truncated"})
        + _sse_chunk(delta={}, finish_reason="length", usage=usage)
        + b"data: [DONE]\n\n"
    )

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        return httpx.Response(200, content=upstream, headers={"content-type": "text/event-stream"})

    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client)) as test_client:
        with test_client.stream(
            "POST", "/v1/responses", json={"model": "wave3:openai", "input": "hello", "stream": True}
        ) as response:
            body = "".join(response.iter_text())

    assert response.status_code == 200
    events = _sse_events(body)
    _validate_responses_stream_contract(events)
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"]["status"] == "incomplete"
    assert events[-1]["response"]["incomplete_details"] == {"reason": "max_output_tokens"}


def test_responses_namespace_tool_wire_restore_and_conversation_replay(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    _register_openai_alias(monkeypatch)
    requests: list[dict] = []

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            assert body["tools"][0]["function"]["name"] == COLLABORATION_SPAWN_ALIAS
            assert body["tool_choice"] == {"type": "function", "function": {"name": COLLABORATION_SPAWN_ALIAS}}
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_upstream",
                                        "type": "function",
                                        "function": {
                                            "name": COLLABORATION_SPAWN_ALIAS,
                                            "arguments": json.dumps({"task": "x"}),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
                },
            )
        return httpx.Response(200, json=_completion_payload(text="continued"))

    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client)) as test_client:
        first = test_client.post("/v1/responses", json=_namespace_payload())
        assert first.status_code == 200
        first_payload = first.json()
        tool_item = first_payload["output"][0]
        assert tool_item["type"] == "function_call"
        assert tool_item["namespace"] == "collaboration"
        assert tool_item["name"] == "spawn_agent"
        assert json.loads(tool_item["arguments"]) == {"task": "x"}
        assert first_payload["parallel_tool_calls"] is True
        assert first_payload["tool_choice"] == _namespace_payload()["tool_choice"]
        assert first_payload["tools"] == _namespace_payload()["tools"]

        second = test_client.post(
            "/v1/responses",
            json={
                "model": "wave3:openai",
                "previous_response_id": first_payload["id"],
                "input": [
                    {"type": "function_call_output", "call_id": tool_item["call_id"], "output": "worker started"}
                ],
            },
        )

    assert second.status_code == 200
    replayed = requests[1]["messages"]
    assert replayed[0] == {"role": "user", "content": "spawn a worker"}
    assert replayed[1]["role"] == "assistant"
    assert replayed[1]["tool_calls"][0]["function"]["name"] == COLLABORATION_SPAWN_ALIAS
    assert replayed[2] == {"role": "tool", "tool_call_id": "call_upstream", "content": "worker started"}
    assert second.json()["output"][0]["content"][0]["text"] == "continued"


def test_responses_streaming_namespace_tool_event_sequence(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    _register_openai_alias(monkeypatch)
    upstream = (
        _sse_chunk(
            delta={
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_upstream",
                        "type": "function",
                        "function": {"name": COLLABORATION_SPAWN_ALIAS, "arguments": ""},
                    }
                ],
            }
        )
        + _sse_chunk(
            delta={
                "tool_calls": [
                    {"index": 0, "function": {"arguments": '{"task":'}}
                ]
            }
        )
        + _sse_chunk(
            delta={
                "tool_calls": [
                    {"index": 0, "function": {"arguments": '"x"}'}}
                ]
            }
        )
        + _sse_chunk(delta={}, finish_reason="tool_calls", usage={"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6})
        + b"data: [DONE]\n\n"
    )

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        return httpx.Response(200, content=upstream, headers={"content-type": "text/event-stream"})

    client = _make_client(legacy_handler, litellm_handler)
    payload = _namespace_payload()
    payload["stream"] = True
    with TestClient(_make_app(client)) as test_client:
        with test_client.stream("POST", "/v1/responses", json=payload) as response:
            body = "".join(response.iter_text())

    assert response.status_code == 200
    events = _sse_events(body)
    assert [event["type"] for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert events[2]["item"]["namespace"] == "collaboration"
    assert events[2]["item"]["name"] == "spawn_agent"
    assert events[3]["delta"] == '{"task":"x"}'
    terminal_item = events[-1]["response"]["output"][0]
    assert terminal_item["namespace"] == "collaboration"
    assert terminal_item["name"] == "spawn_agent"


def test_responses_custom_tool_wire_and_response_restoration(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    _register_openai_alias(monkeypatch)
    exposed_names: list[str] = []

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        body = json.loads(request.content)
        exposed = body["tools"][0]["function"]["name"]
        exposed_names.append(exposed)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_patch",
                                    "type": "function",
                                    "function": {
                                        "name": exposed,
                                        "arguments": json.dumps({"input": "*** Begin Patch\n*** End Patch"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            },
        )

    payload = {
        "model": "wave3:openai",
        "input": [{"type": "message", "role": "user", "content": "patch the file"}],
        "tools": [
            {
                "type": "namespace",
                "name": "editor",
                "description": "editor tools",
                "tools": [
                    {"type": "custom", "name": "apply_patch", "description": "Apply a freeform patch"}
                ],
            }
        ],
    }
    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client)) as test_client:
        response = test_client.post("/v1/responses", json=payload)

    assert response.status_code == 200
    assert exposed_names[0].startswith("nsc__editor__apply_patch__")
    item = response.json()["output"][0]
    assert item["type"] == "custom_tool_call"
    assert item["namespace"] == "editor"
    assert item["name"] == "apply_patch"
    assert item["input"] == "*** Begin Patch\n*** End Patch"
    assert "arguments" not in item


def test_wave3_route_blockers_keep_unproven_paths_on_legacy() -> None:
    import pytest

    from openai_compatible_bridge.litellm_wave3 import Wave3UnsupportedRoute, resolve_wave3_route

    with pytest.raises(Wave3UnsupportedRoute, match="Responses-only upstream"):
        resolve_wave3_route(
            provider="jetbrains",
            resolved_config={"protocol": "xai_responses"},
            provider_model="grok-4",
            protocol="xai_responses",
        )
    with pytest.raises(Wave3UnsupportedRoute, match="foundry cross-protocol"):
        resolve_wave3_route(
            provider="foundry",
            resolved_config={"protocol": "openai"},
            provider_model="foundry-model",
            protocol="openai",
        )
    with pytest.raises(Wave3UnsupportedRoute, match="structured-output repair"):
        resolve_wave3_route(
            provider="ollama",
            resolved_config={},
            provider_model="qwen3",
            response_format={"type": "json_object"},
        )
    with pytest.raises(Wave3UnsupportedRoute, match="openapiChatCompletions streaming"):
        resolve_wave3_route(
            provider="vertex",
            resolved_config={"api": "openapiChatCompletions"},
            provider_model="gemma",
            stream=True,
        )
    with pytest.raises(Wave3UnsupportedRoute, match="streaming tool parity"):
        resolve_wave3_route(
            provider="vertex",
            resolved_config={"api": "generateContent"},
            provider_model="gemini-2.5-flash",
            stream=True,
            has_tools=True,
        )
