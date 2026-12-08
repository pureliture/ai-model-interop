"""Wave 3 endpoint tests for non-Anthropic Messages ingress through LiteLLM."""

from __future__ import annotations

import json

import httpx
from fastapi.testclient import TestClient

import openai_compatible_bridge.providers.vertex as vertex_mod
from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting, NormalizedUsage
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.openai_compatible import OpenAICompatibleChatClient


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


def _register_openai_alias(monkeypatch) -> None:
    monkeypatch.setitem(
        vertex_mod.MODEL_REGISTRY,
        "wave3:messages-openai",
        {
            "provider": "openai_compatible",
            "kind": "chat",
            "provider_model": "glm-5.3",
            "base_url": "https://go.test/v1/",
            "api_key": "secret-key",
        },
    )


def _make_client(legacy_handler, litellm_handler) -> OpenAICompatibleChatClient:
    client = OpenAICompatibleChatClient()
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler))
    client.litellm_transport = httpx.MockTransport(litellm_handler)
    return client


def _make_app(client, *, accounting=None):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        openai_compatible_chat_client_factory=lambda: client,
        cost_accounting_factory=lambda: accounting,
    )


def _message_payload(**overrides) -> dict:
    payload = {
        "model": "wave3:messages-openai",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hello"}],
    }
    payload.update(overrides)
    return payload


def _completion_payload(*, text: str = "messages bridge ok") -> dict:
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


def test_messages_flag_off_uses_legacy_transport(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_BRIDGE_MESSAGES", raising=False)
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
        response = test_client.post("/v1/messages", json=_message_payload())

    assert response.status_code == 200
    assert response.json()["content"] == [{"type": "text", "text": "legacy ok"}]
    assert hits == {"legacy": 1, "litellm": 0}


def test_messages_nonstream_wire_response_usage_and_auth(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")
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
        response = test_client.post("/v1/messages", json=_message_payload())

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"].startswith("msg_")
    assert payload["type"] == "message"
    assert payload["role"] == "assistant"
    assert payload["model"] == "wave3:messages-openai"
    assert payload["content"] == [{"type": "text", "text": "messages bridge ok"}]
    assert payload["stop_reason"] == "end_turn"
    assert payload["usage"] == {"input_tokens": 4, "output_tokens": 6}
    assert wire == [
        {"model": "glm-5.3", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 64}
    ]
    assert hits == {"legacy": 0, "litellm": 1}
    assert accounting.records[-1] == NormalizedUsage(prompt_tokens=4, completion_tokens=6, total_tokens=10)


def test_messages_streaming_events_usage_and_public_model(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")
    _register_openai_alias(monkeypatch)
    upstream = (
        _sse_chunk(delta={"role": "assistant", "content": "he"})
        + _sse_chunk(delta={"content": "y"})
        + _sse_chunk(
            delta={},
            finish_reason="stop",
            usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        )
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
        with test_client.stream("POST", "/v1/messages", json=_message_payload(stream=True)) as response:
            body = "".join(response.iter_text())

    assert response.status_code == 200
    events = _sse_events(body)
    assert [event["type"] for event in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[0]["message"]["model"] == "wave3:messages-openai"
    assert "".join(
        event["delta"]["text"] for event in events if event["type"] == "content_block_delta"
    ) == "hey"
    assert events[-2]["usage"] == {"input_tokens": 3, "output_tokens": 5}


def test_messages_tool_use_response_shape(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")
    _register_openai_alias(monkeypatch)
    wire: list[dict] = []

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        body = json.loads(request.content)
        wire.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_weather",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": json.dumps({"city": "Seoul"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16},
            },
        )

    payload = _message_payload(
        tools=[
            {
                "name": "get_weather",
                "description": "Get weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
        tool_choice={"type": "tool", "name": "get_weather"},
    )
    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client)) as test_client:
        response = test_client.post("/v1/messages", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert wire[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    assert wire[0]["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
    assert body["content"] == [
        {"type": "tool_use", "id": "call_weather", "name": "get_weather", "input": {"city": "Seoul"}}
    ]
    assert body["stop_reason"] == "tool_use"
    assert body["usage"] == {"input_tokens": 7, "output_tokens": 9}


def test_messages_upstream_error_shape_and_secret_redaction(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")
    _register_openai_alias(monkeypatch)

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        return httpx.Response(
            401,
            json={"error": {"message": "upstream rejected secret-key", "type": "authentication_error"}},
        )

    client = _make_client(legacy_handler, litellm_handler)
    with TestClient(_make_app(client)) as test_client:
        response = test_client.post("/v1/messages", json=_message_payload())

    assert response.status_code == 401
    payload = response.json()
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "authentication_error"
    assert "secret-key" not in response.text


class _HangingSseStream(httpx.AsyncByteStream):
    def __init__(self, first_chunk: bytes) -> None:
        self.first_chunk = first_chunk
        self.closed = False

    async def __aiter__(self):
        try:
            yield self.first_chunk
            import asyncio

            await asyncio.Event().wait()
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        self.closed = True


def test_messages_stream_cancellation_closes_upstream_without_success_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")
    _register_openai_alias(monkeypatch)
    byte_stream = _HangingSseStream(_sse_chunk(delta={"role": "assistant", "content": "he"}))
    accounting = _RecordingAccounting()

    def legacy_handler(request):
        raise AssertionError("legacy transport must not be used")

    def litellm_handler(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=byte_stream)

    async def run() -> None:
        from types import SimpleNamespace

        from openai_compatible_bridge.anthropic_ingress import parse_anthropic_chat_params
        from openai_compatible_bridge.main import _litellm_bridge_anthropic_messages_response

        client = _make_client(legacy_handler, litellm_handler)
        state = SimpleNamespace(openai_compatible_chat_client=client, cost_accounting=accounting)
        request = SimpleNamespace(app=SimpleNamespace(state=state))
        raw_payload = _message_payload(stream=True)
        params = parse_anthropic_chat_params(raw_payload)
        response = await _litellm_bridge_anthropic_messages_response(
            request,
            raw_payload,
            params=params,
            resolved_config=vertex_mod.MODEL_REGISTRY["wave3:messages-openai"],
            provider="openai_compat",
            provider_model="glm-5.3",
            protocol=None,
        )
        assert response is not None
        iterator = response.body_iterator
        first = await iterator.__anext__()
        assert b"message_start" in first or b"content_block" in first
        await iterator.aclose()

    import asyncio

    asyncio.run(run())
    assert byte_stream.closed is True
    assert accounting.records == [None]
