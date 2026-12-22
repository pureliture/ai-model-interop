"""Wave 1 native Anthropic Messages ingress feature-flag and wire-contract tests."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting
from openai_compatible_bridge.core.features import (
    litellm_codex_jetbrains_enabled,
    litellm_native_messages_enabled,
    litellm_native_responses_enabled,
)
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient
from test_wave0_spike_helpers import (
    ChunkedSseStream,
    anthropic_message_payload,
    anthropic_sse_payload,
)


class _FakeProvider:
    async def close(self) -> None:
        pass


class _RecordingAccounting(DisabledCostAccounting):
    def __init__(self) -> None:
        self.providers: list[str] = []
        self.records: list[object] = []

    async def before_attempt(self, provider: str):
        self.providers.append(provider)
        return object()

    def record_attempt(self, reservation, usage) -> None:
        self.records.append(usage)


def _make_app(
    jetbrains_client: JetBrainsChatClient,
    accounting=None,
    *,
    chat_client_factory=None,
):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=chat_client_factory or _FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jetbrains_client,
        cost_accounting_factory=lambda: accounting,
    )


def _native_jb(handler) -> JetBrainsChatClient:
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    jb.litellm_transport = httpx.MockTransport(handler)
    return jb


def _messages_payload(**overrides) -> dict:
    payload = {
        "model": "jetbrains:claude-wave1b-test",
        "max_tokens": 64,
        "system": "system prompt",
        "temperature": 0.2,
        "top_p": 0.8,
        "stop_sequences": ["done"],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "tools": [
            {
                "name": "lookup",
                "description": "lookup facts",
                "input_schema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ],
        "tool_choice": {"type": "tool", "name": "lookup"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look at this"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "YQ=="},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"query": "x"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "done"}],
            },
        ],
    }
    payload.update(overrides)
    return payload


def _legacy_anthropic_response() -> dict:
    return {
        "content": [{"type": "text", "text": "legacy ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 2, "output_tokens": 3},
    }


def _legacy_responses_response() -> dict:
    return {
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "legacy responses ok"}]}
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


def test_native_responses_flag_precedence_and_legacy_compatibility(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_NATIVE_RESPONSES", raising=False)
    monkeypatch.delenv("LITELLM_CODEX_JETBRAINS", raising=False)
    assert litellm_native_responses_enabled() is False
    assert litellm_codex_jetbrains_enabled() is False

    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    assert litellm_native_responses_enabled() is True
    assert litellm_codex_jetbrains_enabled() is True

    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "0")
    assert litellm_native_responses_enabled() is False
    assert litellm_codex_jetbrains_enabled() is True

    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "true")
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "0")
    assert litellm_native_responses_enabled() is True
    assert litellm_codex_jetbrains_enabled() is False


def test_native_messages_flag_defaults_off_and_accepts_truthy_values(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_NATIVE_MESSAGES", raising=False)
    assert litellm_native_messages_enabled() is False
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "yes")
    assert litellm_native_messages_enabled() is True
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "0")
    assert litellm_native_messages_enabled() is False


def test_native_responses_alias_enables_path_b_without_legacy_flag(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CODEX_JETBRAINS", raising=False)
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={
            "id": "resp_native_alias",
            "object": "response",
            "created_at": 123,
            "status": "completed",
            "model": "gpt-6.1-terra",
            "output": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        })

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": "hello",
            })
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert response.json()["id"] == "resp_native_alias"
    assert len(captured) == 1
    assert captured[0]["input"] == "hello"


def test_native_responses_explicit_off_overrides_legacy_flag(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "0")
    legacy_calls: list[dict] = []
    native_calls = 0

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        legacy_calls.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=_legacy_responses_response())

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(500, json={"error": {"message": "native must not be used"}})

    jb = _native_jb(native_handler)
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler))
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": "hello",
            })
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert len(legacy_calls) == 1
    assert native_calls == 0


def test_native_messages_nonstream_wire_shape_headers_response_and_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[tuple[httpx.Request, dict]] = []
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        payload = anthropic_message_payload(model="claude-wave1b-test", text="native ok")
        payload["usage"] = {"input_tokens": 11, "output_tokens": 7}
        return httpx.Response(200, json=payload)

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb, accounting)) as client:
            response = client.post("/v1/messages", json=_messages_payload())
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["type"] == "message"
    assert body["role"] == "assistant"
    assert body["content"] == [{"type": "text", "text": "native ok"}]
    assert body["stop_reason"] == "end_turn"
    assert body["usage"] == {"input_tokens": 11, "output_tokens": 7}

    assert len(captured) == 1
    upstream_request, upstream_body = captured[0]
    assert str(upstream_request.url) == "https://grazie.test/v1/messages"
    headers = dict(upstream_request.headers)
    assert headers["authorization"] == "Bearer jb-token"
    assert headers["x-llm-model"] == "anthropic"
    assert headers["x-keep-path"] == "true"
    assert headers["anthropic-version"] == "2023-06-01"
    # claude-wave1b-test predates strict prefix binding, so the binding-controls
    # beta must not be attached for it.
    assert "anthropic-beta" not in headers
    assert "x-api-key" not in headers

    request_payload = _messages_payload()
    assert upstream_body["model"] == "claude-wave1b-test"
    assert upstream_body["messages"] == request_payload["messages"]
    assert upstream_body["system"] == "system prompt"
    assert upstream_body["max_tokens"] == 64
    assert upstream_body["stream"] is False
    assert upstream_body["temperature"] == 0.2
    assert upstream_body["top_p"] == 0.8
    assert upstream_body["stop_sequences"] == ["done"]
    assert upstream_body["thinking"] == {"type": "adaptive"}
    assert upstream_body["output_config"] == {"effort": "high"}
    assert upstream_body["tools"] == request_payload["tools"]
    assert upstream_body["tool_choice"] == {"type": "tool", "name": "lookup"}

    assert accounting.providers == ["jetbrains"]
    assert len(accounting.records) == 1
    assert accounting.records[0].prompt_tokens == 11
    assert accounting.records[0].completion_tokens == 7
    assert accounting.records[0].total_tokens == 18


def test_native_messages_binding_controls_default_merge_and_explicit_behavior(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[tuple[httpx.Request, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(200, json=anthropic_message_payload(model="claude-sonnet-5-6"))

    default_payload = {
        "model": "jetbrains:claude-sonnet-5-6",
        "max_tokens": 64,
        "thinking": {"type": "adaptive"},
        "messages": [{"role": "user", "content": "hello"}],
    }
    explicit_payload = {
        **default_payload,
        "thinking": {
            "type": "adaptive",
            "block_binding": {"prefix_mismatch_behavior": "error"},
        },
    }
    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            headers = {"anthropic-beta": "client-beta-1, thinking-binding-controls-2026-08-01"}
            default_response = client.post("/v1/messages", json=default_payload, headers=headers)
            explicit_response = client.post("/v1/messages", json=explicit_payload, headers=headers)
    finally:
        asyncio.run(jb.close())

    assert default_response.status_code == 200, default_response.text
    assert explicit_response.status_code == 200, explicit_response.text
    assert len(captured) == 2
    assert captured[0][1]["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    assert captured[1][1]["thinking"] == explicit_payload["thinking"]
    for upstream_request, _body in captured:
        assert upstream_request.headers["anthropic-beta"] == (
            "thinking-binding-controls-2026-08-01,client-beta-1"
        )


def test_native_messages_effort_injects_adaptive_thinking_and_excludes_transport_overrides(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=anthropic_message_payload(model="claude-wave1b-test"))

    payload = _messages_payload()
    payload.pop("thinking")
    payload.update({
        "api_key": "client-controlled-key",
        "api_base": "https://attacker.invalid",
        "extra_headers": {"authorization": "Bearer attacker"},
        "num_retries": 9,
    })

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json=payload)
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    assert captured[0]["thinking"] == {"type": "adaptive"}
    assert captured[0]["output_config"] == {"effort": "high"}
    for field in ("api_key", "api_base", "extra_headers", "num_retries"):
        assert field not in captured[0]


def test_native_messages_preserves_anthropic_cache_control_extensions(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=anthropic_message_payload(model="claude-wave1b-test"))

    payload = {
        "model": "jetbrains:claude-wave1b-test",
        "max_tokens": 64,
        "system": [
            {"type": "text", "text": "cached system", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "cached prompt",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ],
    }

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json=payload)
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    assert captured[0]["system"] == payload["system"]
    assert captured[0]["messages"] == payload["messages"]


def test_native_messages_flag_off_still_rejects_chat_incompatible_cache_control(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_NATIVE_MESSAGES", raising=False)
    payload = {
        "model": "jetbrains:claude-wave1b-test",
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "cached prompt", "cache_control": {"type": "ephemeral"}}
                ],
            }
        ],
    }

    with TestClient(_make_app(_FakeProvider())) as client:
        response = client.post("/v1/messages", json=payload)

    assert response.status_code == 400
    assert "cache_control cannot be represented" in response.json()["error"]["message"]


def test_native_messages_still_rejects_remote_image_sources(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(200, json=anthropic_message_payload(model="claude-wave1b-test"))

    payload = _messages_payload(
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.invalid/image.png"},
                    }
                ],
            }
        ]
    )

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json=payload)
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "only base64 image sources" in response.json()["error"]["message"]
    assert upstream_calls == 0


def test_native_messages_stream_is_byte_exact_and_records_terminal_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    upstream_sse = anthropic_sse_payload(model="claude-wave1b-test", text="stream ok")
    captured: list[dict] = []
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, content=upstream_sse, headers={"content-type": "text/event-stream"})

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb, accounting)) as client:
            with client.stream("POST", "/v1/messages", json=_messages_payload(stream=True)) as response:
                assert response.status_code == 200, response.read().decode()
                raw = response.read()
    finally:
        asyncio.run(jb.close())

    assert raw == upstream_sse
    events = [json.loads(line[5:]) for line in raw.decode().splitlines() if line.startswith("data:")]
    assert [event["type"] for event in events] == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[0]["message"]["usage"]["input_tokens"] == 11
    assert events[-2]["usage"]["output_tokens"] == 7
    assert captured[0]["stream"] is True
    assert len(accounting.records) == 1
    assert accounting.records[0].prompt_tokens == 11
    assert accounting.records[0].completion_tokens == 7
    assert accounting.records[0].total_tokens == 18


def test_native_messages_stream_cancellation_closes_upstream_without_success_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    first, _rest = anthropic_sse_payload(model="claude-wave1b-test").split(b"event: content_block_start", 1)
    byte_stream = ChunkedSseStream([first], hang_after_first=True)
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=byte_stream,
            request=request,
        )

    async def scenario() -> None:
        jb = _native_jb(handler)
        app = _make_app(jb, accounting)
        body = json.dumps(_messages_payload(stream=True)).encode()
        request_sent = False
        sent_messages: list[dict] = []

        async def receive() -> dict:
            nonlocal request_sent
            if request_sent:
                await asyncio.Event().wait()
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message: dict) -> None:
            sent_messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/messages",
            "raw_path": b"/v1/messages",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
        }
        try:
            async with app.router.lifespan_context(app):
                task = asyncio.create_task(app(scope, receive, send))
                await byte_stream.started.wait()

                async def response_started() -> None:
                    while not any(message["type"] == "http.response.start" for message in sent_messages):
                        await asyncio.sleep(0.01)

                await asyncio.wait_for(response_started(), timeout=2)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            await jb.close()

        assert byte_stream.closed is True
        assert accounting.records == [None]
        assert any(message["type"] == "http.response.start" for message in sent_messages)

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
def test_native_messages_upstream_error_keeps_anthropic_error_shape_and_redacts_token(monkeypatch, stream: bool) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={
            "type": "error",
            "error": {"type": "authentication_error", "message": "bad credential jb-token"},
        })

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json=_messages_payload(stream=stream))
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 401
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "authentication_error"
    assert "jb-token" not in body["error"]["message"]
    assert "[redacted]" in body["error"]["message"]


def test_native_messages_flag_off_keeps_legacy_transport(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_NATIVE_MESSAGES", raising=False)
    legacy_calls: list[dict] = []
    native_calls = 0

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        legacy_calls.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=_legacy_anthropic_response())

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(500, json={"error": {"message": "native must not be used"}})

    jb = _native_jb(native_handler)
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler))
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json=_messages_payload())
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert response.json()["content"] == [{"type": "text", "text": "legacy ok"}]
    assert len(legacy_calls) == 1
    assert native_calls == 0
    assert legacy_calls[0]["thinking"] == {"type": "adaptive"}


def test_native_messages_non_anthropic_jetbrains_protocol_keeps_legacy_route(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    legacy_calls: list[tuple[str, dict]] = []
    native_calls = 0

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        legacy_calls.append((request.url.path, json.loads(request.content.decode())))
        return httpx.Response(200, json=_legacy_responses_response())

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(500, json={"error": {"message": "native must not be used"}})

    jb = _native_jb(native_handler)
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler))
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:gpt-4.1",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hello"}],
            })
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert len(legacy_calls) == 1
    assert legacy_calls[0][0] == "/v1/responses"
    assert native_calls == 0


def test_native_messages_non_jetbrains_provider_keeps_legacy_route(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    native_calls = 0
    generate_calls: list[dict] = []

    class LegacyVertexChat:
        async def close(self) -> None:
            pass

        async def generate(self, **kwargs):
            generate_calls.append(kwargs)
            return {
                "text": "legacy vertex ok",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            }

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(500, json={"error": {"message": "native must not be used"}})

    jb = _native_jb(native_handler)
    try:
        with TestClient(_make_app(jb, chat_client_factory=LegacyVertexChat)) as client:
            response = client.post("/v1/messages", json={
                "model": "gemini-2.5-flash",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hello"}],
            })
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert response.json()["content"] == [{"type": "text", "text": "legacy vertex ok"}]
    assert len(generate_calls) == 1
    assert native_calls == 0
