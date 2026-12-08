"""Wave 2 openai_compatible LiteLLM native chat migration tests."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import openai_compatible_bridge.providers.vertex as vertex_mod
from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting, NormalizedUsage
from openai_compatible_bridge.core.features import (
    litellm_chat_provider_enabled,
    litellm_chat_providers,
)
from openai_compatible_bridge.litellm_chat import iter_openai_compatible_chat_events
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.openai_compatible import OpenAICompatibleChatClient


class _FakeProvider:
    async def close(self) -> None:
        pass


class _RecordingAccounting(DisabledCostAccounting):
    def __init__(self) -> None:
        self.providers: list[str] = []
        self.records: list[NormalizedUsage | None] = []

    async def before_attempt(self, provider: str):
        self.providers.append(provider)
        return object()

    def record_attempt(self, reservation, usage) -> None:
        self.records.append(usage)


def _make_app(compat_client, *, accounting=None, chat_client_factory=None):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=chat_client_factory or _FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        openai_compatible_chat_client_factory=lambda: compat_client,
        cost_accounting_factory=lambda: accounting,
    )


def _native_client(handler) -> OpenAICompatibleChatClient:
    client = OpenAICompatibleChatClient()
    client.litellm_transport = httpx.MockTransport(handler)
    return client


def _legacy_client(handler) -> OpenAICompatibleChatClient:
    client = OpenAICompatibleChatClient()
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def _register_alias(monkeypatch, **overrides) -> dict:
    cfg = {
        "provider": "openai_compatible",
        "kind": "chat",
        "provider_model": "glm-5.3",
        "base_url": "https://go.test/inference/go/openai/v1/",
        "api_key": "go-key",
    }
    cfg.update(overrides)
    monkeypatch.setitem(vertex_mod.MODEL_REGISTRY, "wave2:glm", cfg)
    return cfg


def _completion_payload(*, text: str = "native ok") -> dict:
    return {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
    }


def _sse_lines(body: str) -> tuple[list[dict], bool]:
    events: list[dict] = []
    done = False
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[len("data: "):]
        if raw == "[DONE]":
            done = True
        else:
            events.append(json.loads(raw))
    return events, done


def test_litellm_chat_providers_default_empty_and_false_values_keep_legacy(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    assert litellm_chat_providers() == frozenset()
    assert litellm_chat_provider_enabled("openai_compat") is False
    assert litellm_chat_provider_enabled("openai_compatible") is False

    for value in ("", "0", "false", "no", "off"):
        monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", value)
        assert litellm_chat_providers() == frozenset()
        assert litellm_chat_provider_enabled("openai_compat") is False


def test_litellm_chat_providers_csv_alias_and_all_precedence(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    assert litellm_chat_providers() == frozenset({"openai_compatible"})
    assert litellm_chat_provider_enabled("openai_compat") is True
    assert litellm_chat_provider_enabled("openai_compatible") is True
    assert litellm_chat_provider_enabled("ollama") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama,openai_compatible,jetbrains")
    assert litellm_chat_providers() == frozenset({"openai_compatible", "ollama", "jetbrains"})
    assert litellm_chat_provider_enabled("ollama") is True
    assert litellm_chat_provider_enabled("jetbrains") is True

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "all")
    assert litellm_chat_providers() == frozenset({"openai_compatible", "ollama", "vertex", "jetbrains", "foundry"})
    assert litellm_chat_provider_enabled("openai_compat") is True
    assert litellm_chat_provider_enabled("ollama") is True
    assert litellm_chat_provider_enabled("vertex") is True
    assert litellm_chat_provider_enabled("jetbrains") is True

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat,all")
    assert litellm_chat_providers() == frozenset({"openai_compatible", "ollama", "vertex", "jetbrains", "foundry"})


def test_native_nonstream_wire_auth_headers_ssrf_boundary_usage_and_response(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    _register_alias(monkeypatch, extra_headers={"x-opencode-session": "session-1"})
    captured: list[tuple[httpx.Request, dict]] = []
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(200, json=_completion_payload())

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "wave2:glm",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 32,
                "temperature": 0.2,
                "top_p": 0.8,
                "stop": ["END"],
                "response_format": {"type": "json_object"},
                "reasoning_effort": "high",
                "base_url": "https://client-controlled.invalid/v1",
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "wave2:glm"
    assert body["choices"][0]["message"]["content"] == "native ok"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}

    assert len(captured) == 1
    request, wire = captured[0]
    assert str(request.url) == "https://go.test/inference/go/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer go-key"
    assert request.headers["x-opencode-session"] == "session-1"
    assert "x-api-key" not in request.headers
    assert "x-goog-api-key" not in request.headers
    assert wire == {
        "model": "glm-5.3",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
        "top_p": 0.8,
        "max_tokens": 32,
        "stop": ["END"],
        "response_format": {"type": "json_object"},
        "reasoning_effort": "high",
        "stream": False,
    }
    assert accounting.providers == ["openai_compat"]
    assert len(accounting.records) == 1
    assert accounting.records[0] == NormalizedUsage(prompt_tokens=4, completion_tokens=6, total_tokens=10)


def test_native_stream_wire_terminal_usage_and_openai_sse_shape(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compatible")
    _register_alias(monkeypatch)
    captured: list[dict] = []
    accounting = _RecordingAccounting()
    wire = (
        b'data: {"choices":[{"delta":{"role":"assistant","content":"he"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"llo"},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}}\n\n'
        b'data: [DONE]\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "wave2:glm",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    text = "".join(
        choice["delta"].get("content", "")
        for event in events
        for choice in event.get("choices", [])
        if isinstance(choice.get("delta"), dict)
    )
    assert text == "hello"
    assert any(
        choice.get("finish_reason") == "stop"
        for event in events
        for choice in event.get("choices", [])
    )
    usage_chunks = [event["usage"] for event in events if event.get("choices") == [] and "usage" in event]
    assert usage_chunks == [{"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}]
    assert len(captured) == 1
    assert captured[0]["model"] == "glm-5.3"
    assert captured[0]["stream"] is True
    assert accounting.providers == ["openai_compat"]
    assert len(accounting.records) == 1
    assert accounting.records[0] == NormalizedUsage(prompt_tokens=3, completion_tokens=5, total_tokens=8)


@pytest.mark.parametrize("stream", [False, True])
def test_native_upstream_error_shape_status_code_and_token_redaction(monkeypatch, stream: bool) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    _register_alias(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"message": "unknown model for go-key", "type": "invalid_request_error", "code": "model_not_found"}},
        )

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "wave2:glm", "stream": stream, "messages": [{"role": "user", "content": "hi"}]},
        )

    if stream:
        assert response.status_code == 200, response.text
        events, done = _sse_lines(response.text)
        assert done is True
        assert events[0]["error"] == {
            "message": "unknown model for [redacted]",
            "type": "invalid_request_error",
            "param": None,
            "code": "model_not_found",
        }
    else:
        assert response.status_code == 400, response.text
        assert response.json()["error"] == {
            "message": "unknown model for [redacted]",
            "type": "invalid_request_error",
            "param": None,
            "code": "model_not_found",
        }
    assert "go-key" not in response.text


def test_native_api_key_env_is_resolved_on_every_attempt(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    monkeypatch.setenv("WAVE2_GO_KEY", "key-one")
    _register_alias(monkeypatch, api_key=None, api_key_env="WAVE2_GO_KEY")
    monkeypatch.delitem(vertex_mod.MODEL_REGISTRY["wave2:glm"], "api_key")
    authorization: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        authorization.append(request.headers.get("authorization"))
        return httpx.Response(200, json=_completion_payload())

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        first = client.post("/v1/chat/completions", json={"model": "wave2:glm", "messages": [{"role": "user", "content": "hi"}]})
        monkeypatch.setenv("WAVE2_GO_KEY", "key-two")
        second = client.post("/v1/chat/completions", json={"model": "wave2:glm", "messages": [{"role": "user", "content": "hi"}]})

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert authorization == ["Bearer key-one", "Bearer key-two"]


def test_native_without_configured_key_omits_authorization(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    _register_alias(monkeypatch, api_key=None)
    monkeypatch.delitem(vertex_mod.MODEL_REGISTRY["wave2:glm"], "api_key")
    authorization: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        authorization.append(request.headers.get("authorization"))
        return httpx.Response(200, json=_completion_payload())

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json={"model": "wave2:glm", "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 200, response.text
    assert authorization == [None]


def test_native_reserved_extra_header_is_rejected_before_upstream(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    _register_alias(monkeypatch, extra_headers={"Authorization": "Bearer attacker-controlled"})
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion_payload())

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json={"model": "wave2:glm", "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "provider_config_error"
    assert calls == 0


def test_native_dynamic_compat_model_cannot_override_operator_base_url(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    import openai_compatible_bridge.main as bridge_main

    monkeypatch.setattr(bridge_main, "OPENAI_COMPAT_DEFAULT_BASE_URL", "https://operator-only.test/v1")
    monkeypatch.setattr(bridge_main, "OPENAI_COMPAT_DEFAULT_API_KEY", "operator-key")
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_completion_payload())

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "compat:glm-5.3",
                "messages": [{"role": "user", "content": "hi"}],
                "base_url": "https://client-controlled.invalid/v1",
            },
        )

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    assert str(captured[0].url) == "https://operator-only.test/v1/chat/completions"
    assert captured[0].headers["authorization"] == "Bearer operator-key"


def test_native_rejects_non_http_base_url_before_upstream(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    _register_alias(monkeypatch, base_url="ftp://go.test/v1")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_completion_payload())

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json={"model": "wave2:glm", "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "provider_config_error"
    assert calls == 0


def test_flag_off_preserves_legacy_transport(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    _register_alias(monkeypatch)
    legacy_calls = 0
    native_calls = 0

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal legacy_calls
        legacy_calls += 1
        return httpx.Response(200, json=_completion_payload(text="legacy ok"))

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(500, json={"error": {"message": "native must not be used"}})

    upstream = _legacy_client(legacy_handler)
    upstream.litellm_transport = httpx.MockTransport(native_handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json={"model": "wave2:glm", "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "legacy ok"
    assert legacy_calls == 1
    assert native_calls == 0
    asyncio.run(upstream.close())


def test_other_provider_stays_on_legacy_route_when_flag_enabled(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compatible")
    calls: list[dict] = []

    class LegacyVertexChat:
        async def close(self) -> None:
            pass

        async def generate(self, **kwargs):
            calls.append(kwargs)
            return {
                "text": "vertex legacy ok",
                "tool_calls": None,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }

    compat = _native_client(lambda request: httpx.Response(500, json={"error": {"message": "must not be used"}}))
    with TestClient(_make_app(compat, chat_client_factory=LegacyVertexChat)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "vertex legacy ok"
    assert len(calls) == 1


class _HangingSseStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"role":"assistant","content":"he"}}]}\n\n'
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def test_native_stream_cancellation_closes_upstream_without_success_usage() -> None:
    async def run() -> None:
        byte_stream = _HangingSseStream()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=byte_stream)

        upstream = _native_client(handler)
        accounting = _RecordingAccounting()
        try:
            events = iter_openai_compatible_chat_events(
                chat_client=upstream,
                resolved_config={"base_url": "https://go.test/v1", "api_key": "go-key"},
                provider_model="glm-5.3",
                accounting=accounting,
                messages=[{"role": "user", "content": "hi"}],
            )
            first = await anext(events)
            assert first["delta_text"] == "he"
            await events.aclose()
            assert byte_stream.closed is True
            assert accounting.records == [None]
        finally:
            await upstream.close()

    asyncio.run(run())


def test_native_nonstream_preserves_legacy_content_parts_and_tool_call_shapes(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "openai_compat")
    _register_alias(monkeypatch)
    payloads = iter([
        {
            "choices": [
                {
                    "message": {"content": [{"type": "text", "text": "he"}, {"type": "text", "text": "llo"}]},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        },
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        },
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(payloads))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        parts_response = client.post("/v1/chat/completions", json={"model": "wave2:glm", "messages": [{"role": "user", "content": "hi"}]})
        tool_response = client.post(
            "/v1/chat/completions",
            json={
                "model": "wave2:glm",
                "messages": [{"role": "user", "content": "ls"}],
                "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
                "tool_choice": "auto",
            },
        )

    assert parts_response.status_code == 200, parts_response.text
    assert parts_response.json()["choices"][0]["message"]["content"] == "hello"
    assert tool_response.status_code == 200, tool_response.text
    tool_message = tool_response.json()["choices"][0]["message"]
    assert tool_message["content"] is None
    assert tool_message["tool_calls"][0]["function"]["name"] == "bash"
    assert tool_response.json()["choices"][0]["finish_reason"] == "tool_calls"
