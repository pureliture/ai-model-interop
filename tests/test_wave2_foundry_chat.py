"""Wave 2D Foundry LiteLLM native chat migration tests."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import openai_compatible_bridge.providers.vertex as vertex_mod
from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting, NormalizedUsage
from openai_compatible_bridge.core.features import litellm_chat_provider_enabled, litellm_chat_providers
from openai_compatible_bridge.litellm_foundry import iter_foundry_chat_events, run_foundry_chat
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.foundry import FoundryChatClient
from test_wave0_spike_helpers import (
    anthropic_message_payload,
    anthropic_sse_payload,
    gemini_generate_content_payload,
    openai_chat_completion_payload,
    responses_payload,
    sse_bytes,
)

FOUNDRY_BASE_URL = "https://foundry.test/api/v2/llm/proxy/openai/v1/chat/completions"
FOUNDRY_TOKEN = "foundry-test-token"

OPENAI_CHAT = "openai_chat_completions"
OPENAI_RESPONSES = "openai_responses"
XAI_RESPONSES = "xai_responses"
ANTHROPIC_MESSAGES = "anthropic_messages"
GOOGLE_GENERATE_CONTENT = "google_generate_content"
ALL_PROTOCOLS = [OPENAI_CHAT, OPENAI_RESPONSES, XAI_RESPONSES, ANTHROPIC_MESSAGES, GOOGLE_GENERATE_CONTENT]

EXPECTED_URLS = {
    OPENAI_CHAT: "https://foundry.test/api/v2/llm/proxy/openai/v1/chat/completions",
    OPENAI_RESPONSES: "https://foundry.test/api/v2/llm/proxy/openai/v1/responses",
    XAI_RESPONSES: "https://foundry.test/api/v2/llm/proxy/xai/v1/responses",
    ANTHROPIC_MESSAGES: "https://foundry.test/api/v2/llm/proxy/anthropic/v1/messages",
    GOOGLE_GENERATE_CONTENT: "https://foundry.test/api/v2/llm/proxy/google/v1/models/foundry-model:generateContent",
}
EXPECTED_STREAM_URLS = {
    **EXPECTED_URLS,
    GOOGLE_GENERATE_CONTENT: "https://foundry.test/api/v2/llm/proxy/google/v1/models/foundry-model:streamGenerateContent?alt=sse",
}
EXPECTED_USAGE = {
    OPENAI_CHAT: NormalizedUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    OPENAI_RESPONSES: NormalizedUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    XAI_RESPONSES: NormalizedUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    ANTHROPIC_MESSAGES: NormalizedUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    GOOGLE_GENERATE_CONTENT: NormalizedUsage(prompt_tokens=9, completion_tokens=4, total_tokens=13),
}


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


def _register_alias(monkeypatch: pytest.MonkeyPatch, protocol: str = OPENAI_CHAT, *, model: str = "foundry-model") -> None:
    monkeypatch.setitem(
        vertex_mod.MODEL_REGISTRY,
        "foundry:wave2",
        {
            "provider": "foundry",
            "kind": "chat",
            "provider_model": model,
            "protocol": protocol,
        },
    )


def _native_client(handler) -> FoundryChatClient:
    upstream = FoundryChatClient(base_url=FOUNDRY_BASE_URL, token=FOUNDRY_TOKEN)
    upstream.litellm_transport = httpx.MockTransport(handler)
    return upstream


def _legacy_client(handler) -> FoundryChatClient:
    upstream = FoundryChatClient(base_url=FOUNDRY_BASE_URL, token=FOUNDRY_TOKEN)
    upstream.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return upstream


def _make_app(upstream: FoundryChatClient, *, accounting=None):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=lambda: upstream,
        cost_accounting_factory=lambda: accounting,
    )


def _responses_output(text: str = "ok") -> list[dict[str, Any]]:
    return [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}]


def _nonstream_payload(protocol: str) -> dict[str, Any]:
    if protocol == OPENAI_CHAT:
        return openai_chat_completion_payload()
    if protocol in {OPENAI_RESPONSES, XAI_RESPONSES}:
        return responses_payload(output=_responses_output())
    if protocol == ANTHROPIC_MESSAGES:
        return anthropic_message_payload()
    return gemini_generate_content_payload()


def _data(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _openai_chat_stream() -> bytes:
    return b"".join(
        [
            _data({"choices": [{"delta": {"role": "assistant", "content": "he"}, "finish_reason": None}]}),
            _data({"choices": [{"delta": {"content": "llo"}, "finish_reason": None}]}),
            _data({
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }),
            b"data: [DONE]\n\n",
        ]
    )


def _responses_stream() -> bytes:
    terminal = responses_payload(output=_responses_output("hello"))
    created = {**terminal, "status": "in_progress"}
    return b"".join(
        [
            sse_bytes("response.created", {"sequence_number": 1, "response": created}),
            sse_bytes("response.output_text.delta", {"delta": "hello", "item_id": "msg_1", "output_index": 0, "content_index": 0}),
            sse_bytes("response.completed", {"sequence_number": 2, "response": terminal}),
        ]
    )


def _google_stream() -> bytes:
    first = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "he"}]}, "index": 0}],
    }
    terminal = gemini_generate_content_payload("llo")
    return _data(first) + _data(terminal)


def _stream_payload(protocol: str) -> bytes:
    if protocol == OPENAI_CHAT:
        return _openai_chat_stream()
    if protocol in {OPENAI_RESPONSES, XAI_RESPONSES}:
        return _responses_stream()
    if protocol == ANTHROPIC_MESSAGES:
        return anthropic_sse_payload(text="hello")
    return _google_stream()


def _sse_lines(body: str) -> tuple[list[dict[str, Any]], bool]:
    events: list[dict[str, Any]] = []
    done = False
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[len("data: ") :]
        if raw == "[DONE]":
            done = True
        else:
            events.append(json.loads(raw))
    return events, done


def _streamed_text(events: list[dict[str, Any]]) -> str:
    return "".join(
        choice["delta"].get("content", "") or ""
        for event in events
        for choice in event.get("choices", [])
        if isinstance(choice.get("delta"), dict)
    )


def _complex_conversation() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "You are precise."},
        {"role": "user", "content": "Inspect the workspace."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "README.md"},
        {"role": "user", "content": "Summarize the result."},
    ]


def _complex_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
            },
        }
    ]


def _complex_kwargs() -> dict[str, Any]:
    return {
        "max_tokens": 17,
        "temperature": 1.0,
        "top_p": None,
        "stop": None,
        "response_format": None,
        "reasoning_effort": None,
        "tools": _complex_tools(),
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }


def test_litellm_chat_providers_foundry_explicit_opt_in_and_all_exclusion(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    assert litellm_chat_providers() == frozenset()
    assert litellm_chat_provider_enabled("foundry") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    assert litellm_chat_providers() == frozenset({"foundry"})
    assert litellm_chat_provider_enabled("foundry") is True
    assert litellm_chat_provider_enabled("vertex") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry,unknown_future")
    assert litellm_chat_providers() == frozenset({"foundry"})

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "all")
    assert litellm_chat_providers() == frozenset({"openai_compatible", "ollama", "vertex", "jetbrains"})
    assert litellm_chat_provider_enabled("foundry") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "all,foundry")
    assert litellm_chat_provider_enabled("foundry") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "off")
    assert litellm_chat_providers() == frozenset()
    assert litellm_chat_provider_enabled("foundry") is False


@pytest.mark.parametrize("protocol", ALL_PROTOCOLS)
def test_native_nonstream_five_transports_url_auth_usage_and_openai_response(monkeypatch, protocol: str) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, protocol)
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(200, json=_nonstream_payload(protocol))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "foundry:wave2", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 9},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "foundry:wave2"
    assert body["choices"][0]["message"]["content"] == "ok"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert len(captured) == 1
    request, wire = captured[0]
    assert str(request.url) == EXPECTED_URLS[protocol]
    assert request.headers["authorization"] == f"Bearer {FOUNDRY_TOKEN}"
    assert "x-api-key" not in request.headers
    assert "x-goog-api-key" not in request.headers
    if protocol == ANTHROPIC_MESSAGES:
        assert request.headers["anthropic-version"] == "2023-06-01"
    else:
        assert "anthropic-version" not in request.headers
    assert wire.get("stream") is not True
    assert accounting.providers == ["foundry"]
    assert accounting.records == [EXPECTED_USAGE[protocol]]


@pytest.mark.parametrize("protocol", ALL_PROTOCOLS)
def test_native_stream_five_transports_terminal_usage_and_openai_sse_shape(monkeypatch, protocol: str) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, protocol)
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_stream_payload(protocol))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "foundry:wave2", "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    assert _streamed_text(events) == "hello"
    assert any(
        choice.get("finish_reason") == "stop"
        for event in events
        for choice in event.get("choices", [])
    )
    usage_chunks = [event["usage"] for event in events if event.get("choices") == [] and "usage" in event]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["total_tokens"] == EXPECTED_USAGE[protocol].total_tokens
    assert len(captured) == 1
    request, wire = captured[0]
    assert str(request.url) == EXPECTED_STREAM_URLS[protocol]
    assert request.headers["authorization"] == f"Bearer {FOUNDRY_TOKEN}"
    if protocol == ANTHROPIC_MESSAGES:
        assert request.headers["anthropic-version"] == "2023-06-01"
    assert wire.get("stream") is True or protocol == GOOGLE_GENERATE_CONTENT
    assert accounting.records == [EXPECTED_USAGE[protocol]]


@pytest.mark.parametrize("protocol", ALL_PROTOCOLS)
def test_native_complex_wire_body_matches_legacy_serializer_exactly(protocol: str) -> None:
    async def run() -> tuple[dict[str, Any], dict[str, Any], httpx.Request]:
        upstream = FoundryChatClient(base_url=FOUNDRY_BASE_URL, token=FOUNDRY_TOKEN)
        messages = _complex_conversation()
        kwargs = _complex_kwargs()
        expected = upstream._build_request_body(
            protocol=protocol,
            model="foundry-model",
            messages=messages,
            stream=False,
            **kwargs,
        )
        captured: list[tuple[httpx.Request, dict[str, Any]]] = []

        async def responder(request: httpx.Request) -> httpx.Response:
            captured.append((request, json.loads(request.content.decode())))
            return httpx.Response(200, json=_nonstream_payload(protocol))

        upstream.litellm_transport = httpx.MockTransport(responder)
        result = await run_foundry_chat(
            chat_client=upstream,
            resolved_config={"protocol": protocol},
            provider_model="foundry-model",
            accounting=_RecordingAccounting(),
            messages=messages,
            **kwargs,
        )
        return expected, captured[0][1], captured[0][0], result

    expected, wire, request, result = asyncio.run(run())
    assert wire == expected
    assert str(request.url) == EXPECTED_URLS[protocol]
    assert request.headers["authorization"] == f"Bearer {FOUNDRY_TOKEN}"
    assert result["finish_reason"] == "stop"


def test_native_tool_call_stream_preserves_indexed_openai_deltas(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, OPENAI_CHAT)
    wire = b"".join(
        [
            _data({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "bash", "arguments": ""}}]}, "finish_reason": None}]}),
            _data({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"cmd\":"}}]}, "finish_reason": None}]}),
            _data({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"ls\"}"}}]}, "finish_reason": None}]}),
            _data({
                "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }),
            b"data: [DONE]\n\n",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "foundry:wave2",
                "stream": True,
                "messages": [{"role": "user", "content": "ls"}],
                "tools": _complex_tools(),
            },
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    tool_deltas = [
        tool_call
        for event in events
        for choice in event.get("choices", [])
        for tool_call in (choice.get("delta") or {}).get("tool_calls", [])
    ]
    assert tool_deltas[0]["index"] == 0
    assert tool_deltas[0]["id"] == "call_1"
    assert tool_deltas[0]["function"]["name"] == "bash"
    assert "".join(delta.get("function", {}).get("arguments", "") for delta in tool_deltas) == '{"cmd":"ls"}'
    assert any(
        choice.get("finish_reason") == "tool_calls"
        for event in events
        for choice in event.get("choices", [])
    )


@pytest.mark.parametrize("stream", [False, True])
def test_native_upstream_palantir_error_shape_and_token_redaction(monkeypatch, stream: bool) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, OPENAI_CHAT)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "errorCode": "CUSTOM_CLIENT",
                "errorName": "LanguageModelService:LlmHttpClientError",
                "parameters": {
                    "responseBody": (
                        'Optional[{"error":{"message":"bad model for foundry-test-token",'
                        '"type":"invalid_request_error","code":"unsupported_parameter"}}]'
                    )
                },
            },
        )

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "foundry:wave2", "stream": stream, "messages": [{"role": "user", "content": "hi"}]},
        )

    if stream:
        assert response.status_code == 200, response.text
        events, done = _sse_lines(response.text)
        assert done is True
        error = events[0]["error"]
    else:
        assert response.status_code == 400, response.text
        error = response.json()["error"]
    assert error["message"] == "bad model for [redacted]"
    assert error["code"] == "unsupported_parameter"
    assert FOUNDRY_TOKEN not in response.text


def test_native_google_reasoning_override_rejected_before_transport(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, GOOGLE_GENERATE_CONTENT)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=gemini_generate_content_payload())

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "foundry:wave2",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "high",
            },
        )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "unsupported_parameter"
    assert calls == 0


class _HangingSseStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self):
        yield _data({"choices": [{"delta": {"role": "assistant", "content": "he"}, "finish_reason": None}]})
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
        events = iter_foundry_chat_events(
            chat_client=upstream,
            resolved_config={"protocol": OPENAI_CHAT},
            provider_model="foundry-model",
            accounting=accounting,
            messages=[{"role": "user", "content": "hi"}],
        )
        first = await anext(events)
        assert first["delta_text"] == "he"
        await events.aclose()
        assert byte_stream.closed is True
        assert accounting.records == [None]

    asyncio.run(run())


@pytest.mark.parametrize("flag", [None, "off", "openai_compatible,vertex"])
def test_flag_off_or_other_providers_preserve_legacy_transport(monkeypatch, flag: str | None) -> None:
    if flag is None:
        monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    else:
        monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", flag)
    _register_alias(monkeypatch, OPENAI_CHAT)
    legacy_calls = 0
    native_calls = 0

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal legacy_calls
        legacy_calls += 1
        return httpx.Response(200, json=openai_chat_completion_payload())

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(500, json={"error": {"message": "native transport must not be used"}})

    upstream = _legacy_client(legacy_handler)
    upstream.litellm_transport = httpx.MockTransport(native_handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "foundry:wave2", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    assert legacy_calls == 1
    assert native_calls == 0
    asyncio.run(upstream.close())


def test_native_openai_protocol_preserves_arbitrary_fixed_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, OPENAI_CHAT)
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=openai_chat_completion_payload())

    upstream = FoundryChatClient(base_url="https://foundry.test/custom/chat", token=FOUNDRY_TOKEN)
    upstream.litellm_transport = httpx.MockTransport(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "foundry:wave2", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    assert str(captured[0].url) == "https://foundry.test/custom/chat"
    assert captured[0].headers["authorization"] == f"Bearer {FOUNDRY_TOKEN}"


def test_flag_on_uses_native_transport_not_legacy_transport(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, OPENAI_CHAT)
    legacy_calls = 0
    native_calls = 0

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal legacy_calls
        legacy_calls += 1
        return httpx.Response(500, json={"error": {"message": "legacy transport must not be used"}})

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(200, json=openai_chat_completion_payload())

    upstream = _legacy_client(legacy_handler)
    upstream.litellm_transport = httpx.MockTransport(native_handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "foundry:wave2", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    assert legacy_calls == 0
    assert native_calls == 1
    asyncio.run(upstream.close())


def _tool_call() -> dict[str, Any]:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"},
    }


def _tool_nonstream_payload(protocol: str) -> dict[str, Any]:
    if protocol == OPENAI_CHAT:
        return openai_chat_completion_payload(tool_calls=[_tool_call()])
    if protocol in {OPENAI_RESPONSES, XAI_RESPONSES}:
        return responses_payload(
            output=[{"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{\"cmd\":\"ls\"}"}]
        )
    if protocol == ANTHROPIC_MESSAGES:
        return {
            "id": "msg_tool",
            "type": "message",
            "role": "assistant",
            "model": "foundry-model",
            "content": [{"type": "tool_use", "id": "call_1", "name": "bash", "input": {"cmd": "ls"}}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 7},
        }
    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"functionCall": {"id": "call_1", "name": "bash", "args": {"cmd": "ls"}}}],
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13},
    }


@pytest.mark.parametrize("protocol", ALL_PROTOCOLS)
def test_native_nonstream_tool_response_normalized_for_five_transports(monkeypatch, protocol: str) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, protocol)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_tool_nonstream_payload(protocol))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "foundry:wave2",
                "messages": [{"role": "user", "content": "list files"}],
                "tools": _complex_tools(),
                "tool_choice": "auto",
            },
        )

    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    tool_call = choice["message"]["tool_calls"][0]
    assert tool_call["id"] == "call_1"
    assert tool_call["type"] == "function"
    assert tool_call["function"]["name"] == "bash"
    assert json.loads(tool_call["function"]["arguments"]) == {"cmd": "ls"}


def _anthropic_tool_stream() -> bytes:
    message_start = {
        "id": "msg_stream",
        "type": "message",
        "role": "assistant",
        "model": "foundry-model",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 1},
    }
    return b"".join(
        [
            sse_bytes("message_start", {"message": message_start}),
            sse_bytes("content_block_start", {"index": 0, "content_block": {"type": "tool_use", "id": "call_1", "name": "bash", "input": {}}}),
            sse_bytes("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"cmd\":"}}),
            sse_bytes("content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": "\"ls\"}"}}),
            sse_bytes("content_block_stop", {"index": 0}),
            sse_bytes("message_delta", {"delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 7}}),
            sse_bytes("message_stop", {}),
        ]
    )


def _responses_tool_stream() -> bytes:
    terminal = responses_payload(
        output=[{"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{\"cmd\":\"ls\"}"}]
    )
    return b"".join(
        [
            sse_bytes("response.output_item.added", {"output_index": 0, "item": {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": ""}}),
            sse_bytes("response.function_call_arguments.delta", {"call_id": "call_1", "output_index": 0, "delta": "{\"cmd\":"}),
            sse_bytes("response.function_call_arguments.delta", {"call_id": "call_1", "output_index": 0, "delta": "\"ls\"}"}),
            sse_bytes("response.completed", {"sequence_number": 2, "response": terminal}),
        ]
    )


def _google_tool_stream() -> bytes:
    return _data(_tool_nonstream_payload(GOOGLE_GENERATE_CONTENT))


def _tool_stream_payload(protocol: str) -> bytes:
    if protocol == OPENAI_CHAT:
        return b"".join(
            [
                _data({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "bash", "arguments": ""}}]}, "finish_reason": None}]}),
                _data({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"cmd\":"}}]}, "finish_reason": None}]}),
                _data({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"ls\"}"}}]}, "finish_reason": None}]}),
                _data({
                    "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                }),
                b"data: [DONE]\n\n",
            ]
        )
    if protocol in {OPENAI_RESPONSES, XAI_RESPONSES}:
        return _responses_tool_stream()
    if protocol == ANTHROPIC_MESSAGES:
        return _anthropic_tool_stream()
    return _google_tool_stream()


@pytest.mark.parametrize("protocol", ALL_PROTOCOLS)
def test_native_stream_tool_calls_normalized_for_five_transports(monkeypatch, protocol: str) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, protocol)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_tool_stream_payload(protocol))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "foundry:wave2",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "list files"}],
                "tools": _complex_tools(),
                "tool_choice": "auto",
            },
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    tool_deltas = [
        tool_call
        for event in events
        for choice in event.get("choices", [])
        for tool_call in (choice.get("delta") or {}).get("tool_calls", [])
    ]
    assert tool_deltas, response.text
    assert tool_deltas[0]["index"] == 0
    assert any(delta.get("id") == "call_1" for delta in tool_deltas)
    assert any(delta.get("function", {}).get("name") == "bash" for delta in tool_deltas)
    arguments = "".join(delta.get("function", {}).get("arguments", "") for delta in tool_deltas)
    assert json.loads(arguments) == {"cmd": "ls"}
    assert any(
        choice.get("finish_reason") == "tool_calls"
        for event in events
        for choice in event.get("choices", [])
    )


def test_native_openai_stream_accepts_eof_without_done_marker(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "foundry")
    _register_alias(monkeypatch, OPENAI_CHAT)
    wire = b"".join(
        [
            _data({"choices": [{"delta": {"role": "assistant", "content": "he"}, "finish_reason": None}]}),
            _data({
                "choices": [{"delta": {"content": "llo"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "foundry:wave2",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    assert _streamed_text(events) == "hello"
    assert any(event.get("choices") == [] and event.get("usage", {}).get("total_tokens") == 5 for event in events)


def test_native_openai_and_xai_transport_specific_request_quirks(monkeypatch) -> None:
    async def run() -> tuple[dict[str, Any], dict[str, Any]]:
        captured: dict[str, dict[str, Any]] = {}

        async def responder(request: httpx.Request) -> httpx.Response:
            protocol = "xai" if "/xai/" in str(request.url) else "openai"
            captured[protocol] = json.loads(request.content.decode())
            payload = responses_payload(output=_responses_output()) if protocol == "xai" else openai_chat_completion_payload()
            return httpx.Response(200, json=payload)

        openai_upstream = FoundryChatClient(base_url=FOUNDRY_BASE_URL, token=FOUNDRY_TOKEN)
        openai_upstream.litellm_transport = httpx.MockTransport(responder)
        await run_foundry_chat(
            chat_client=openai_upstream,
            resolved_config={"protocol": OPENAI_CHAT},
            provider_model="foundry-model",
            accounting=_RecordingAccounting(),
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=17,
            temperature=0.2,
        )

        xai_upstream = FoundryChatClient(base_url=FOUNDRY_BASE_URL, token=FOUNDRY_TOKEN)
        xai_upstream.litellm_transport = httpx.MockTransport(responder)
        await run_foundry_chat(
            chat_client=xai_upstream,
            resolved_config={"protocol": XAI_RESPONSES},
            provider_model="foundry-model",
            accounting=_RecordingAccounting(),
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=17,
            reasoning_effort="max",
        )
        return captured["openai"], captured["xai"]

    openai_wire, xai_wire = asyncio.run(run())
    assert openai_wire["max_completion_tokens"] == 17
    assert "max_tokens" not in openai_wire
    assert "temperature" not in openai_wire
    assert xai_wire["max_output_tokens"] == 17
    assert xai_wire["reasoning"] == {"effort": "xhigh"}
