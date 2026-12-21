"""Wave 2C Vertex LiteLLM native chat migration tests."""

from __future__ import annotations

import asyncio
import json

import google.auth
import httpx
import pytest
from fastapi.testclient import TestClient

import openai_compatible_bridge.providers.vertex as vertex_mod
from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting, NormalizedUsage
from openai_compatible_bridge.core.features import litellm_chat_provider_enabled, litellm_chat_providers
from openai_compatible_bridge.litellm_vertex import iter_vertex_chat_events, run_vertex_chat
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.vertex import VertexChatClient

ADC_TOKEN = "wave2-adc-token"
ADC_PROJECT = "wave2-adc-project"


class _FakeAdcCredentials:
    token = ADC_TOKEN
    expired = False
    valid = True

    def refresh(self, request) -> None:
        return None


@pytest.fixture(autouse=True)
def fake_adc(monkeypatch):
    monkeypatch.setattr(vertex_mod, "VERTEX_PROJECT", None)
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (_FakeAdcCredentials(), ADC_PROJECT))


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


def _make_app(vertex_client, *, accounting=None):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=lambda: vertex_client,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        cost_accounting_factory=lambda: accounting,
    )


def _native_client(handler) -> VertexChatClient:
    client = VertexChatClient()
    client.litellm_transport = httpx.MockTransport(handler)
    return client


def _register_generate_alias(monkeypatch, **overrides) -> dict:
    cfg = {
        "api": "generateContent",
        "kind": "chat",
        "location": "us-central1",
        "vertex_model": "gemini-2.5-flash",
        "thinking_budget": 0,
    }
    cfg.update(overrides)
    monkeypatch.setitem(vertex_mod.MODEL_REGISTRY, "wave2:gemini", cfg)
    return cfg


def _register_openapi_alias(monkeypatch, **overrides) -> dict:
    cfg = {
        "api": "openapiChatCompletions",
        "kind": "chat",
        "location": "global",
        "openapi_model": "google/gemma-wave2-maas",
    }
    cfg.update(overrides)
    monkeypatch.setitem(vertex_mod.MODEL_REGISTRY, "wave2:maas", cfg)
    return cfg


def _generate_payload(*, text: str = "native ok", thoughts_token_count: int | None = None) -> dict:
    usage_metadata = {"promptTokenCount": 4, "candidatesTokenCount": 6, "totalTokenCount": 10}
    if thoughts_token_count is not None:
        usage_metadata["thoughtsTokenCount"] = thoughts_token_count
    return {
        "candidates": [
            {"content": {"parts": [{"text": text}], "role": "model"}, "finishReason": "STOP"}
        ],
        "usageMetadata": usage_metadata,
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


def test_litellm_chat_providers_vertex_flag_parse_default_off_and_all(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    assert litellm_chat_providers() == frozenset()
    assert litellm_chat_provider_enabled("vertex") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    assert litellm_chat_providers() == frozenset({"vertex"})
    assert litellm_chat_provider_enabled("vertex") is True
    assert litellm_chat_provider_enabled("ollama") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "all")
    assert litellm_chat_providers() == frozenset({"openai_compatible", "ollama", "vertex", "jetbrains"})
    assert litellm_chat_provider_enabled("jetbrains") is True

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "off")
    assert litellm_chat_providers() == frozenset()


def test_native_generate_content_nonstream_wire_contract_and_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_generate_alias(monkeypatch)
    captured: list[httpx.Request] = []
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_generate_payload())

    upstream = _native_client(handler)
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {
            "item": {
                "$id": "#item",
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }
        },
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/item"}},
        "required": ["item"],
    }
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "wave2:gemini",
                "messages": [
                    {"role": "system", "content": "system rule"},
                    {"role": "user", "content": "hello"},
                ],
                "max_tokens": 17,
                "temperature": 0.2,
                "top_p": 0.8,
                "stop": ["END"],
                "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "native ok"
    assert response.json()["usage"] == {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}
    assert len(captured) == 1
    request = captured[0]
    assert request.url.path.endswith("/publishers/google/models/gemini-2.5-flash:generateContent")
    assert request.headers.get("authorization") == f"Bearer {ADC_TOKEN}"
    body = json.loads(request.content.decode())
    assert body["systemInstruction"] == {"parts": [{"text": "system rule"}]}
    assert "system_instruction" not in body
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]
    generation = body["generationConfig"]
    assert generation["maxOutputTokens"] == 17
    assert generation["temperature"] == 0.2
    assert generation["topP"] == 0.8
    assert generation["stopSequences"] == ["END"]
    assert generation["thinkingConfig"] == {"thinkingBudget": 0}
    assert generation["responseMimeType"] == "application/json"
    response_schema = generation["responseJsonSchema"]
    assert "$schema" not in response_schema
    assert "$defs" not in response_schema
    item = response_schema["properties"]["item"]
    assert "$ref" not in item
    assert "$id" not in item
    assert item["properties"]["name"] == {"type": "string"}
    assert accounting.providers == ["vertex"]
    assert accounting.records == [NormalizedUsage(prompt_tokens=4, completion_tokens=6, total_tokens=10)]


def test_native_generate_content_replays_thought_signature_state() -> None:
    async def run() -> None:
        captured: list[dict] = []
        payloads = iter([
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {"name": "wave2_thought_tool", "args": {"city": "Seoul"}},
                                    "thoughtSignature": "sig-wave2",
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3},
            },
            _generate_payload(text="followup ok", thoughts_token_count=5),
        ])

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode()))
            return httpx.Response(200, json=next(payloads))

        upstream = _native_client(handler)
        try:
            first = await run_vertex_chat(
                chat_client=upstream,
                resolved_config={"api": "generateContent", "location": "us-central1"},
                provider_model="gemini-2.5-flash",
                accounting=DisabledCostAccounting(),
                messages=[{"role": "user", "content": "weather?"}],
                tools=[{"type": "function", "function": {"name": "wave2_thought_tool", "parameters": {"type": "object"}}}],
            )
            assert first["tool_calls"]
            call = first["tool_calls"][0]
            assert call["function"]["name"] == "wave2_thought_tool"
            second = await run_vertex_chat(
                chat_client=upstream,
                resolved_config={"api": "generateContent", "location": "us-central1"},
                provider_model="gemini-2.5-flash",
                accounting=DisabledCostAccounting(),
                messages=[
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": call["id"], "content": "{\"temp\": 20}"},
                ],
            )
            assert second["text"] == "followup ok"
            assert second["usage"] == {
                "prompt_tokens": 4,
                "completion_tokens": 6,
                "total_tokens": 10,
                "completion_tokens_details": {"reasoning_tokens": 5},
            }
        finally:
            await upstream.close()

        replay_parts = captured[1]["contents"][1]["parts"]
        function_parts = [part for part in replay_parts if "functionCall" in part]
        assert function_parts
        assert function_parts[0]["thoughtSignature"] == "sig-wave2"
        assert function_parts[0]["functionCall"]["name"] == "wave2_thought_tool"
        tool_response_part = captured[1]["contents"][2]["parts"][0]
        assert tool_response_part["functionResponse"]["name"] == "wave2_thought_tool"

    asyncio.run(run())


def test_native_openapi_chat_completions_maas_adapter_contract(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_openapi_alias(monkeypatch)
    captured: list[httpx.Request] = []
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "maas ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
            },
        )

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "wave2:maas",
                "messages": [{"role": "user", "content": "hello maas"}],
                "max_tokens": 9,
                "response_format": {"type": "json_object"},
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "maas ok"
    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == (
        f"https://aiplatform.googleapis.com/v1/projects/{ADC_PROJECT}/locations/global/"
        "endpoints/openapi/chat/completions"
    )
    assert request.headers.get("authorization") == f"Bearer {ADC_TOKEN}"
    body = json.loads(request.content.decode())
    assert body == {
        "model": "google/gemma-wave2-maas",
        "messages": [{"role": "user", "content": "hello maas"}],
        "stream": False,
        "max_tokens": 9,
        "response_format": {"type": "json_object"},
    }
    assert accounting.providers == ["vertex"]
    assert accounting.records == [NormalizedUsage(prompt_tokens=3, completion_tokens=5, total_tokens=8)]


def test_native_generate_content_stream_contract_and_thought_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_generate_alias(monkeypatch)
    captured: list[httpx.Request] = []
    accounting = _RecordingAccounting()
    wire = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"he"}],"role":"model"}}]}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"text":"llo"}],"role":"model"},"finishReason":"STOP"}],'
        b'"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"thoughtsTokenCount":5,"totalTokenCount":8}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "wave2:gemini",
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
    finish_events = [
        choice.get("finish_reason")
        for event in events
        for choice in event.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert finish_events == ["stop"]
    usage_chunks = [event["usage"] for event in events if event.get("choices") == [] and "usage" in event]
    assert usage_chunks == [{"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 8}]
    assert len(captured) == 1
    assert captured[0].url.path.endswith("/publishers/google/models/gemini-2.5-flash:streamGenerateContent")
    assert captured[0].url.query == b"alt=sse"
    assert accounting.records == [NormalizedUsage(prompt_tokens=1, completion_tokens=7, total_tokens=8)]


def test_native_generate_content_prompt_feedback_block_returns_content_filter(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_generate_alias(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
            "usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3},
        })

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "wave2:gemini", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "content_filter"
    assert choice["message"]["content"] == ""


def test_native_stream_prompt_feedback_block_returns_content_filter(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_generate_alias(monkeypatch)
    wire = (
        b'data: {"promptFeedback":{"blockReason":"SAFETY"},'
        b'"usageMetadata":{"promptTokenCount":3,"totalTokenCount":3}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "wave2:gemini", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    finish_reasons = [
        choice.get("finish_reason")
        for event in events
        for choice in event.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert finish_reasons == ["content_filter"]
    assert not any("error" in event for event in events)


def test_native_stream_midstream_error_chunk_returns_sse_error(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_generate_alias(monkeypatch)
    wire = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"he"}],"role":"model"}}]}\n\n'
        b'data: {"error":{"code":500,"message":"internal upstream failure","status":"INTERNAL"}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "wave2:gemini", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    errors = [event["error"] for event in events if "error" in event]
    assert len(errors) == 1
    assert errors[0]["code"] == "INTERNAL"
    assert "internal upstream failure" in errors[0]["message"]
    assert not any(
        choice.get("finish_reason") == "stop"
        for event in events
        for choice in event.get("choices", [])
    )


@pytest.mark.parametrize("stream", [False, True])
def test_native_upstream_error_status_code_and_adc_token_redaction(monkeypatch, stream: bool) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_generate_alias(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={"error": {"code": 403, "message": f"denied for {ADC_TOKEN}", "status": "PERMISSION_DENIED"}},
        )

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "wave2:gemini", "stream": stream, "messages": [{"role": "user", "content": "hi"}]},
        )

    if stream:
        assert response.status_code == 200, response.text
        events, done = _sse_lines(response.text)
        assert done is True
        error = events[0]["error"]
    else:
        assert response.status_code == 403, response.text
        error = response.json()["error"]
    assert error["message"] == "denied for [redacted]"
    assert error["code"] == "PERMISSION_DENIED"
    assert ADC_TOKEN not in response.text


def test_native_adc_failure_preserves_legacy_auth_error(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "vertex")
    _register_generate_alias(monkeypatch)

    def raise_no_adc(scopes=None):
        raise RuntimeError("no adc")

    monkeypatch.setattr(google.auth, "default", raise_no_adc)
    upstream = _native_client(lambda request: httpx.Response(200, json=_generate_payload()))
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "wave2:gemini", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "vertex_auth_unavailable"


class _HangingSseStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self):
        yield b'data: {"candidates":[{"content":{"parts":[{"text":"he"}],"role":"model"}}]}\n\n'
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
            events = iter_vertex_chat_events(
                chat_client=upstream,
                resolved_config={"api": "generateContent", "location": "us-central1"},
                provider_model="gemini-2.5-flash",
                accounting=accounting,
                messages=[{"role": "user", "content": "hi"}],
            )
            first = await anext(events)
            assert first == {"delta_text": "he", "finish_reason": None, "usage": None}
            await events.aclose()
            assert byte_stream.closed is True
            assert accounting.records == [None]
        finally:
            await upstream.close()

    asyncio.run(run())


def test_legacy_fallback_when_vertex_flag_disabled(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    _register_generate_alias(monkeypatch)
    legacy_hits: list[httpx.Request] = []
    native_hits: list[httpx.Request] = []

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        legacy_hits.append(request)
        return httpx.Response(200, json=_generate_payload(text="legacy ok", thoughts_token_count=5))

    def native_handler(request: httpx.Request) -> httpx.Response:
        native_hits.append(request)
        return httpx.Response(500, json={"error": {"message": "native must not run"}})

    upstream = VertexChatClient()
    upstream.http = httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler))
    upstream.litellm_transport = httpx.MockTransport(native_handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "wave2:gemini", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "legacy ok"
    assert response.json()["usage"] == {
        "prompt_tokens": 4,
        "completion_tokens": 6,
        "total_tokens": 10,
        "completion_tokens_details": {"reasoning_tokens": 5},
    }
    assert len(legacy_hits) == 1
    assert native_hits == []


def test_native_stream_with_tools_uses_buffered_generate_content_contract() -> None:
    async def run() -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"functionCall": {"name": "wave2_stream_tool", "args": {"x": 1}}}
                                ],
                                "role": "model",
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3, "thoughtsTokenCount": 5, "totalTokenCount": 5},
                },
            )

        upstream = _native_client(handler)
        try:
            events = [
                event
                async for event in iter_vertex_chat_events(
                    chat_client=upstream,
                    resolved_config={"api": "generateContent", "location": "us-central1"},
                    provider_model="gemini-2.5-flash",
                    accounting=DisabledCostAccounting(),
                    messages=[{"role": "user", "content": "call a tool"}],
                    tools=[{"type": "function", "function": {"name": "wave2_stream_tool", "parameters": {"type": "object"}}}],
                )
            ]
        finally:
            await upstream.close()

        assert len(captured) == 1
        assert captured[0].url.path.endswith(":generateContent")
        assert "streamGenerateContent" not in captured[0].url.path
        assert len(events) == 1
        assert events[0]["finish_reason"] == "tool_calls"
        assert events[0]["delta_tool_calls"][0]["function"]["name"] == "wave2_stream_tool"
        assert events[0]["usage"] == {
            "prompt_tokens": 2,
            "completion_tokens": 3,
            "total_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 5},
        }

    asyncio.run(run())


def test_native_openapi_stream_is_buffered_openai_chat_completions_call() -> None:
    async def run() -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "maas stream ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
                },
            )

        upstream = _native_client(handler)
        try:
            events = [
                event
                async for event in iter_vertex_chat_events(
                    chat_client=upstream,
                    resolved_config={
                        "api": "openapiChatCompletions",
                        "location": "global",
                        "openapi_model": "google/gemma-wave2-maas",
                    },
                    provider_model="wave2:maas",
                    accounting=DisabledCostAccounting(),
                    messages=[{"role": "user", "content": "stream please"}],
                )
            ]
        finally:
            await upstream.close()

        assert len(captured) == 1
        assert captured[0].url.path.endswith("/endpoints/openapi/chat/completions")
        body = json.loads(captured[0].content.decode())
        assert body["stream"] is False
        assert events == [
            {
                "delta_text": "maas stream ok",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
            }
        ]

    asyncio.run(run())
