"""Wave 2 JetBrains native chat migration tests."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import openai_compatible_bridge.providers.vertex as vertex
from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting
from openai_compatible_bridge.core.features import litellm_chat_provider_enabled, litellm_chat_providers
from openai_compatible_bridge.litellm_jetbrains import iter_jetbrains_chat_events, run_jetbrains_chat
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient
from test_wave0_spike_helpers import (
    ChunkedSseStream,
    anthropic_message_payload,
    anthropic_sse_payload,
    gemini_generate_content_payload,
    responses_payload,
    sse_bytes,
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


def _make_app(jetbrains_client: JetBrainsChatClient, accounting=None):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jetbrains_client,
        cost_accounting_factory=lambda: accounting,
    )


def _register_alias(monkeypatch, *, key: str, provider_model: str, protocol: str) -> None:
    monkeypatch.setitem(
        vertex.MODEL_REGISTRY,
        key,
        {"provider": "jetbrains", "kind": "chat", "provider_model": provider_model, "protocol": protocol},
    )


def _native_jb(handler, **kwargs) -> JetBrainsChatClient:
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token", **kwargs)
    jb.litellm_transport = httpx.MockTransport(handler)
    return jb


def _tooling() -> tuple[list[dict[str, Any]], str]:
    return [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "look up facts",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            },
        }
    ], "required"


def _chat_request(**overrides) -> dict[str, Any]:
    tools, tool_choice = _tooling()
    payload: dict[str, Any] = {
        "model": "wave2jb:test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 17,
        "reasoning_effort": "high",
        "tools": tools,
        "tool_choice": tool_choice,
    }
    payload.update(overrides)
    return payload


def _responses_text_output(text: str) -> list[dict[str, Any]]:
    return [{"type": "message", "content": [{"type": "output_text", "text": text}]}]


def _responses_text_sse(text: str) -> bytes:
    terminal = responses_payload(model="upstream-model")
    terminal["usage"] = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    return b"".join(
        [
            sse_bytes("response.output_text.delta", {"delta": text}),
            sse_bytes("response.completed", {"response": terminal}),
        ]
    )


def _google_text_sse(text: str) -> bytes:
    first = {"candidates": [{"content": {"parts": [{"text": text}], "role": "model"}}]}
    terminal = {
        "candidates": [{"content": {"parts": [{"text": ""}], "role": "model"}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
    }
    return b"".join(
        [
            f"data: {json.dumps(first, separators=(',', ':'))}\n\n".encode(),
            f"data: {json.dumps(terminal, separators=(',', ':'))}\n\n".encode(),
        ]
    )


def _run_nonstream(
    monkeypatch,
    *,
    protocol: str,
    provider_model: str,
    upstream_payload: dict[str, Any],
    request: dict[str, Any] | None = None,
    jb_kwargs: dict[str, Any] | None = None,
):
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "jetbrains")
    _register_alias(monkeypatch, key="wave2jb:test", provider_model=provider_model, protocol=protocol)
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []
    accounting = _RecordingAccounting()

    def handler(upstream_request: httpx.Request) -> httpx.Response:
        captured.append((upstream_request, json.loads(upstream_request.content.decode())))
        return httpx.Response(200, json=upstream_payload, request=upstream_request)

    jb = _native_jb(handler, **(jb_kwargs or {}))
    try:
        with TestClient(_make_app(jb, accounting)) as client:
            response = client.post("/v1/chat/completions", json=request or _chat_request())
    finally:
        asyncio.run(jb.close())
    return response, captured, accounting


def _run_stream(
    monkeypatch,
    *,
    protocol: str,
    provider_model: str,
    upstream_sse: bytes,
    request: dict[str, Any] | None = None,
):
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "jetbrains")
    _register_alias(monkeypatch, key="wave2jb:test", provider_model=provider_model, protocol=protocol)
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []
    accounting = _RecordingAccounting()

    def handler(upstream_request: httpx.Request) -> httpx.Response:
        captured.append((upstream_request, json.loads(upstream_request.content.decode())))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=upstream_sse,
            request=upstream_request,
        )

    jb = _native_jb(handler)
    try:
        stream_request = request or _chat_request(stream=True, stream_options={"include_usage": True})
        with TestClient(_make_app(jb, accounting)) as client:
            response = client.post("/v1/chat/completions", json=stream_request)
    finally:
        asyncio.run(jb.close())
    return response, captured, accounting


def _sse_json_events(text: str) -> list[dict[str, Any]]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[len("data: "):]))
    return events


def test_litellm_chat_providers_flag_defaults_csv_all_and_off(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    assert litellm_chat_providers() == frozenset()
    assert not litellm_chat_provider_enabled("jetbrains")

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "jetbrains")
    assert litellm_chat_provider_enabled("jetbrains")
    assert not litellm_chat_provider_enabled("vertex")

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "all")
    assert litellm_chat_providers() == frozenset({"openai_compatible", "ollama", "vertex", "jetbrains"})
    assert litellm_chat_provider_enabled("jetbrains")

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "off")
    assert litellm_chat_providers() == frozenset()
    assert not litellm_chat_provider_enabled("jetbrains")


def test_native_openai_responses_nonstream_wire_headers_tools_reasoning_usage(monkeypatch) -> None:
    response, captured, accounting = _run_nonstream(
        monkeypatch,
        protocol="openai_responses",
        provider_model="gpt-wave2",
        upstream_payload=responses_payload(model="gpt-wave2", output=_responses_text_output("openai ok")),
        request=_chat_request(parallel_tool_calls=False),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "openai ok"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    assert len(captured) == 1
    upstream_request, upstream_body = captured[0]
    assert str(upstream_request.url) == "https://grazie.test/v1/responses"
    headers = dict(upstream_request.headers)
    assert headers["authorization"] == "Bearer jb-token"
    assert headers["x-llm-model"] == "openai"
    assert headers["x-keep-path"] == "true"
    assert headers["grazie-agent"] == '{"name":"junie:cli","version":" "}'
    assert "x-api-key" not in headers
    assert upstream_body["model"] == "gpt-wave2"
    assert upstream_body["input"] == [{"role": "user", "content": "hi"}]
    assert upstream_body["stream"] is False
    assert upstream_body["max_output_tokens"] == 17
    assert upstream_body["reasoning"] == {"effort": "high"}
    assert upstream_body["include"] == ["reasoning.encrypted_content"]
    assert upstream_body["parallel_tool_calls"] is False
    assert upstream_body["tool_choice"] == "required"
    assert upstream_body["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "description": "look up facts",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        }
    ]
    assert accounting.providers == ["jetbrains"]
    assert accounting.records[0].prompt_tokens == 3
    assert accounting.records[0].completion_tokens == 2


def test_native_xai_responses_nonstream_uses_grok_headers_without_encrypted_include(monkeypatch) -> None:
    response, captured, accounting = _run_nonstream(
        monkeypatch,
        protocol="xai_responses",
        provider_model="grok-wave2",
        upstream_payload=responses_payload(model="grok-wave2", output=_responses_text_output("xai ok")),
        request=_chat_request(parallel_tool_calls=False),
    )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "xai ok"
    upstream_request, upstream_body = captured[0]
    assert str(upstream_request.url) == "https://grazie.test/v1/responses"
    headers = dict(upstream_request.headers)
    assert headers["x-llm-model"] == "grok"
    assert headers["authorization"] == "Bearer jb-token"
    assert upstream_body["model"] == "grok-wave2"
    assert upstream_body["reasoning"] == {"effort": "high"}
    assert upstream_body["parallel_tool_calls"] is False
    assert upstream_body["tool_choice"] == "required"
    assert upstream_body["tools"][0]["name"] == "lookup"
    assert "include" not in upstream_body
    assert accounting.providers == ["jetbrains"]


def test_native_anthropic_nonstream_wire_adaptive_reasoning_tools_and_usage(monkeypatch) -> None:
    upstream_payload = anthropic_message_payload(model="claude-sonnet-5-6", text="anthropic ok")
    upstream_payload["usage"] = {"input_tokens": 3, "output_tokens": 2}
    response, captured, accounting = _run_nonstream(
        monkeypatch,
        protocol="anthropic_messages",
        provider_model="claude-sonnet-5-6",
        upstream_payload=upstream_payload,
    )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "anthropic ok"
    assert response.json()["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    upstream_request, upstream_body = captured[0]
    assert str(upstream_request.url) == "https://grazie.test/v1/messages"
    headers = dict(upstream_request.headers)
    assert headers["x-llm-model"] == "anthropic"
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["anthropic-beta"] == "thinking-binding-controls-2026-08-01"
    assert headers["authorization"] == "Bearer jb-token"
    assert "x-api-key" not in headers
    assert upstream_body["model"] == "claude-sonnet-5-6"
    assert upstream_body["stream"] is False
    assert upstream_body["max_tokens"] == 17
    assert upstream_body["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    assert upstream_body["output_config"] == {"effort": "high"}
    assert upstream_body["tool_choice"] == {"type": "any"}
    assert upstream_body["tools"] == [
        {
            "name": "lookup",
            "description": "look up facts",
            "input_schema": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        }
    ]
    assert "parallel_tool_calls" not in upstream_body
    assert accounting.providers == ["jetbrains"]


def test_native_google_nonstream_wire_thinking_tools_and_usage(monkeypatch) -> None:
    response, captured, accounting = _run_nonstream(
        monkeypatch,
        protocol="google_generate_content",
        provider_model="gemini-wave2",
        upstream_payload=gemini_generate_content_payload("google ok"),
    )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "google ok"
    assert response.json()["usage"] == {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}
    upstream_request, upstream_body = captured[0]
    assert str(upstream_request.url) == (
        "https://grazie.test/v1beta1/projects/jetbrains-grazie/locations/global/publishers/google/"
        "models/gemini-wave2:generateContent"
    )
    headers = dict(upstream_request.headers)
    assert headers["x-llm-model"] == "google"
    assert headers["x-free-google-api"] == "true"
    assert headers["authorization"] == "Bearer jb-token"
    assert "x-goog-api-key" not in headers
    assert upstream_body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert upstream_body["generationConfig"]["maxOutputTokens"] == 17
    assert upstream_body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}
    assert upstream_body["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}
    assert upstream_body["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "lookup",
                    "description": "look up facts",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                    },
                }
            ]
        }
    ]
    assert accounting.providers == ["jetbrains"]


@pytest.mark.parametrize(
    ("protocol", "provider_model", "upstream_sse", "expected_url", "expected_header"),
    [
        (
            "openai_responses",
            "gpt-wave2",
            _responses_text_sse("hello"),
            "https://grazie.test/v1/responses",
            "openai",
        ),
        (
            "xai_responses",
            "grok-wave2",
            _responses_text_sse("hello"),
            "https://grazie.test/v1/responses",
            "grok",
        ),
        (
            "anthropic_messages",
            "claude-wave2",
            anthropic_sse_payload(model="claude-wave2", text="hello"),
            "https://grazie.test/v1/messages",
            "anthropic",
        ),
        (
            "google_generate_content",
            "gemini-wave2",
            _google_text_sse("hello"),
            "https://grazie.test/v1beta1/projects/jetbrains-grazie/locations/global/publishers/google/models/gemini-wave2:streamGenerateContent?alt=sse",
            "google",
        ),
    ],
)
def test_native_streams_normalize_to_openai_chat_sse_and_terminal_usage(
    monkeypatch,
    protocol: str,
    provider_model: str,
    upstream_sse: bytes,
    expected_url: str,
    expected_header: str,
) -> None:
    response, captured, accounting = _run_stream(
        monkeypatch,
        protocol=protocol,
        provider_model=provider_model,
        upstream_sse=upstream_sse,
    )

    assert response.status_code == 200, response.text
    events = _sse_json_events(response.text)
    text = "".join(
        choice["delta"].get("content", "")
        for event in events
        for choice in event.get("choices", [])
        if isinstance(choice.get("delta"), dict)
    )
    finish_reasons = [
        choice["finish_reason"]
        for event in events
        for choice in event.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    usage_chunks = [event["usage"] for event in events if event.get("choices") == [] and "usage" in event]
    assert text == "hello"
    assert finish_reasons == ["stop"]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["prompt_tokens"] in {3, 11}
    assert usage_chunks[0]["completion_tokens"] in {2, 7}

    assert len(captured) == 1
    upstream_request, upstream_body = captured[0]
    assert str(upstream_request.url) == expected_url
    assert dict(upstream_request.headers)["x-llm-model"] == expected_header
    assert upstream_body["stream"] is True if protocol != "google_generate_content" else "stream" not in upstream_body
    assert upstream_body["model"] == provider_model if protocol != "google_generate_content" else True
    assert accounting.providers == ["jetbrains"]
    assert len(accounting.records) == 1
    assert accounting.records[0] is not None


def test_native_openai_stream_tool_call_events_are_indexed_and_complete(monkeypatch) -> None:
    upstream_sse = b"".join(
        [
            sse_bytes(
                "response.output_item.added",
                {
                    "output_index": 0,
                    "item": {"type": "function_call", "call_id": "call_1", "id": "fc_1", "name": "lookup"},
                },
            ),
            sse_bytes("response.function_call_arguments.delta", {"call_id": "call_1", "delta": "{\"q\":"}),
            sse_bytes("response.function_call_arguments.delta", {"call_id": "call_1", "delta": "\"x\"}"}),
            sse_bytes(
                "response.completed",
                {"response": {**responses_payload(model="gpt-wave2"), "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}}},
            ),
        ]
    )
    response, _, _ = _run_stream(
        monkeypatch,
        protocol="openai_responses",
        provider_model="gpt-wave2",
        upstream_sse=upstream_sse,
    )
    assert response.status_code == 200, response.text
    events = _sse_json_events(response.text)
    tool_deltas = [
        tool_call
        for event in events
        for choice in event.get("choices", [])
        for tool_call in (choice.get("delta") or {}).get("tool_calls", [])
    ]
    assert any(delta.get("id") == "call_1" and delta["function"]["name"] == "lookup" for delta in tool_deltas)
    arguments = "".join((delta.get("function") or {}).get("arguments", "") for delta in tool_deltas)
    assert arguments == '{"q":"x"}'
    assert any(choice.get("finish_reason") == "tool_calls" for event in events for choice in event.get("choices", []))


def test_native_anthropic_stream_tool_use_events_are_indexed_and_complete(monkeypatch) -> None:
    upstream_sse = b"".join(
        [
            sse_bytes("message_start", {"message": {"usage": {"input_tokens": 3, "output_tokens": 1}}}),
            sse_bytes(
                "content_block_start",
                {"index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup"}},
            ),
            sse_bytes("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"q\":"}}),
            sse_bytes("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"x\"}"}}),
            sse_bytes("content_block_stop", {"index": 1}),
            sse_bytes("message_delta", {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 2}}),
            sse_bytes("message_stop", {}),
        ]
    )
    response, _, _ = _run_stream(
        monkeypatch,
        protocol="anthropic_messages",
        provider_model="claude-wave2",
        upstream_sse=upstream_sse,
    )
    assert response.status_code == 200, response.text
    events = _sse_json_events(response.text)
    tool_deltas = [
        tool_call
        for event in events
        for choice in event.get("choices", [])
        for tool_call in (choice.get("delta") or {}).get("tool_calls", [])
    ]
    assert any(delta.get("id") == "toolu_1" and delta["function"]["name"] == "lookup" for delta in tool_deltas)
    arguments = "".join((delta.get("function") or {}).get("arguments", "") for delta in tool_deltas)
    assert arguments == '{"q":"x"}'
    assert any(choice.get("finish_reason") == "tool_calls" for event in events for choice in event.get("choices", []))


def test_native_google_stream_function_call_preserves_thought_signature_shape(monkeypatch) -> None:
    terminal = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {"name": "lookup", "args": {"q": "x"}},
                            "thoughtSignature": "sig-1",
                        }
                    ],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
    }
    upstream_sse = f"data: {json.dumps(terminal, separators=(',', ':'))}\n\n".encode()
    response, _, _ = _run_stream(
        monkeypatch,
        protocol="google_generate_content",
        provider_model="gemini-wave2",
        upstream_sse=upstream_sse,
    )
    assert response.status_code == 200, response.text
    events = _sse_json_events(response.text)
    tool_deltas = [
        tool_call
        for event in events
        for choice in event.get("choices", [])
        for tool_call in (choice.get("delta") or {}).get("tool_calls", [])
    ]
    assert tool_deltas
    assert tool_deltas[0]["function"]["name"] == "lookup"
    assert json.loads(tool_deltas[0]["function"]["arguments"]) == {"q": "x"}
    assert tool_deltas[0]["extra_content"] == {"google": {"thought_signature": "sig-1"}}
    assert any(choice.get("finish_reason") == "tool_calls" for event in events for choice in event.get("choices", []))


def _complex_conversation() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "sys1"},
        {"role": "system", "content": "sys2"},
        {"role": "user", "content": "first"},
        {"role": "user", "content": [{"type": "text", "text": "second"}]},
        {
            "role": "assistant",
            "content": "answer",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
                {"type": "text", "text": "image?"},
            ],
        },
    ]


@pytest.mark.parametrize(
    ("protocol", "provider_model"),
    [
        ("openai_responses", "gpt-wave2"),
        ("xai_responses", "grok-wave2"),
        ("anthropic_messages", "claude-wave2"),
        ("google_generate_content", "gemini-wave2"),
    ],
)
def test_native_complex_wire_body_matches_legacy_serializer_exactly(protocol: str, provider_model: str) -> None:
    async def run() -> None:
        captured: list[dict[str, Any]] = []

        def handler(upstream_request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(upstream_request.content.decode()))
            if protocol in {"openai_responses", "xai_responses"}:
                payload = responses_payload(model=provider_model, output=[])
            elif protocol == "anthropic_messages":
                payload = anthropic_message_payload(model=provider_model, text="")
                payload["content"] = []
            else:
                payload = gemini_generate_content_payload("")
                payload["candidates"][0]["content"]["parts"] = []
            return httpx.Response(200, json=payload, request=upstream_request)

        upstream = _native_jb(handler)
        tools, tool_choice = _tooling()
        response_format = None if protocol == "anthropic_messages" else {"type": "json_object"}
        parallel_tool_calls = True if protocol in {"openai_responses", "xai_responses"} else None
        kwargs = {
            "max_tokens": 33,
            "temperature": 0.2,
            "top_p": 0.8,
            "stop": ["done"],
            "response_format": response_format,
            "reasoning_effort": "high",
            "tools": tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": parallel_tool_calls,
        }
        try:
            await run_jetbrains_chat(
                chat_client=upstream,
                resolved_config={"protocol": protocol},
                provider_model=provider_model,
                accounting=DisabledCostAccounting(),
                messages=_complex_conversation(),
                **kwargs,
            )
            expected = upstream._build_request_body(
                protocol=protocol,
                model=provider_model,
                messages=_complex_conversation(),
                stream=False,
                **kwargs,
            )
            assert len(captured) == 1
            assert captured[0] == expected
        finally:
            await upstream.close()

    asyncio.run(run())


def test_native_jwt_auth_header_contract_and_foreign_key_strip(monkeypatch) -> None:
    response, captured, _ = _run_nonstream(
        monkeypatch,
        protocol="anthropic_messages",
        provider_model="claude-wave2",
        upstream_payload=anthropic_message_payload(model="claude-wave2", text="jwt ok"),
        jb_kwargs={"auth_mode": "jwt"},
    )
    assert response.status_code == 200, response.text
    headers = dict(captured[0][0].headers)
    assert headers["grazie-authenticate-jwt"] == "jb-token"
    assert "authorization" not in headers
    assert "x-api-key" not in headers


def test_native_upstream_auth_error_shape_and_token_redaction(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "jetbrains")
    _register_alias(monkeypatch, key="wave2jb:test", provider_model="gpt-wave2", protocol="openai_responses")

    def handler(upstream_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "bad bearer jb-token", "type": "invalid_api_key"}},
            request=upstream_request,
        )

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/chat/completions", json=_chat_request())
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 401, response.text
    error = response.json()["error"]
    assert error["type"] == "authentication_error"
    assert error["code"] == "invalid_api_key"
    assert "jb-token" not in response.text


def test_native_stream_cancellation_closes_upstream_without_success_usage() -> None:
    async def run() -> None:
        first = sse_bytes("response.output_text.delta", {"delta": "he"})
        byte_stream = ChunkedSseStream([first], hang_after_first=True)

        def handler(upstream_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=byte_stream,
                request=upstream_request,
            )

        upstream = _native_jb(handler)
        accounting = _RecordingAccounting()
        try:
            events = iter_jetbrains_chat_events(
                chat_client=upstream,
                resolved_config={"protocol": "openai_responses"},
                provider_model="gpt-wave2",
                accounting=accounting,
                messages=[{"role": "user", "content": "hi"}],
            )
            initial = await anext(events)
            assert initial["delta_text"] == "he"
            await events.aclose()
            assert byte_stream.closed is True
            assert accounting.records == [None]
        finally:
            await upstream.close()

    asyncio.run(run())


def test_dynamic_jetbrains_prefix_maps_native_model_without_bridge_namespace(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "jetbrains")
    captured: list[tuple[httpx.Request, dict[str, Any]]] = []

    def handler(upstream_request: httpx.Request) -> httpx.Response:
        captured.append((upstream_request, json.loads(upstream_request.content.decode())))
        return httpx.Response(
            200,
            json=responses_payload(model="gpt-dynamic", output=_responses_text_output("dynamic ok")),
            request=upstream_request,
        )

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/chat/completions", json=_chat_request(model="jetbrains:gpt-dynamic"))
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "dynamic ok"
    assert len(captured) == 1
    upstream_request, upstream_body = captured[0]
    assert str(upstream_request.url) == "https://grazie.test/v1/responses"
    assert upstream_body["model"] == "gpt-dynamic"
    assert "bridge-jetbrains" not in upstream_body["model"]
    assert dict(upstream_request.headers)["x-llm-model"] == "openai"


def test_flag_off_preserves_legacy_jetbrains_route(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    _register_alias(monkeypatch, key="wave2jb:test", provider_model="gpt-wave2", protocol="openai_responses")
    legacy_hits: list[httpx.Request] = []
    native_hits: list[httpx.Request] = []

    def legacy_handler(upstream_request: httpx.Request) -> httpx.Response:
        legacy_hits.append(upstream_request)
        return httpx.Response(
            200,
            json=responses_payload(model="gpt-wave2", output=_responses_text_output("legacy ok")),
            request=upstream_request,
        )

    def native_handler(upstream_request: httpx.Request) -> httpx.Response:
        native_hits.append(upstream_request)
        return httpx.Response(500, json={"error": {"message": "native must not run"}}, request=upstream_request)

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    original_http = jb.http
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(legacy_handler))
    jb.litellm_transport = httpx.MockTransport(native_handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/chat/completions", json=_chat_request())
    finally:
        asyncio.run(jb.http.aclose())
        asyncio.run(original_http.aclose())

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "legacy ok"
    assert len(legacy_hits) == 1
    assert native_hits == []


def test_unsupported_xai_reasoning_is_rejected_before_native_transport(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "jetbrains")
    _register_alias(monkeypatch, key="wave2jb:test", provider_model="grok-wave2", protocol="xai_responses")
    calls: list[httpx.Request] = []

    def handler(upstream_request: httpx.Request) -> httpx.Response:
        calls.append(upstream_request)
        return httpx.Response(200, json=responses_payload(model="grok-wave2"), request=upstream_request)

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/chat/completions", json=_chat_request(reasoning_effort="max"))
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["code"] == "unsupported_parameter"
    assert error["param"] == "reasoning_effort"
    assert calls == []
