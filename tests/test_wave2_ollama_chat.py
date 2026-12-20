"""Wave 2B ollama LiteLLM native chat migration tests."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting, NormalizedUsage
from openai_compatible_bridge.core.features import litellm_chat_provider_enabled, litellm_chat_providers
from openai_compatible_bridge.core.litellm_http import close_litellm_handler
from openai_compatible_bridge.core.litellm_registry import LiteLLMAuthMaterial
from openai_compatible_bridge.litellm_ollama import (
    OLLAMA_CHAT_REGISTRATION,
    NativeOllamaChatClient,
    iter_ollama_chat_events,
    ollama_request_context,
)
import openai_compatible_bridge.litellm_ollama as native_ollama
import openai_compatible_bridge.providers.ollama as ollama_provider
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.ollama import OllamaChatClient
from openai_compatible_bridge.providers.vertex import VertexAPIError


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


def _make_app(ollama_client, *, accounting=None):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: ollama_client,
        foundry_chat_client_factory=_FakeProvider,
        openai_compatible_chat_client_factory=_FakeProvider,
        cost_accounting_factory=lambda: accounting,
    )


def _native_client(handler, *, base_url: str = "http://ollama.test") -> OllamaChatClient:
    client = OllamaChatClient(base_url=base_url)
    client.litellm_transport = httpx.MockTransport(handler)
    return client


def _legacy_client(handler) -> OllamaChatClient:
    client = OllamaChatClient(base_url="http://ollama.test")
    client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def _name_schema() -> dict:
    return {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }


def _schema_response_format(schema: dict) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": "ExtractedName", "schema": schema, "strict": True},
    }


def _ollama_payload(content: str, *, prompt_tokens: int = 4, completion_tokens: int = 6) -> dict:
    return {
        "model": "qwen3.5:cloud",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": prompt_tokens,
        "eval_count": completion_tokens,
    }


def _ndjson(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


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


def _chat_payload(**overrides) -> dict:
    payload = {
        "model": "ollama:qwen3.5:cloud",
        "messages": [{"role": "user", "content": "extract a name"}],
    }
    payload.update(overrides)
    return payload


def test_litellm_chat_providers_ollama_csv_alias_all_and_false_values(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    assert litellm_chat_providers() == frozenset()
    assert litellm_chat_provider_enabled("ollama") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    assert litellm_chat_providers() == frozenset({"ollama"})
    assert litellm_chat_provider_enabled("ollama") is True
    assert litellm_chat_provider_enabled("openai_compatible") is False

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama,jetbrains")
    assert litellm_chat_providers() == frozenset({"ollama", "jetbrains"})
    assert litellm_chat_provider_enabled("jetbrains") is True

    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "all")
    assert litellm_chat_providers() == frozenset({"openai_compatible", "ollama", "vertex", "jetbrains"})
    assert litellm_chat_provider_enabled("openai_compat") is True
    assert litellm_chat_provider_enabled("ollama") is True
    assert litellm_chat_provider_enabled("vertex") is True
    assert litellm_chat_provider_enabled("jetbrains") is True

    for value in ("", "0", "false", "no", "off"):
        monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", value)
        assert litellm_chat_providers() == frozenset()
        assert litellm_chat_provider_enabled("ollama") is False


def test_native_nonstream_wire_format_think_base_url_usage_and_response(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    monkeypatch.setenv("OLLAMA_API_KEY", "legacy-client-must-not-send-this")
    monkeypatch.delenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", raising=False)
    captured: list[tuple[httpx.Request, dict]] = []
    accounting = _RecordingAccounting()
    schema = _name_schema()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(200, json=_ollama_payload('<think>hidden</think>{"name":"Ada"}'))

    upstream = _native_client(handler, base_url="http://ollama.test/prefix/")
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(
                max_tokens=32,
                temperature=0.2,
                top_p=0.8,
                stop="END",
                response_format=_schema_response_format(schema),
                reasoning_effort="medium",
            ),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == "ollama:qwen3.5:cloud"
    assert body["choices"][0]["message"]["content"] == '{"name":"Ada"}'
    assert "hidden" not in body["choices"][0]["message"]["content"]
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}

    assert len(captured) == 1
    request, wire = captured[0]
    assert str(request.url) == "http://ollama.test/prefix/api/chat"
    assert request.headers.get("authorization") is None
    assert wire["model"] == "qwen3.5:cloud"
    assert wire["stream"] is False
    assert wire["think"] == "medium"
    assert wire["format"] == schema
    assert "name" not in wire["format"]
    assert "strict" not in wire["format"]
    assert wire["options"]["num_predict"] == 32
    assert wire["options"]["temperature"] == 0.2
    assert wire["options"]["top_p"] == 0.8
    assert wire["options"]["stop"] == ["END"]
    assert wire["messages"] == [{"role": "user", "content": "extract a name", "images": []}]
    assert accounting.providers == ["ollama"]
    assert accounting.records == [NormalizedUsage(prompt_tokens=4, completion_tokens=6, total_tokens=10)]


def test_native_stream_wire_terminal_usage_and_external_split_think_stripping(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    monkeypatch.delenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", raising=False)
    captured: list[dict] = []
    accounting = _RecordingAccounting()
    rows = [
        {"model": "qwen3.5:cloud", "message": {"role": "assistant", "content": "<thi"}, "done": False},
        {"model": "qwen3.5:cloud", "message": {"role": "assistant", "content": "nk>hidden</th"}, "done": False},
        {"model": "qwen3.5:cloud", "message": {"role": "assistant", "content": "ink>hel"}, "done": False},
        {
            "model": "qwen3.5:cloud",
            "message": {"role": "assistant", "content": "lo"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 3,
            "eval_count": 5,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=_ndjson(rows))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(
                stream=True,
                stream_options={"include_usage": True},
                reasoning_effort="high",
                reasoning={"effort": "low"},
            ),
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
    assert "hidden" not in text
    assert any(
        choice.get("finish_reason") == "stop"
        for event in events
        for choice in event.get("choices", [])
    )
    usage_chunks = [event["usage"] for event in events if event.get("choices") == [] and "usage" in event]
    assert usage_chunks == [{"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}]
    assert len(captured) == 1
    assert captured[0]["model"] == "qwen3.5:cloud"
    assert captured[0]["stream"] is True
    assert captured[0]["think"] == "low"
    assert accounting.providers == ["ollama"]
    assert accounting.records == [NormalizedUsage(prompt_tokens=3, completion_tokens=5, total_tokens=8)]


def test_native_stream_midstream_error_line_returns_sse_error(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    rows = [
        {"model": "qwen3.5:cloud", "message": {"role": "assistant", "content": "hel"}, "done": False},
        {"error": "model runner crashed"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=_ndjson(rows))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(stream=True))

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    errors = [event["error"] for event in events if "error" in event]
    assert len(errors) == 1
    assert errors[0]["code"] == "upstream_stream_error"
    assert "model runner crashed" in errors[0]["message"]
    assert not any(
        choice.get("finish_reason") == "stop"
        for event in events
        for choice in event.get("choices", [])
    )


@pytest.mark.parametrize("done_value", [False, "true", 1], ids=["incomplete", "string_true", "integer_one"])
def test_native_stream_eof_without_done_returns_sse_error(monkeypatch, done_value) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    rows = [
        {"model": "qwen3.5:cloud", "message": {"role": "assistant", "content": "hel"}, "done": done_value},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=_ndjson(rows))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(stream=True))

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    errors = [event["error"] for event in events if "error" in event]
    assert len(errors) == 1
    assert errors[0]["code"] == "incomplete_upstream_stream"
    assert not any(
        choice.get("finish_reason") == "stop"
        for event in events
        for choice in event.get("choices", [])
    )


def test_native_json_schema_mismatch_returns_502_without_raw_content_and_records_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    monkeypatch.delenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", raising=False)
    accounting = _RecordingAccounting()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ollama_payload('{"other":"Ada"}', prompt_tokens=2, completion_tokens=3))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(response_format=_schema_response_format(_name_schema())),
        )

    assert response.status_code == 502, response.text
    error = response.json()["error"]
    assert error["code"] == "invalid_schema_output"
    assert "Ada" not in error["message"]
    assert accounting.records == [NormalizedUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5)]


def test_native_structured_output_repair_chain_preserves_loop_and_aggregates_usage(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    monkeypatch.setenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", "true")
    monkeypatch.setenv(
        "STRUCTURED_OUTPUT_REPAIR_MODELS",
        "ollama:qwen3.5:cloud,ollama:gemma4:31b-cloud,ollama:glm-5.2:cloud",
    )
    calls: list[dict] = []
    responses = iter([
        _ollama_payload('{"other":"Ada"}', prompt_tokens=2, completion_tokens=3),
        _ollama_payload('{"name":"Ada"}', prompt_tokens=5, completion_tokens=7),
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=next(responses))

    accounting = _RecordingAccounting()
    upstream = _native_client(handler)
    with TestClient(_make_app(upstream, accounting=accounting)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(
                model="ollama:gemma4:31b-cloud",
                response_format=_schema_response_format(_name_schema()),
            ),
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == '{"name":"Ada"}'
    assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 10, "total_tokens": 17}
    assert [call["model"] for call in calls] == ["gemma4:31b-cloud", "qwen3.5:cloud"]
    assert calls[1]["options"]["temperature"] == 0
    assert calls[1]["messages"][0]["role"] == "system"
    assert "Return only JSON" in calls[1]["messages"][0]["content"]
    assert "Ada" not in calls[1]["messages"][0]["content"]
    assert accounting.providers == ["ollama", "ollama"]
    assert accounting.records == [
        NormalizedUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        NormalizedUsage(prompt_tokens=5, completion_tokens=7, total_tokens=12),
    ]




def test_native_stream_structured_output_repair_uses_buffered_valid_result(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    monkeypatch.setenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", "true")
    monkeypatch.setenv(
        "STRUCTURED_OUTPUT_REPAIR_MODELS",
        "ollama:qwen3.5:cloud,ollama:gemma4:31b-cloud,ollama:glm-5.2:cloud",
    )
    calls: list[dict] = []
    responses = iter([
        _ollama_payload('{"other":"Ada"}', prompt_tokens=2, completion_tokens=3),
        _ollama_payload('{"name":"Ada"}', prompt_tokens=5, completion_tokens=7),
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=next(responses))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(
                model="ollama:gemma4:31b-cloud",
                stream=True,
                stream_options={"include_usage": True},
                response_format=_schema_response_format(_name_schema()),
            ),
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
    assert text == '{"name":"Ada"}'
    assert not any("error" in event for event in events)
    usage_chunks = [event["usage"] for event in events if event.get("choices") == [] and "usage" in event]
    assert usage_chunks == [{"prompt_tokens": 7, "completion_tokens": 10, "total_tokens": 17}]
    assert [call["model"] for call in calls] == ["gemma4:31b-cloud", "qwen3.5:cloud"]


def test_native_stream_json_schema_mismatch_buffers_content_and_returns_sse_error(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    monkeypatch.delenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", raising=False)
    schema = _name_schema()
    rows = [
        {"model": "qwen3.5:cloud", "message": {"content": '{"other":'}, "done": False},
        {
            "model": "qwen3.5:cloud",
            "message": {"content": '"Ada"}'},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 2,
            "eval_count": 3,
        },
    ]
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=_ndjson(rows))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(stream=True, response_format=_schema_response_format(schema)),
        )

    assert response.status_code == 200, response.text
    events, done = _sse_lines(response.text)
    assert done is True
    error_events = [event["error"] for event in events if "error" in event]
    assert len(error_events) == 1
    assert error_events[0]["code"] == "invalid_schema_output"
    assert "Ada" not in error_events[0]["message"]
    assert all("content" not in choice.get("delta", {}) for event in events for choice in event.get("choices", []))
    assert captured[0]["format"] == schema


@pytest.mark.parametrize("stream", [False, True])
def test_native_empty_content_after_think_strip_is_fail_closed(monkeypatch, stream: bool) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    monkeypatch.delenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", raising=False)
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        if stream:
            rows = [{
                "model": "qwen3.5:cloud",
                "message": {"role": "assistant", "content": "<think>hidden reasoning</think>"},
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 5,
                "eval_count": 32,
            }]
            return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=_ndjson(rows))
        return httpx.Response(
            200,
            json=_ollama_payload("<think>hidden reasoning</think>", prompt_tokens=5, completion_tokens=32),
        )

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(stream=stream))

    if stream:
        assert response.status_code == 200, response.text
        events, done = _sse_lines(response.text)
        assert done is True
        error = events[0]["error"]
    else:
        assert response.status_code == 502, response.text
        error = response.json()["error"]
    assert error["code"] == "empty_content_after_think_strip"
    assert "normalized_content_chars=0" in error["message"]
    assert "hidden reasoning" not in error["message"]
    assert captured[0]["think"] is True


def test_native_invalid_reasoning_and_invalid_schema_are_rejected_before_upstream(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_ollama_payload("unexpected"))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        bad_reasoning = client.post(
            "/v1/chat/completions",
            json=_chat_payload(reasoning_effort="max"),
        )
        bad_schema = client.post(
            "/v1/chat/completions",
            json=_chat_payload(
                response_format={
                    "type": "json_schema",
                    "json_schema": {"schema": {"type": "not-a-json-schema-type"}},
                },
            ),
        )

    assert bad_reasoning.status_code == 400
    assert bad_reasoning.json()["error"]["code"] == "invalid_request"
    assert bad_schema.status_code == 400
    assert bad_schema.json()["error"]["code"] == "invalid_request"
    assert calls == 0


@pytest.mark.parametrize("stream", [False, True])
def test_native_upstream_error_preserves_legacy_shape_and_status(monkeypatch, stream: bool) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "upstream says secret detail"})

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload(stream=stream))

    if stream:
        assert response.status_code == 200, response.text
        events, done = _sse_lines(response.text)
        assert done is True
        error = events[0]["error"]
    else:
        assert response.status_code == 400, response.text
        error = response.json()["error"]
    assert error["message"] == "Ollama request failed"
    assert error["code"] == "400"
    assert "secret detail" not in response.text




@pytest.mark.parametrize(
    ("raised", "expected_status", "expected_message", "expected_code"),
    [
        ("timeout", 504, "Ollama request timed out: connect timeout", "timeout"),
        ("connect", 502, "Ollama connection error: connect error", "connection_error"),
    ],
)
def test_native_transport_failure_preserves_legacy_error_shape(monkeypatch, raised, expected_status, expected_message, expected_code) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")

    def handler(request: httpx.Request) -> httpx.Response:
        if raised == "timeout":
            raise httpx.ConnectTimeout("connect timeout", request=request)
        raise httpx.ConnectError("connect error", request=request)

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())

    assert response.status_code == expected_status, response.text
    error = response.json()["error"]
    assert error["message"] == expected_message
    assert error["code"] == expected_code


def test_native_json_object_format_maps_to_ollama_json(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "ollama")
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=_ollama_payload("{}"))

    upstream = _native_client(handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_chat_payload(response_format={"type": "json_object"}),
        )

    assert response.status_code == 200, response.text
    assert captured[0]["format"] == "json"
    assert captured[0]["think"] is True


def test_native_generate_timeout_override_reaches_wire_and_invalid_value_is_rejected() -> None:
    async def run() -> None:
        extensions: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            extensions.append(request.extensions["timeout"])
            return httpx.Response(200, json=_ollama_payload("ok", prompt_tokens=1, completion_tokens=1))

        upstream = _native_client(handler)
        native = NativeOllamaChatClient(upstream_client=upstream, accounting=DisabledCostAccounting())
        try:
            with pytest.raises(VertexAPIError, match="timeout_seconds must be finite and positive"):
                await native.generate(
                    model="qwen3.5:cloud",
                    messages=[{"role": "user", "content": "hi"}],
                    timeout_seconds=0,
                )
            assert extensions == []

            default_result = await native.generate(
                model="qwen3.5:cloud",
                messages=[{"role": "user", "content": "hi"}],
            )
            assert default_result["text"] == "ok"
            assert extensions == [{"connect": None, "read": None, "write": None, "pool": None}]

            result = await native.generate(
                model="qwen3.5:cloud",
                messages=[{"role": "user", "content": "hi"}],
                timeout_seconds=0.5,
            )
            assert result["text"] == "ok"
            assert extensions == [
                {"connect": None, "read": None, "write": None, "pool": None},
                {"connect": 0.5, "read": 0.5, "write": 0.5, "pool": 0.5},
            ]
        finally:
            await upstream.close()

    asyncio.run(run())


class _HangingNdjsonStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self):
        yield json.dumps({"model": "m", "message": {"content": "he"}, "done": False}).encode() + b"\n"
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def test_native_stream_cancellation_closes_upstream_without_success_usage() -> None:
    async def run() -> None:
        byte_stream = _HangingNdjsonStream()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, stream=byte_stream)

        upstream = _native_client(handler)
        accounting = _RecordingAccounting()
        try:
            events = iter_ollama_chat_events(
                chat_client=upstream,
                resolved_config=None,
                provider_model="qwen3.5:cloud",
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


def test_flag_off_preserves_legacy_ollama_transport(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CHAT_PROVIDERS", raising=False)
    monkeypatch.delenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", raising=False)
    legacy_calls: list[dict] = []
    native_calls = 0

    def legacy_handler(request: httpx.Request) -> httpx.Response:
        legacy_calls.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=_ollama_payload("legacy ok"))

    def native_handler(request: httpx.Request) -> httpx.Response:
        nonlocal native_calls
        native_calls += 1
        return httpx.Response(500, json={"error": "native must not be used"})

    upstream = _legacy_client(legacy_handler)
    upstream.litellm_transport = httpx.MockTransport(native_handler)
    with TestClient(_make_app(upstream)) as client:
        response = client.post("/v1/chat/completions", json=_chat_payload())

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "legacy ok"
    assert len(legacy_calls) == 1
    assert native_calls == 0
    assert legacy_calls[0]["model"] == "qwen3.5:cloud"
    assert legacy_calls[0]["think"] is True
    assert "images" not in legacy_calls[0]["messages"][0]


def test_native_client_factory_uses_tls_factory_and_handler_timeout(monkeypatch) -> None:
    sentinel = object()
    monkeypatch.setattr(native_ollama, "build_tls_verify", lambda: sentinel)
    upstream = OllamaChatClient(base_url="http://ollama.test")
    context = ollama_request_context(
        chat_client=upstream,
        resolved_config=None,
        provider_model="qwen3.5:cloud",
        accounting=DisabledCostAccounting(),
        stream=False,
    )
    handler = OLLAMA_CHAT_REGISTRATION.client_factory(
        context,
        LiteLLMAuthMaterial(headers={}, strip_header_names=("authorization",)),
    )
    try:
        assert handler.ssl_verify is sentinel
        assert isinstance(handler.timeout, httpx.Timeout)
    finally:
        asyncio.run(close_litellm_handler(handler))
        asyncio.run(upstream.close())
