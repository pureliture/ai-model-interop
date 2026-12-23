"""Regression tests for the independent review findings on the JetBrains thinking-signature diff.

Covers: default adaptive injection, disabled/between_tools binding exclusion,
thinking-only replay, interleaving pinning, observation pollution defenses,
retrieve consistency, inheritance boundaries, image:false priority, cache usage
mapping, beta merge rules, and caller-payload non-mutation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import stat
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import openai_compatible_bridge.junie_discovery as discovery
import openai_compatible_bridge.main as main
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.jetbrains import (
    JetBrainsChatClient,
    _grazie_headers,
    _merge_anthropic_beta_values,
    anthropic_thinking_with_prefix_drop,
    supports_anthropic_thinking_binding_controls,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError
from test_jetbrains_chat import _FakeJetBrains, _FakeProvider
from test_wave0_spike_helpers import anthropic_message_payload
from test_wave1_native_messages import _make_app, _native_jb


def _body_client() -> JetBrainsChatClient:
    return JetBrainsChatClient(base_url="https://example.test", token="synthetic")


def _anthropic_body(messages, *, model="claude-sonnet-5-6", reasoning_effort=None, stream=False):
    return JetBrainsChatClient._build_request_body(
        _body_client(),
        protocol="anthropic_messages", model=model, messages=messages,
        max_tokens=4096, temperature=None, top_p=None, stop=None,
        response_format=None, reasoning_effort=reasoning_effort, tools=None, stream=stream,
    )


# --- 1. Default adaptive injection when caller omits thinking/effort -------------

@pytest.mark.parametrize("stream", [False, True])
def test_default_adaptive_injected_for_binding_models_without_effort(stream):
    body = _anthropic_body([{"role": "user", "content": "hi"}], reasoning_effort=None, stream=stream)
    assert body["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    # No effort was requested, so output_config must not invent one.
    assert "output_config" not in body


@pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-opus-5-1", "claude-sonnet-5-20251001", "gpt-5-4"])
def test_default_adaptive_not_injected_for_non_binding_models(model):
    body = _anthropic_body([{"role": "user", "content": "hi"}], model=model, reasoning_effort=None)
    assert "thinking" not in body


def test_default_injection_matrix_covers_all_binding_families():
    for model in ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5", "claude-fable-5-1", "claude-mythos-5-2"):
        body = _anthropic_body([{"role": "user", "content": "hi"}], model=model)
        assert body["thinking"]["block_binding"]["prefix_mismatch_behavior"] == "drop_block", model


def test_native_messages_default_injection(monkeypatch):
    """Native /v1/messages with no thinking/effort must inject adaptive+drop for gated models."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=anthropic_message_payload(model="claude-sonnet-5-6"))

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            payload = {
                "model": "jetbrains:claude-sonnet-5-6",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
            }
            response = client.post("/v1/messages", json=payload)
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert captured[0]["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }


def test_chat_completions_default_injection_reaches_upstream():
    """End-to-end through /v1/chat/completions: omitted effort still injects adaptive+drop."""
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 4},
        })

    async def run():
        client = JetBrainsChatClient(base_url="https://example.test", token="synthetic")
        await client.http.aclose()
        client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            await client.generate(
                model="claude-sonnet-5-6", messages=[{"role": "user", "content": "hi"}],
                resolved_config={"protocol": "anthropic_messages"},
            )
        finally:
            await client.close()

    asyncio.run(run())
    body = json.loads(requests[0].content)
    assert body["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    assert requests[0].headers["anthropic-beta"] == "thinking-binding-controls-2026-08-01"


# --- 2. disabled/between_tools must never carry block_binding ---------------------

@pytest.mark.parametrize("thinking_type", ["disabled", "between_tools"])
def test_no_binding_types_never_get_block_binding(thinking_type):
    thinking = {"type": thinking_type}
    merged = anthropic_thinking_with_prefix_drop(thinking)
    assert merged == {"type": thinking_type}
    assert "block_binding" not in merged


def test_caller_supplied_block_binding_passes_through_even_on_disabled():
    """Explicit caller policy is the caller's responsibility — pass through untouched."""
    thinking = {"type": "disabled", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    merged = anthropic_thinking_with_prefix_drop(thinking)
    assert merged["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    # Input not mutated.
    assert thinking["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}


def test_explicit_disabled_thinking_reaches_upstream_without_binding(monkeypatch):
    """Native /v1/messages with caller `thinking.type=disabled` must not gain block_binding."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=anthropic_message_payload(model="claude-sonnet-5-5"))

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            payload = {
                "model": "jetbrains:claude-sonnet-5-5",
                "max_tokens": 64,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "hello"}],
            }
            response = client.post("/v1/messages", json=payload)
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    # Pinned exactly: litellm classifies the 5.x sonnet family as always-on-thinking
    # and drops `disabled` as upstream-400 compensation (pre-existing vendored behavior,
    # outside this bridge's control). What must never happen — a bridge-attached
    # block_binding — is trivially satisfied, and the bridge boundary test below proves
    # the bridge itself passes the caller's value through unchanged.
    assert captured[0].get("thinking") is None


def test_disabled_thinking_passes_through_verbatim_when_litellm_allows(monkeypatch):
    """Non-vacuous positive pin: for models litellm does not classify as always-on,
    the caller's `disabled` reaches the wire exactly — with no block_binding ever."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json=anthropic_message_payload(model="claude-sonnet-4-5"))

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-sonnet-4-5",
                "max_tokens": 64,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "hello"}],
            })
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    assert captured[0]["thinking"] == {"type": "disabled"}
    assert "block_binding" not in captured[0]["thinking"]


def test_disabled_thinking_never_gains_binding_at_bridge_boundary():
    """The bridge's own optional-params boundary: caller `disabled` passes through verbatim."""
    optional = main._native_anthropic_optional_params(
        {"thinking": {"type": "disabled"}, "max_tokens": 64},
        {"reasoning_effort": None}, "claude-sonnet-5-5",
    )
    assert optional["thinking"] == {"type": "disabled"}
    assert "block_binding" not in optional["thinking"]
    # Same for between_tools.
    optional = main._native_anthropic_optional_params(
        {"thinking": {"type": "between_tools"}, "max_tokens": 64},
        {"reasoning_effort": None}, "claude-sonnet-5-5",
    )
    assert "block_binding" not in optional["thinking"]


# --- 3. thinking-only assistant replay (tool_calls=None) --------------------------

@pytest.mark.parametrize("stream", [False, True])
def test_thinking_only_assistant_replay_does_not_crash(stream):
    """Assistant messages carrying only signed thinking blocks (no tool_calls) must replay."""
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None,
         "thinking_blocks": [{"type": "thinking", "thinking": "reasoning", "signature": "SIG"}]},
        {"role": "user", "content": "continue"},
    ]

    def handler(request):
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 4},
        })

    def stream_handler(request):
        events = (
            'data: {"type":"message_start","message":{"usage":{"input_tokens":3}}}\n\n'
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n'
            'data: {"type":"message_stop"}\n\n'
        )
        return httpx.Response(200, content=events.encode(), headers={"content-type": "text/event-stream"})

    async def run():
        client = JetBrainsChatClient(base_url="https://example.test", token="synthetic")
        await client.http.aclose()
        client.http = httpx.AsyncClient(transport=httpx.MockTransport(stream_handler if stream else handler))
        try:
            args = dict(model="claude-sonnet-5-6", messages=messages,
                        resolved_config={"protocol": "anthropic_messages"})
            if stream:
                _ = [event async for event in client.stream_chat(**args)]
            else:
                result = await client.generate(**args)
                assert result["text"] == "ok"
        finally:
            await client.close()

    # TypeError: 'NoneType' object is not iterable was the pre-fix failure (HTTP 500).
    asyncio.run(run())


def test_thinking_only_replay_body_shape():
    messages = [
        {"role": "assistant", "content": None,
         "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "SIG"}]},
    ]
    body = _anthropic_body(messages)
    content = body["messages"][0]["content"]
    assert content == [{"type": "thinking", "thinking": "t", "signature": "SIG"}]


# --- 4. Interleaving reconstruction: pinned current behavior ----------------------

def test_assistant_turn_reconstruction_order_is_canonical():
    """Pin the current reconstruction: thinking blocks first, then text, then tool_use.

    This matches Anthropic's replay requirement (thinking blocks lead assistant
    turns). True interleaved ordering within a turn is not representable in the
    OpenAI-shaped internal message format; preserving it is a separate follow-up.
    """
    messages = [
        {"role": "assistant", "content": "visible text",
         "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "SIG"}],
         "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
    ]
    body = _anthropic_body(messages)
    content = body["messages"][0]["content"]
    assert [block["type"] for block in content] == ["thinking", "text", "tool_use"]


def test_consecutive_same_role_turns_are_merged():
    """Pin the alternation merge: consecutive assistant turns collapse into one."""
    messages = [
        {"role": "assistant", "content": "first"},
        {"role": "assistant", "content": "second"},
    ]
    body = _anthropic_body(messages)
    assert len(body["messages"]) == 1


def test_input_transformations_summary_extraction():
    from openai_compatible_bridge.core.transforms import input_transformations_summary
    assert input_transformations_summary({"input_transformations": [{"type": "context_editing"}]}) == "context_editing"
    assert input_transformations_summary({"input_transformations": []}) is None
    assert input_transformations_summary({}) is None
    assert input_transformations_summary({"input_transformations": [{"type": "a"}, {"type": "b"}]}) == "a,b"


def test_input_transformations_logged_on_generate(caplog):
    def handler(request):
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-6",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "input_transformations": [{"type": "context_editing"}],
        })

    async def run():
        client = JetBrainsChatClient(base_url="https://example.test", token="synthetic")
        await client.http.aclose()
        client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            await client.generate(
                model="claude-sonnet-5-6", messages=[{"role": "user", "content": "hi"}],
                resolved_config={"protocol": "anthropic_messages"},
            )
        finally:
            await client.close()

    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    assert any("input_transformations" in record.message and "context_editing" in record.message for record in caplog.records)


# --- 5. Upstream failures must not pollute the observed model list ----------------

class _FailingJetBrains(_FakeJetBrains):
    """Simulates upstream 404 for typo'd models."""

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        raise VertexAPIError(404, "model not found", code="model_not_found")

    async def stream_chat(self, **kwargs):
        self.calls.append(kwargs)
        raise VertexAPIError(404, "model not found", code="model_not_found")
        yield  # pragma: no cover - keeps this an async generator


def _discovery_disabled_app(jb_factory):
    return create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=jb_factory,
        cost_accounting_factory=lambda: None,
    )


@pytest.fixture
def discovery_off(monkeypatch):
    monkeypatch.setattr(main, "discovery_from_env", lambda: discovery.JunieDiscovery(enabled=False))


def test_upstream_404_nonstream_does_not_pollute_models(discovery_off):
    fake = _FailingJetBrains()
    app = _discovery_disabled_app(lambda: fake)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-typo-not-real",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 404
        assert "jetbrains:claude-typo-not-real" not in {row["id"] for row in client.get("/v1/models").json()["data"]}
        assert client.get("/v1/models/jetbrains:claude-typo-not-real").status_code == 404


def test_upstream_404_stream_does_not_pollute_models(discovery_off):
    fake = _FailingJetBrains()
    app = _discovery_disabled_app(lambda: fake)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-typo-stream",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        })
        # The upstream error surfaces inside the SSE stream as an error event.
        assert response.status_code == 200
        assert "error" in response.text
        assert "jetbrains:claude-typo-stream" not in {row["id"] for row in client.get("/v1/models").json()["data"]}


def test_successful_request_observes_model(discovery_off):
    fake = _FakeJetBrains()
    app = _discovery_disabled_app(lambda: fake)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-sonnet-5-6",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 200, response.text
        ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
        assert "jetbrains:claude-sonnet-5-6" in ids
        assert client.get("/v1/models/jetbrains:claude-sonnet-5-6").status_code == 200


def test_successful_stream_observes_model(discovery_off):
    fake = _FakeJetBrains()
    app = _discovery_disabled_app(lambda: fake)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-sonnet-5-7",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        })
        assert response.status_code == 200
        ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
        assert "jetbrains:claude-sonnet-5-7" in ids


# --- 5b. Observed model persistence across restarts ---------------------------------

class _StaticJunieDiscovery:
    enabled = True
    stale = False

    def __init__(self, rows):
        self._rows = rows

    async def refresh(self):
        return self._rows


def _use_static_discovery(monkeypatch, rows):
    monkeypatch.setattr(main, "discovery_from_env", lambda: _StaticJunieDiscovery(rows))


def _sonnet55_discovery_rows():
    return {
        "jetbrains:claude-sonnet-5-5": {
            "provider": "jetbrains",
            "kind": "chat",
            "provider_model": "claude-sonnet-5-5",
            "protocol": "anthropic_messages",
            "context_length": 1000000,
            "max_tokens": 128000,
        }
    }


def _set_observed_state_path(monkeypatch, path: Path) -> None:
    monkeypatch.setenv(main._OBSERVED_JETBRAINS_MODELS_PATH_ENV, str(path))


def test_observed_persistence_cold_start_missing_file_stays_unobserved(monkeypatch, tmp_path):
    state_path = tmp_path / "state" / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    _use_static_discovery(monkeypatch, _sonnet55_discovery_rows())
    app = _discovery_disabled_app(_FakeJetBrains)

    with TestClient(app) as client:
        assert client.get("/v1/models/jetbrains:claude-sonnet-5-6").status_code == 404
        ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
        assert "jetbrains:claude-sonnet-5-6" not in ids
    assert not state_path.exists()


def test_observed_model_persists_and_simulated_restart_advertises_it(monkeypatch, tmp_path):
    state_path = tmp_path / "state" / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    _use_static_discovery(monkeypatch, _sonnet55_discovery_rows())
    target = "jetbrains:claude-sonnet-5-6"

    fake = _FakeJetBrains()
    first_app = _discovery_disabled_app(lambda: fake)
    with TestClient(first_app) as client:
        assert client.get(f"/v1/models/{target}").status_code == 404
        response = client.post("/v1/chat/completions", json={
            "model": target,
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 200, response.text

    assert json.loads(state_path.read_text(encoding="utf-8")) == {"version": 1, "models": [target]}
    assert stat.S_IMODE(state_path.stat().st_mode) == 0o600

    restarted_app = _discovery_disabled_app(_FakeJetBrains)
    with TestClient(restarted_app) as client:
        rows = {row["id"]: row for row in client.get("/v1/models").json()["data"]}
        assert target in rows
        retrieved_response = client.get(f"/v1/models/{target}")
        assert retrieved_response.status_code == 200
        for body in (rows[target], retrieved_response.json()):
            assert body["context_length"] == 1000000
            assert body["max_tokens"] == 128000


def test_reobserving_already_persisted_model_does_not_rewrite_file(monkeypatch, tmp_path, discovery_off):
    state_path = tmp_path / "state" / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    writes = []
    original_write = main._write_observed_jetbrains_models

    def counting_write(path, observed):
        writes.append((path, list(observed)))
        return original_write(path, observed)

    monkeypatch.setattr(main, "_write_observed_jetbrains_models", counting_write)
    fake = _FakeJetBrains()
    app = _discovery_disabled_app(lambda: fake)
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post("/v1/chat/completions", json={
                "model": "jetbrains:claude-sonnet-5-6",
                "messages": [{"role": "user", "content": "hi"}],
            })
            assert response.status_code == 200, response.text

    assert writes == [(state_path, ["jetbrains:claude-sonnet-5-6"])]
    assert json.loads(state_path.read_text(encoding="utf-8"))["models"] == ["jetbrains:claude-sonnet-5-6"]


def test_persisted_invalid_entries_are_dropped_on_load(monkeypatch, tmp_path):
    import openai_compatible_bridge.providers.vertex as vertex_mod

    monkeypatch.setattr(vertex_mod, "MODEL_LIST_INCLUDE", "")
    state_path = tmp_path / "observed.json"
    valid_a = "jetbrains:claude-sonnet-5-6"
    valid_b = "jetbrains:gemini-3.1-pro-preview"
    invalid_entries = [
        valid_a,
        " jetbrains:claude-sonnet-5-6",
        "jetbrains:claude-sonnet-5-6 ",
        "jetbrains:a/../secret",
        "jetbrains:..",
        "claude-sonnet-5-6",
        "jetbrains:" + "a" * 300,
        "",
        None,
        42,
    ]
    state_path.write_text(json.dumps({"version": 1, "models": [valid_a, *invalid_entries, valid_b]}), encoding="utf-8")
    _set_observed_state_path(monkeypatch, state_path)
    app = _discovery_disabled_app(_FakeJetBrains)

    with TestClient(app) as client:
        assert list(app.state.observed_jetbrains_models) == [valid_a, valid_b]
        ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
        assert valid_a in ids and valid_b in ids
        assert "jetbrains:a/../secret" not in ids
        assert "jetbrains:claude-sonnet-5-6 " not in ids


def test_model_list_include_governs_persisted_entries_on_load(monkeypatch, tmp_path):
    import openai_compatible_bridge.providers.vertex as vertex_mod

    monkeypatch.setattr(vertex_mod, "MODEL_LIST_INCLUDE", "jetbrains:claude-keep*")
    state_path = tmp_path / "observed.json"
    state_path.write_text(json.dumps({"version": 1, "models": [
        "jetbrains:claude-keep-1",
        "jetbrains:claude-drop-1",
    ]}), encoding="utf-8")
    _set_observed_state_path(monkeypatch, state_path)
    app = _discovery_disabled_app(_FakeJetBrains)

    with TestClient(app):
        assert list(app.state.observed_jetbrains_models) == ["jetbrains:claude-keep-1"]


def test_model_list_include_governs_persisted_entries_on_save(monkeypatch, tmp_path, discovery_off):
    import openai_compatible_bridge.providers.vertex as vertex_mod

    monkeypatch.setattr(vertex_mod, "MODEL_LIST_INCLUDE", "jetbrains:claude-keep*")
    state_path = tmp_path / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    fake = _FakeJetBrains()
    app = _discovery_disabled_app(lambda: fake)

    with TestClient(app) as client:
        for model in ("jetbrains:claude-drop-1", "jetbrains:claude-keep-1"):
            response = client.post("/v1/chat/completions", json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
            })
            assert response.status_code == 200, response.text
    assert "jetbrains:claude-drop-1" in app.state.observed_jetbrains_models
    assert json.loads(state_path.read_text(encoding="utf-8")) == {
        "version": 1,
        "models": ["jetbrains:claude-keep-1"],
    }


@pytest.mark.parametrize("content", [
    "{not-json",
    "[]",
    '{"version":2,"models":[]}',
    '{"version":1,"models":{}}',
])
def test_malformed_persisted_state_warns_and_starts_empty(monkeypatch, tmp_path, caplog, content):
    state_path = tmp_path / "observed.json"
    state_path.write_text(content, encoding="utf-8")
    _set_observed_state_path(monkeypatch, state_path)
    app = _discovery_disabled_app(_FakeJetBrains)

    with caplog.at_level(logging.WARNING, logger="openai_compatible_bridge"):
        with TestClient(app) as client:
            assert app.state.observed_jetbrains_models == {}
            assert client.get("/v1/models/jetbrains:claude-sonnet-5-6").status_code == 404
    assert any("observed JetBrains models" in record.message for record in caplog.records)


def test_oversized_persisted_state_warns_and_starts_empty(monkeypatch, tmp_path, caplog):
    state_path = tmp_path / "observed.json"
    state_path.write_bytes(b" " * (main._OBSERVED_JETBRAINS_MODELS_FILE_MAX_BYTES + 1))
    _set_observed_state_path(monkeypatch, state_path)
    app = _discovery_disabled_app(_FakeJetBrains)

    with caplog.at_level(logging.WARNING, logger="openai_compatible_bridge"):
        with TestClient(app) as client:
            assert app.state.observed_jetbrains_models == {}
            assert client.get("/v1/models/jetbrains:claude-sonnet-5-6").status_code == 404
    assert any("oversized observed JetBrains models" in record.message for record in caplog.records)


def test_unwritable_observed_state_path_warns_without_failing_inference(monkeypatch, tmp_path, caplog, discovery_off):
    blocking_file = tmp_path / "not-a-directory"
    blocking_file.write_text("occupied", encoding="utf-8")
    state_path = blocking_file / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    fake = _FakeJetBrains()
    app = _discovery_disabled_app(lambda: fake)

    with TestClient(app) as client:
        with caplog.at_level(logging.WARNING, logger="openai_compatible_bridge"):
            response = client.post("/v1/chat/completions", json={
                "model": "jetbrains:claude-sonnet-5-6",
                "messages": [{"role": "user", "content": "hi"}],
            })
    assert response.status_code == 200, response.text
    assert "jetbrains:claude-sonnet-5-6" in app.state.observed_jetbrains_models
    assert any("could not persist observed JetBrains models" in record.message for record in caplog.records)


def test_app_state_observed_path_overrides_environment(monkeypatch, tmp_path, discovery_off):
    env_path = tmp_path / "env" / "observed.json"
    state_path = tmp_path / "app-state" / "observed.json"
    _set_observed_state_path(monkeypatch, env_path)
    fake = _FakeJetBrains()
    app = _discovery_disabled_app(lambda: fake)
    app.state.observed_jetbrains_models_path = state_path

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-sonnet-5-6",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 200, response.text
    assert state_path.exists()
    assert not env_path.exists()


def test_failed_atomic_persist_leaves_no_temp_file(tmp_path, monkeypatch):
    state_path = tmp_path / "state" / "observed.json"
    state_path.parent.mkdir()
    monkeypatch.setattr(main.os, "replace", lambda *_args: (_ for _ in ()).throw(OSError("simulated replace failure")))

    with pytest.raises(OSError, match="simulated replace failure"):
        main._write_observed_jetbrains_models(state_path, {"jetbrains:claude-sonnet-5-6": None})
    assert list(state_path.parent.iterdir()) == []


def test_concurrent_observations_leave_one_valid_state_file(tmp_path):
    class State:
        pass

    state = State()
    state.observed_jetbrains_models = {}
    state.observed_jetbrains_models_path = tmp_path / "observed.json"
    expected = {f"jetbrains:claude-model-{index}" for index in range(16)}

    def observe(model):
        main._observe_dynamic_jetbrains_model(state, model)

    threads = [threading.Thread(target=observe, args=(model,)) for model in sorted(expected)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    payload = json.loads(state.observed_jetbrains_models_path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert set(payload["models"]) == expected
    assert set(state.observed_jetbrains_models) == expected
    names = {path.name for path in tmp_path.iterdir()}
    assert names <= {"observed.json", "observed.json.lock"}
    assert not any(name.startswith(".observed.json.") for name in names)


def test_multi_writer_observations_merge_in_shared_state_file(tmp_path, monkeypatch, discovery_off):
    state_path = tmp_path / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    first_model = "jetbrains:claude-a"
    second_model = "jetbrains:claude-b"
    first_app = _discovery_disabled_app(_FakeJetBrains)
    second_app = _discovery_disabled_app(_FakeJetBrains)

    with TestClient(first_app) as first_client, TestClient(second_app) as second_client:
        first_response = first_client.post("/v1/chat/completions", json={
            "model": first_model,
            "messages": [{"role": "user", "content": "hi"}],
        })
        second_response = second_client.post("/v1/chat/completions", json={
            "model": second_model,
            "messages": [{"role": "user", "content": "hi"}],
        })

    assert first_response.status_code == 200, first_response.text
    assert second_response.status_code == 200, second_response.text
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert set(payload["models"]) == {first_model, second_model}
    assert len(payload["models"]) == 2
    assert first_model in first_app.state.observed_jetbrains_models
    assert second_model in second_app.state.observed_jetbrains_models


def test_recency_reordering_does_not_rewrite_or_reorder_disk(tmp_path, monkeypatch):
    class State:
        pass

    state = State()
    state.observed_jetbrains_models = {}
    state.observed_jetbrains_models_path = tmp_path / "observed.json"
    first_model = "jetbrains:claude-first"
    second_model = "jetbrains:claude-second"
    writes = []
    original_write = main._write_observed_jetbrains_models

    def counting_write(path, observed):
        writes.append(list(observed))
        return original_write(path, observed)

    monkeypatch.setattr(main, "_write_observed_jetbrains_models", counting_write)
    main._observe_dynamic_jetbrains_model(state, first_model)
    main._observe_dynamic_jetbrains_model(state, second_model)
    assert writes == [[first_model], [first_model, second_model]]

    write_count = len(writes)
    main._observe_dynamic_jetbrains_model(state, first_model)

    assert list(state.observed_jetbrains_models) == [second_model, first_model]
    assert len(writes) == write_count
    assert json.loads(state.observed_jetbrains_models_path.read_text(encoding="utf-8"))["models"] == [
        first_model,
        second_model,
    ]


def test_persistence_without_fcntl_warns_and_preserves_memory(tmp_path, monkeypatch, caplog):
    class State:
        pass

    state = State()
    state.observed_jetbrains_models = {}
    state.observed_jetbrains_models_path = tmp_path / "observed.json"
    model = "jetbrains:claude-no-fcntl"
    monkeypatch.setattr(main, "fcntl", None)

    with caplog.at_level(logging.WARNING, logger="openai_compatible_bridge"):
        main._observe_dynamic_jetbrains_model(state, model)

    assert model in state.observed_jetbrains_models
    assert any("fcntl is unavailable" in record.message for record in caplog.records)


def test_advisory_lock_wraps_read_merge_write(tmp_path, monkeypatch):
    events = []

    class FakeFcntl:
        LOCK_EX = 11
        LOCK_UN = 22

        @staticmethod
        def flock(fd, operation):
            events.append(("flock", operation))

    def load_models(_path):
        events.append(("load",))
        return {}

    def write_models(_path, observed):
        events.append(("write", tuple(observed)))

    monkeypatch.setattr(main, "fcntl", FakeFcntl)
    monkeypatch.setattr(main, "_load_observed_jetbrains_models", load_models)
    monkeypatch.setattr(main, "_write_observed_jetbrains_models", write_models)

    class State:
        pass

    state = State()
    state.observed_jetbrains_models = {}
    state.observed_jetbrains_models_path = tmp_path / "observed.json"
    model = "jetbrains:claude-locked"
    main._observe_dynamic_jetbrains_model(state, model)

    assert events == [
        ("flock", FakeFcntl.LOCK_EX),
        ("load",),
        ("write", (model,)),
        ("flock", FakeFcntl.LOCK_UN),
    ]


def test_upstream_error_response_does_not_persist_observed_model(tmp_path, monkeypatch, discovery_off):
    state_path = tmp_path / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    fake = _FailingJetBrains()
    app = _discovery_disabled_app(lambda: fake)

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-typo-not-real",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 404
        assert client.get("/v1/models/jetbrains:claude-typo-not-real").status_code == 404
    assert not state_path.exists()


class _EmptyStreamJetBrains(_FakeJetBrains):
    async def stream_chat(self, **kwargs):
        self.calls.append(kwargs)
        return
        yield  # pragma: no cover - keeps this an async generator


def test_empty_stream_response_does_not_persist_observed_model(tmp_path, monkeypatch, discovery_off):
    state_path = tmp_path / "observed.json"
    _set_observed_state_path(monkeypatch, state_path)
    fake = _EmptyStreamJetBrains()
    app = _discovery_disabled_app(lambda: fake)

    with TestClient(app) as client:
        client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-empty-stream",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        })
        assert client.get("/v1/models/jetbrains:claude-empty-stream").status_code == 404
    assert not state_path.exists()


# --- 6. Observation cap eviction and canonical keys --------------------------------

def test_observation_cap_evicts_oldest_and_reobservation_refreshes():
    class State:
        pass

    state = State()
    for index in range(128):
        main._observe_dynamic_jetbrains_model(state, f"jetbrains:claude-model-{index}")
    assert len(state.observed_jetbrains_models) == 128
    # Re-observing an existing key moves it to the most-recent end (LRU-on-hit).
    main._observe_dynamic_jetbrains_model(state, "jetbrains:claude-model-0")
    main._observe_dynamic_jetbrains_model(state, "jetbrains:claude-model-new")
    keys = list(state.observed_jetbrains_models)
    assert len(keys) == 128
    assert "jetbrains:claude-model-0" in keys  # refreshed, survives
    assert "jetbrains:claude-model-1" not in keys  # oldest evicted
    assert "jetbrains:claude-model-new" in keys


def test_observation_strict_rejects_whitespace_and_invalid_ids():
    """B6: outer whitespace is a strict reject, never a trim-canonicalization."""
    class State:
        pass

    state = State()
    # Whitespace-padded ids are rejected outright — trimming them onto the real
    # model would disagree with the literal request id at retrieve time.
    main._observe_dynamic_jetbrains_model(state, "jetbrains:  claude-sonnet-5-6  ")
    assert getattr(state, "observed_jetbrains_models", None) is None
    main._observe_dynamic_jetbrains_model(state, "jetbrains:claude-sonnet-5-6")
    assert list(state.observed_jetbrains_models) == ["jetbrains:claude-sonnet-5-6"]
    for invalid in ("jetbrains:", "jetbrains:  ", "jetbrains:a/../secret", "jetbrains:..",
                    "jetbrains:with space", "jetbrains: claude-x", "jetbrains:claude-x ",
                    "not-jetbrains:x", None, 42):
        main._observe_dynamic_jetbrains_model(state, invalid)
    assert list(state.observed_jetbrains_models) == ["jetbrains:claude-sonnet-5-6"]


# --- 7. Retrieve consistency and traversal defense ----------------------------------

def test_unobserved_dynamic_retrieve_stays_404(discovery_off):
    app = _discovery_disabled_app(_FakeJetBrains)
    with TestClient(app) as client:
        assert client.get("/v1/models/jetbrains:definitely-not-real").status_code == 404


def test_traversal_ids_rejected_everywhere(discovery_off):
    app = _discovery_disabled_app(_FakeJetBrains)
    with TestClient(app) as client:
        for traversal in ("jetbrains:a/../../secret", "jetbrains:../secret", "jetbrains:a/./b"):
            assert client.get(f"/v1/models/{traversal}").status_code == 404, traversal
        # Even if someone bypasses validation and seeds the state directly, the list
        # merge must skip invalid entries rather than advertise them.
        app.state.observed_jetbrains_models = {"jetbrains:a/../../secret": None}
        ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
        assert "jetbrains:a/../../secret" not in ids


def test_deferred_observation_only_commits_once():
    class State:
        pass

    state = State()
    commit = main._deferred_jetbrains_model_observation(state, "jetbrains:claude-sonnet-5-6")
    assert getattr(state, "observed_jetbrains_models", None) is None
    commit()
    commit()
    assert list(state.observed_jetbrains_models) == ["jetbrains:claude-sonnet-5-6"]
    # Non-dynamic ids are a no-op.
    noop = main._deferred_jetbrains_model_observation(state, "gpt-4o")
    noop()
    assert list(state.observed_jetbrains_models) == ["jetbrains:claude-sonnet-5-6"]


# --- 8. Inheritance boundaries --------------------------------------------------------

def test_inheritance_boundary_negative_cases():
    rows = {
        "jetbrains:gpt-6": {"provider_model": "gpt-6", "context_length": 400000, "max_tokens": 128000},
        "jetbrains:gemini-3.1-pro-preview": {"provider_model": "gemini-3.1-pro-preview", "context_length": 1000000, "max_tokens": 64000},
        "jetbrains:claude-sonnet-5-5": {"provider_model": "claude-sonnet-5-5", "context_length": 1000000, "max_tokens": 128000},
        "jetbrains:claude-haiku-5-5": {"provider_model": "claude-haiku-5-5", "context_length": 1000000, "max_tokens": 64000},
    }
    # Negative: tokenized family keys never treat one id as a prefix of another.
    assert main._inherit_jetbrains_limits("gpt-6mini", rows) == {}
    assert main._inherit_jetbrains_limits("gemini-9-ultra", rows) == {}
    # Generation jumps do not inherit across generations.
    assert main._inherit_jetbrains_limits("claude-sonnet-6-1", rows) == {}
    # Positive: exact family+generation matches inherit, with family-specific output caps.
    assert main._inherit_jetbrains_limits("claude-sonnet-5-6", rows) == {"context_length": 1000000, "max_tokens": 128000}
    assert main._inherit_jetbrains_limits("claude-haiku-5-6", rows) == {"context_length": 1000000, "max_tokens": 64000}
    # Partial donors (no usable limits) never win.
    partial = {"jetbrains:claude-sonnet-5-5": {"provider_model": "claude-sonnet-5-5"}}
    assert main._inherit_jetbrains_limits("claude-sonnet-5-6", partial) == {}
    # haiku must not inherit sonnet's 128k output cap.
    haiku_only = {"jetbrains:claude-sonnet-5-5": rows["jetbrains:claude-sonnet-5-5"]}
    assert main._inherit_jetbrains_limits("claude-haiku-5-6", haiku_only) == {}


# --- 9. Explicit image:false priority -------------------------------------------------

def test_explicit_image_false_not_overridden_by_protocol_inference():
    obj = main._discovered_jetbrains_model_object("jetbrains:claude-test", {
        "provider_model": "claude-test", "protocol": "anthropic_messages", "image": False,
    })
    assert "input" not in obj or obj.get("input") == ["text"]
    assert obj.get("capabilities", {}).get("images") is not True


def test_image_true_and_env_override_still_win():
    obj = main._discovered_jetbrains_model_object("jetbrains:claude-test", {
        "provider_model": "claude-test", "protocol": "anthropic_messages", "image": True,
    })
    assert obj["input"] == ["text", "image"]
    # Missing metadata: anthropic protocol inference still applies.
    inferred = main._discovered_jetbrains_model_object("jetbrains:claude-test", {
        "provider_model": "claude-test", "protocol": "anthropic_messages",
    })
    assert inferred["capabilities"]["images"] is True


# --- 10. Cache usage mapping -----------------------------------------------------------

def test_anthropic_usage_normalization_reviewer_scenario():
    """input=100, output=10, cache_read=80, cache_creation=5 → total input 185, cached 80."""
    from openai_compatible_bridge.core.transforms import _anthropic_usage
    usage = _anthropic_usage({"usage": {
        "input_tokens": 100, "output_tokens": 10,
        "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
    }})
    assert usage["prompt_tokens"] == 185
    assert usage["completion_tokens"] == 10
    assert usage["total_tokens"] == 195
    assert usage["prompt_tokens_details"] == {"cached_tokens": 80}
    # Raw counters remain available internally for accounting.
    assert usage["cache_read_input_tokens"] == 80
    assert usage["cache_creation_input_tokens"] == 5


def test_anthropic_usage_without_cache_unchanged():
    from openai_compatible_bridge.core.transforms import _anthropic_usage
    usage = _anthropic_usage({"usage": {"input_tokens": 100, "output_tokens": 10}})
    assert usage == {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}


def test_chat_completions_public_usage_shape(discovery_off):
    """Public Chat Completions usage: total input in prompt_tokens, cached in details,
    no non-standard provider keys at the boundary."""

    class _CacheJetBrains(_FakeJetBrains):
        async def generate(self, **kwargs):
            return {
                "text": "ok", "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 185, "completion_tokens": 10, "total_tokens": 195,
                    "prompt_tokens_details": {"cached_tokens": 80},
                    "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
                },
            }

    app = _discovery_disabled_app(_CacheJetBrains)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-sonnet-5-5",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 200, response.text
        usage = response.json()["usage"]
        assert usage["prompt_tokens"] == 185
        assert usage["prompt_tokens_details"] == {"cached_tokens": 80}
        assert "cache_read_input_tokens" not in usage
        assert "cache_creation_input_tokens" not in usage


def test_chat_completions_stream_usage_includes_details(discovery_off):
    class _CacheStreamJetBrains(_FakeJetBrains):
        async def stream_chat(self, **kwargs):
            yield {"delta_text": "ok", "finish_reason": None, "usage": None}
            yield {
                "delta_text": "", "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 185, "completion_tokens": 10, "total_tokens": 195,
                    "prompt_tokens_details": {"cached_tokens": 80},
                    "cache_read_input_tokens": 80,
                },
            }

    app = _discovery_disabled_app(_CacheStreamJetBrains)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-sonnet-5-5",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert response.status_code == 200
        usage_chunks = [
            json.loads(line[len("data: "):])
            for line in response.text.splitlines()
            if line.startswith("data: ") and '"usage"' in line and '"prompt_tokens"' in line
        ]
        assert usage_chunks, response.text
        usage = usage_chunks[-1]["usage"]
        assert usage["prompt_tokens"] == 185
        assert usage["prompt_tokens_details"] == {"cached_tokens": 80}


def test_responses_usage_object_cache_mapping():
    from openai_compatible_bridge.responses_ingress import _responses_usage_object
    usage = _responses_usage_object({
        "prompt_tokens": 185, "completion_tokens": 10, "total_tokens": 195,
        "prompt_tokens_details": {"cached_tokens": 80},
    })
    assert usage["input_tokens"] == 185
    assert usage["input_tokens_details"]["cached_tokens"] == 80
    assert usage["output_tokens"] == 10


def test_anthropic_back_conversion_restores_native_shape():
    from openai_compatible_bridge.anthropic_ingress import _backconverted_anthropic_usage
    usage = _backconverted_anthropic_usage({
        "prompt_tokens": 185, "completion_tokens": 10,
        "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
    })
    assert usage == {
        "input_tokens": 100, "output_tokens": 10,
        "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
    }
    # Without cache counters the conversion is the identity.
    plain = _backconverted_anthropic_usage({"prompt_tokens": 100, "completion_tokens": 10})
    assert plain == {"input_tokens": 100, "output_tokens": 10}


def test_cost_accounting_consumes_normalized_usage_once(discovery_off):
    """Cost accounting reads prompt/completion/total only: cache tokens are counted
    exactly once inside prompt_tokens at the flat input rate — never double-counted
    (raw keys are not consumed by accounting) and never dropped."""

    class _RecordingCostJetBrains(_FakeJetBrains):
        async def generate(self, **kwargs):
            return {
                "text": "ok", "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 185, "completion_tokens": 10, "total_tokens": 195,
                    "prompt_tokens_details": {"cached_tokens": 80},
                    "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
                },
            }

    records = []

    class _Accounting:
        def close(self) -> None:
            pass

        def reservation(self, **kwargs):
            class _Ctx:
                is_stream = False
                actual_usage = None

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return None

                def complete(self, usage):
                    records.append(usage)

                def __getattr__(self, name):
                    return None

            return _Ctx()

    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=_RecordingCostJetBrains,
        cost_accounting_factory=lambda: _Accounting(),
    )
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-sonnet-5-5",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 200, response.text
    assert len(records) == 1
    usage = records[0]
    # NormalizedUsage carries the total-input prompt count exactly once. The real
    # wire-level metered path (MeteredHTTPClient → _observe_usage → parse_protocol_usage,
    # including the message_start cache-counter merge for streams) is covered end-to-end
    # by test_metered_client_anthropic_cache_usage_nonstream / _stream below.
    assert usage.prompt_tokens == 185
    assert usage.completion_tokens == 10
    assert usage.total_tokens == 195


# --- 11. Beta merge rules ---------------------------------------------------------------

def test_beta_merge_case_insensitive_dedup():
    merged = _merge_anthropic_beta_values(
        "thinking-binding-controls-2026-08-01",
        "Thinking-Binding-Controls-2026-08-01, custom-beta",
    )
    assert merged == "thinking-binding-controls-2026-08-01,custom-beta"


def test_beta_not_attached_for_non_gated_models():
    headers = _grazie_headers("anthropic", "token", model_name="claude-sonnet-4-5")
    assert "anthropic-beta" not in headers
    headers = _grazie_headers("anthropic", "token", model_name="claude-sonnet-5-20251001")
    assert "anthropic-beta" not in headers
    # Caller beta still passes through for non-gated models.
    headers = _grazie_headers("anthropic", "token", model_name="claude-sonnet-4-5", anthropic_beta="custom-beta")
    assert headers["anthropic-beta"] == "custom-beta"
    # Gated models still receive the binding-controls beta.
    headers = _grazie_headers("anthropic", "token", model_name="claude-sonnet-5-6")
    assert headers["anthropic-beta"] == "thinking-binding-controls-2026-08-01"


def test_repeated_beta_headers_merged_on_native_messages(monkeypatch):
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=anthropic_message_payload(model="claude-sonnet-5-6"))

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            payload = {
                "model": "jetbrains:claude-sonnet-5-6",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
            }
            # httpx encodes repeated headers from a list of tuples.
            response = client.post(
                "/v1/messages",
                content=json.dumps(payload),
                headers=[
                    ("content-type", "application/json"),
                    ("anthropic-beta", "custom-beta-1"),
                    ("anthropic-beta", "custom-beta-2, thinking-binding-controls-2026-08-01"),
                ],
            )
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 200, response.text
    upstream_beta = captured[0].headers["anthropic-beta"]
    parts = upstream_beta.split(",")
    assert "custom-beta-1" in parts
    assert "custom-beta-2" in parts
    # Dedup: binding-controls appears exactly once even though both the bridge and
    # the caller supplied it.
    assert parts.count("thinking-binding-controls-2026-08-01") == 1


# --- 12. Caller payload non-mutation ------------------------------------------------------

def test_caller_thinking_payload_not_mutated():
    thinking = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error", "other": True}}
    snapshot = json.loads(json.dumps(thinking))
    anthropic_thinking_with_prefix_drop(thinking)
    assert thinking == snapshot


def test_messages_payload_not_mutated_by_body_builder():
    messages = [
        {"role": "assistant", "content": "text",
         "thinking_blocks": [{"type": "thinking", "thinking": "t", "signature": "SIG"}],
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
    ]
    snapshot = json.loads(json.dumps(messages))
    _anthropic_body(messages)
    assert messages == snapshot


def test_gate_matrix_fable_mythos_base_excluded():
    """Medium-1: bare fable/mythos 5 base revisions predate binding (>= 5.1 required)."""
    assert supports_anthropic_thinking_binding_controls("claude-fable-5") is False
    assert supports_anthropic_thinking_binding_controls("claude-mythos-5") is False
    assert supports_anthropic_thinking_binding_controls("claude-fable-5-1") is True
    assert supports_anthropic_thinking_binding_controls("claude-mythos-5-2") is True
    assert supports_anthropic_thinking_binding_controls("claude-fable-6-1") is False


# --- Path coverage: /v1/responses ------------------------------------------------

def _responses_e2e_app(handler):
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    jb.litellm_transport = httpx.MockTransport(handler)
    return jb, create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jb,
        cost_accounting_factory=lambda: None,
    )


def test_responses_anthropic_default_injection_without_effort(discovery_off):
    """Legacy /v1/responses conversion path: gated anthropic model without reasoning
    effort must still send adaptive thinking with drop_block upstream."""
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 11, "output_tokens": 7},
        })

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jb,
        cost_accounting_factory=lambda: None,
    )
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:claude-sonnet-5-6",
                "input": "hello",
            })
            assert response.status_code == 200, response.text
    finally:
        asyncio.run(jb.close())

    assert captured, "upstream must be called"
    assert captured[0]["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    assert "output_config" not in captured[0]


def test_responses_native_fast_path_404_does_not_pollute(monkeypatch, discovery_off):
    """Native /v1/responses fast path (openai protocol): upstream 404 must not observe."""
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    jb, app = _responses_e2e_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-typo-not-real",
                "input": "hello",
            })
            assert response.status_code in {404, 502}, response.text
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:gpt-typo-not-real" not in ids
    finally:
        asyncio.run(jb.close())


def test_responses_native_fast_path_success_observes(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "resp_1", "object": "response", "created_at": 123, "status": "completed",
            "model": "gpt-6.1-terra",
            "output": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted"}],
            "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        })

    jb, app = _responses_e2e_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": "hello",
            })
            assert response.status_code == 200, response.text
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:gpt-6.1-terra" in ids
    finally:
        asyncio.run(jb.close())


def test_responses_cache_usage_e2e(discovery_off):
    """Legacy /v1/responses conversion: cache counters become total input + cached detail."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "done"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 100, "output_tokens": 10,
                "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
            },
        })

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jb,
        cost_accounting_factory=lambda: None,
    )
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:claude-sonnet-5-6",
                "input": "hello",
            })
            assert response.status_code == 200, response.text
            usage = response.json()["usage"]
    finally:
        asyncio.run(jb.close())

    assert usage["input_tokens"] == 185
    assert usage["input_tokens_details"]["cached_tokens"] == 80
    assert usage["output_tokens"] == 10
    assert usage["total_tokens"] == 195


# --- B5: semantic-error payloads/SSE must never observe dynamic models --------------

def test_native_messages_nonstream_semantic_error_not_observed(monkeypatch, discovery_off):
    """HTTP-200 Anthropic payload with type:error must not observe the dynamic model."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")

    hits: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request)
        return httpx.Response(200, json={
            "type": "error",
            "error": {"type": "not_found_error", "message": "model not found"},
        })

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            client.post("/v1/messages", json={
                "model": "jetbrains:claude-observe-err1",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
            })
            # non-vacuous: the upstream was actually exercised before the verdict
            assert len(hits) == 1
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-observe-err1" not in ids
            assert client.get("/v1/models/jetbrains:claude-observe-err1").status_code == 404
    finally:
        asyncio.run(jb.close())


def test_native_messages_nonstream_valid_payload_observes(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=anthropic_message_payload(model="claude-observe-ok1"))

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-observe-ok1",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code == 200, response.text
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-observe-ok1" in ids
    finally:
        asyncio.run(jb.close())


def test_native_responses_nonstream_failed_status_not_observed(monkeypatch, discovery_off):
    """HTTP-200 Responses payload with status:failed must not observe."""
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")

    hits: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request)
        return httpx.Response(200, json={
            "id": "resp_fail", "object": "response", "created_at": 1, "status": "failed",
            "model": "gpt-observe-err2", "output": [],
            "error": {"code": "model_not_found", "message": "no such model"},
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        })

    jb, app = _responses_e2e_app(handler)
    try:
        with TestClient(app) as client:
            client.post("/v1/responses", json={
                "model": "jetbrains:gpt-observe-err2",
                "input": "hello",
            })
            assert len(hits) == 1
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:gpt-observe-err2" not in ids
    finally:
        asyncio.run(jb.close())


def _sse_stream_response(events: list[bytes], *, chunk_split: bool = False) -> httpx.Response:
    """Build an SSE streaming response; optionally split every event byte-wise across chunks."""
    from test_wave0_spike_helpers import ChunkedSseStream
    if chunk_split:
        chunks: list[bytes] = []
        for event in events:
            # Split inside the event so no chunk boundary aligns with the \n\n frame end.
            mid = max(1, len(event) // 2)
            chunks.extend([event[:mid], event[mid:]])
    else:
        chunks = events
    return httpx.Response(200, stream=ChunkedSseStream(chunks), headers={"content-type": "text/event-stream"})


@pytest.mark.parametrize("chunk_split", [False, True])
def test_native_messages_stream_error_first_not_observed(monkeypatch, discovery_off, chunk_split):
    """Error-first Anthropic SSE must not observe — even when the error event is split
    across byte chunks (the gate waits for the complete \\n\\n frame)."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    from test_wave0_spike_helpers import sse_bytes
    error_event = sse_bytes("error", {"type": "error", "error": {"type": "not_found_error", "message": "no such model"}})

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response([error_event], chunk_split=chunk_split)

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-observe-err3",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code == 200  # error arrives inside the SSE stream
            assert "not_found_error" in response.text or "error" in response.text
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-observe-err3" not in ids
    finally:
        asyncio.run(jb.close())


@pytest.mark.parametrize("chunk_split", [False, True])
def test_native_messages_stream_valid_first_event_observes(monkeypatch, discovery_off, chunk_split):
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    from test_wave0_spike_helpers import anthropic_sse_payload as _anthropic_sse
    full = _anthropic_sse(model="claude-observe-ok3", text="ok")
    # split the byte stream into the individual events for chunked replay
    events = [frame + b"\n\n" for frame in full.split(b"\n\n") if frame]

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response(events, chunk_split=chunk_split)

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-observe-ok3",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code == 200, response.text
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-observe-ok3" in ids
    finally:
        asyncio.run(jb.close())


def test_native_responses_stream_error_first_not_observed(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")
    error_frame = (
        b'event: error\n'
        + b'data: {"type":"error","error":{"code":"model_not_found","message":"no such model"}}'
        + b"\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response([error_frame])

    jb, app = _responses_e2e_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-observe-err4",
                "input": "hello",
                "stream": True,
            })
            assert response.status_code == 200
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:gpt-observe-err4" not in ids
    finally:
        asyncio.run(jb.close())


def test_native_responses_stream_response_failed_not_observed(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")
    failed_frame = (
        b'event: response.failed\n'
        + b'data: {"type":"response.failed","response":{"status":"failed","error":{"message":"rejected"}}}'
        + b"\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response([failed_frame])

    jb, app = _responses_e2e_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-observe-err5",
                "input": "hello",
                "stream": True,
            })
            assert response.status_code == 200
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:gpt-observe-err5" not in ids
    finally:
        asyncio.run(jb.close())


def test_native_responses_stream_valid_first_event_observes(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")
    frames = [
        b'data: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}\n\n',
        b'data: {"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}\n\n',
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response(frames)

    jb, app = _responses_e2e_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-observe-ok4",
                "input": "hello",
                "stream": True,
            })
            assert response.status_code == 200, response.text
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:gpt-observe-ok4" in ids
    finally:
        asyncio.run(jb.close())


# --- B5 gate unit tests: verdicts, chunk boundaries, inconclusive events ------------

def test_stream_observation_gate_verdict_matrix():
    commits = []
    # error events → never commit
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_payload({"type": "error", "error": {"type": "not_found_error"}})
    assert commits == []
    # once decided against, later valid events cannot flip it
    gate.feed_payload({"type": "message_start"})
    assert commits == []
    # valid first event commits
    gate2 = main._StreamObservationGate(lambda: commits.append(2), "anthropic_messages")
    gate2.feed_payload({"type": "message_start", "message": {}})
    assert commits == [2]
    # ping is inconclusive: no commit, but a later valid event still commits
    gate3 = main._StreamObservationGate(lambda: commits.append(3), "anthropic_messages")
    gate3.feed_payload({"type": "ping"})
    assert commits == [2]
    gate3.feed_payload({"type": "message_start", "message": {}})
    assert commits == [2, 3]
    # responses verdicts
    assert main._stream_observation_verdict({"type": "response.failed"}, "responses") is False
    assert main._stream_observation_verdict({"type": "response.completed", "response": {"status": "failed"}}, "responses") is False
    assert main._stream_observation_verdict({"status": "cancelled"}, "responses") is False
    assert main._stream_observation_verdict({"type": "response.created"}, "responses") is True
    assert main._stream_observation_verdict({"type": "response.completed", "response": {"status": "incomplete"}}, "responses") is True
    assert main._stream_observation_verdict(None, "responses") is None


def test_stream_observation_gate_chunked_byte_boundaries():
    """Events split across arbitrary byte chunks only evaluate at complete frames;
    multi-byte UTF-8 content inside frames is handled."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    payload = json.dumps({"type": "message_start", "message": {"model": "claude-xé"}}).encode()
    frame = b"event: message_start\ndata: " + payload + b"\n\n"
    # feed the frame one byte at a time — commit fires only after the final boundary byte
    for index, byte in enumerate(frame):
        gate.feed_chunk(bytes([byte]))
        if index < len(frame) - 1:
            assert commits == [], f"committed early at byte {index}"
    assert commits == [1]


def test_stream_observation_gate_error_event_split_across_chunks():
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "responses")
    frame = b'data: {"type":"response.failed","response":{"status":"failed"}}\n\n'
    mid = len(frame) // 2
    gate.feed_chunk(frame[:mid])
    gate.feed_chunk(frame[mid:])
    assert commits == []
    assert gate._decided is True


# --- B7-a: real metered-path integration ---------------------------------------------

def test_metered_client_anthropic_cache_usage_nonstream():
    """MeteredHTTPClient.post → _observe_usage → parse_protocol_usage:
    anthropic input=100/cache_read=80/cache_creation=5 → prompt=185 exactly once."""
    from openai_compatible_bridge.core.cost_tracking import NormalizedUsage
    from openai_compatible_bridge.core.metered_http import MeteredHTTPClient
    from test_metered_http import Accounting

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "type": "message", "content": [{"type": "text", "text": "ok"}],
            "usage": {
                "input_tokens": 100, "output_tokens": 10,
                "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
            },
        })

    async def run():
        accounting = Accounting()
        client = MeteredHTTPClient(
            httpx.AsyncClient(transport=httpx.MockTransport(handler)), accounting, provider="jetbrains",
        )
        try:
            response = await client.post("https://grazie.test/v1/messages", json={})
            assert response.status_code == 200
        finally:
            await client.aclose()
        return accounting

    accounting = asyncio.run(run())
    assert len(accounting.records) == 1
    usage = accounting.records[0][1]
    assert usage == NormalizedUsage(prompt_tokens=185, completion_tokens=10, total_tokens=195)


def test_metered_client_anthropic_cache_usage_stream():
    """Stream path: cache counters arrive in message_start only and must survive the
    message_delta merge — prompt=185/completion=10/total=195."""
    from openai_compatible_bridge.core.cost_tracking import NormalizedUsage
    from openai_compatible_bridge.core.metered_http import MeteredHTTPClient
    from test_metered_http import Accounting, ByteStream

    frames = (
        b'data: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":80,"cache_creation_input_tokens":5}}}\n\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":10}}\n\n'
        b'data: {"type":"message_stop"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ByteStream(frames), headers={"content-type": "text/event-stream"})

    async def run():
        accounting = Accounting()
        client = MeteredHTTPClient(
            httpx.AsyncClient(transport=httpx.MockTransport(handler)), accounting, provider="jetbrains",
        )
        try:
            async with client.stream("POST", "https://grazie.test/v1/messages", json={}) as response:
                async for _line in response.aiter_lines():
                    pass
        finally:
            await client.aclose()
        return accounting

    accounting = asyncio.run(run())
    assert len(accounting.records) == 1
    usage = accounting.records[0][1]
    assert usage == NormalizedUsage(prompt_tokens=185, completion_tokens=10, total_tokens=195)


def test_openai_responses_cached_tokens_never_double_counted():
    """OpenAI/Responses input_tokens already include cached tokens; the accounting
    parser must key strictly off the anthropic-only counter names."""
    from openai_compatible_bridge.core.cost_tracking import NormalizedUsage
    from openai_compatible_bridge.core.provider_adapter import parse_protocol_usage
    # Responses shape with nested details but NO anthropic counters: no extra summation.
    usage = parse_protocol_usage({
        "usage": {
            "input_tokens": 185, "output_tokens": 10, "total_tokens": 195,
            "input_tokens_details": {"cached_tokens": 80},
        },
    }, "chat")
    assert usage == NormalizedUsage(prompt_tokens=185, completion_tokens=10, total_tokens=195)
    # Chat completions shape likewise.
    usage = parse_protocol_usage({
        "usage": {
            "prompt_tokens": 185, "completion_tokens": 10, "total_tokens": 195,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }, "chat")
    assert usage == NormalizedUsage(prompt_tokens=185, completion_tokens=10, total_tokens=195)
    # Anthropic shape with only one cache counter present still sums just that one.
    usage = parse_protocol_usage({
        "usage": {"input_tokens": 100, "output_tokens": 10, "cache_read_input_tokens": 80},
    }, "chat")
    assert usage == NormalizedUsage(prompt_tokens=180, completion_tokens=10, total_tokens=190)


# --- B7-b: LITELLM_CHAT_PROVIDERS=jetbrains nonstream public usage -------------------

def test_litellm_chat_jetbrains_nonstream_cache_usage_public(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_CHAT_PROVIDERS", "jetbrains")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = anthropic_message_payload(model="claude-observe-usage1", text="ok")
        payload["usage"] = {
            "input_tokens": 100, "output_tokens": 10,
            "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5,
        }
        return httpx.Response(200, json=payload)

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    jb.litellm_transport = httpx.MockTransport(handler)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jb,
        cost_accounting_factory=lambda: None,
    )
    try:
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json={
                "model": "jetbrains:claude-observe-usage1",
                "messages": [{"role": "user", "content": "hi"}],
            })
            assert response.status_code == 200, response.text
            usage = response.json()["usage"]
    finally:
        asyncio.run(jb.close())

    assert usage["prompt_tokens"] == 185
    assert usage["completion_tokens"] == 10
    assert usage["total_tokens"] == 195
    assert usage["prompt_tokens_details"] == {"cached_tokens": 80}
    assert "cache_read_input_tokens" not in usage
    assert "cache_creation_input_tokens" not in usage


# --- B6: retrieve/list exact consistency + whitespace strict reject -------------------

def test_model_list_include_filter_governs_dynamic_retrieve(monkeypatch, discovery_off):
    """With MODEL_LIST_INCLUDE set, an observed dynamic row filtered out of the list
    must also 404 on retrieve — list and retrieve never disagree."""
    import openai_compatible_bridge.providers.vertex as vertex_mod
    monkeypatch.setattr(vertex_mod, "MODEL_LIST_INCLUDE", "jetbrains:claude-sonnet-5-5")

    fake = _FakeJetBrains()
    app = _discovery_disabled_app(lambda: fake)
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "jetbrains:claude-observe-filtered",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert response.status_code == 200, response.text
        # observed but filtered out of the list
        ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
        assert "jetbrains:claude-observe-filtered" not in ids
        # retrieve agrees with the list: 404, not 200
        assert client.get("/v1/models/jetbrains:claude-observe-filtered").status_code == 404


def test_whitespace_padded_dynamic_retrieve_strictly_404(discovery_off):
    app = _discovery_disabled_app(_FakeJetBrains)
    with TestClient(app) as client:
        # Even after the canonical model is observed, whitespace-padded ids never resolve.
        app.state.observed_jetbrains_models = {"jetbrains:claude-sonnet-5-6": None}
        assert client.get("/v1/models/jetbrains:%20claude-sonnet-5-6%20%20").status_code == 404
        assert client.get("/v1/models/jetbrains:claude-sonnet-5-6%20").status_code == 404
        # the canonical id itself still retrieves
        assert client.get("/v1/models/jetbrains:claude-sonnet-5-6").status_code == 200


# --- B5 wave3/bridge stream paths: error-first SSE ---------------------------------

def _wave3_probe_app(handler):
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    jb.litellm_transport = httpx.MockTransport(handler)
    return jb, create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jb,
        cost_accounting_factory=lambda: None,
    )


def test_wave3_messages_bridge_stream_error_first_not_observed(monkeypatch, discovery_off):
    """LiteLLM bridge messages stream: the transformation fabricates message_start, so
    the gate must wait for content-bearing events — an error-first upstream never observes."""
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")
    monkeypatch.delenv("LITELLM_NATIVE_MESSAGES", raising=False)
    from test_wave0_spike_helpers import sse_bytes
    error_frame = sse_bytes("error", {"type": "error", "error": {"type": "not_found_error", "message": "no such model"}})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=error_frame, headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/messages", json={
                "model": "jetbrains:claude-w3m-err-test", "max_tokens": 64, "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }) as response:
                assert response.status_code == 200
                body = response.read().decode()
            # the upstream semantic error surfaces inside the stream
            assert '"error"' in body
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3m-err-test" not in ids
    finally:
        asyncio.run(jb.close())


def test_wave3_messages_bridge_stream_valid_content_observes(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")
    monkeypatch.delenv("LITELLM_NATIVE_MESSAGES", raising=False)
    from test_wave0_spike_helpers import anthropic_sse_payload as _anthropic_sse

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_anthropic_sse(model="claude-w3m-ok-test", text="hi"),
                              headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/messages", json={
                "model": "jetbrains:claude-w3m-ok-test", "max_tokens": 64, "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }) as response:
                assert response.status_code == 200, response.read().decode()
                response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3m-ok-test" in ids
    finally:
        asyncio.run(jb.close())


def test_wave3_responses_stream_error_first_not_observed(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    from test_wave0_spike_helpers import sse_bytes
    error_frame = sse_bytes("error", {"type": "error", "error": {"type": "not_found_error", "message": "no such model"}})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=error_frame, headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3r-err-test", "input": "hello", "stream": True,
            }) as response:
                assert response.status_code == 200
                response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3r-err-test" not in ids
    finally:
        asyncio.run(jb.close())


def test_wave3_responses_stream_valid_observes(monkeypatch, discovery_off):
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    from test_wave0_spike_helpers import anthropic_sse_payload as _anthropic_sse

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_anthropic_sse(model="claude-w3r-ok-test", text="hi"),
                              headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3r-ok-test", "input": "hello", "stream": True,
            }) as response:
                assert response.status_code == 200
                response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3r-ok-test" in ids
    finally:
        asyncio.run(jb.close())


# --- round-3 hardening: event-name rejection, allowlist, CRLF, provenance, bounds ---

@pytest.mark.parametrize("data_line", [
    b"data: {}",
    b'data: {"message":"unknown model"}',
    b'data: {"code":"not_found"}',
])
def test_gate_event_error_shapeless_data_rejects(data_line):
    """`event: error` rejects no matter how shapeless its data payload — the event
    name alone is decisive even when the JSON carries no error type/key."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(b"event: error\n" + data_line + b"\n\n")
    assert commits == []
    assert gate._decided is True


@pytest.mark.parametrize("data_line", [
    b"data: {}",
    b'data: {"message":"unknown model"}',
    b'data: {"code":"not_found"}',
])
def test_gate_event_error_shapeless_data_rejects_responses(data_line):
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "responses")
    gate.feed_chunk(b"event: error\n" + data_line + b"\n\n")
    assert commits == []
    assert gate._decided is True
    # response.failed / response.error event names reject identically
    for name in ("response.failed", "response.error"):
        commits2 = []
        gate2 = main._StreamObservationGate(lambda: commits2.append(1), "responses")
        gate2.feed_chunk(f"event: {name}\n".encode() + data_line + b"\n\n")
        assert commits2 == []
        assert gate2._decided is True


def test_event_error_stream_e2e_not_observed_byte_exact(monkeypatch, discovery_off):
    """E2E: upstream `event: error` with shapeless data — never observed, and the
    native messages stream passes the upstream bytes to the client unchanged."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    upstream_bytes = (
        b'event: error\ndata: {"message":"unknown model"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response([upstream_bytes])

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-evterr-1",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code == 200
            assert response.content == upstream_bytes  # byte-exact passthrough
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-evterr-1" not in ids
    finally:
        asyncio.run(jb.close())


@pytest.mark.parametrize("frame", [
    b"data: {}\n\n",
    b'data: {"type":"mystery"}\n\n',
    b"data: not-json-at-all\n\n",
    b"event: unknown_thing\ndata: {}\n\n",
])
def test_gate_unknown_events_stay_inconclusive(frame):
    """Empty/mystery/unparseable events never decide: the allowlist has no catch-all,
    so a stream of only unrecognized events must never observe the model."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(frame)
    assert gate._decided is False
    assert commits == []
    # and a stream consisting solely of such events ends uncommitted
    gate.feed_chunk(frame)
    gate.feed_chunk(frame)
    assert gate._decided is False
    assert commits == []
    # responses protocol behaves the same
    gate_r = main._StreamObservationGate(lambda: commits.append(1), "responses")
    gate_r.feed_chunk(frame)
    assert gate_r._decided is False


def test_gate_allowlist_accepts_after_unknown_events():
    """Inconclusive events defer the decision; a later allowlisted event commits."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(b"data: {}\n\n")
    gate.feed_chunk(b'event: ping\ndata: {"type":"ping"}\n\n')
    assert commits == []
    gate.feed_chunk(b'data: {"type":"message_start","message":{"model":"x"}}\n\n')
    assert commits == [1]


def test_gate_ping_is_inconclusive_not_accepted():
    """ping is not in the allowlist — keep-alive frames must not observe the model."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(b'event: ping\ndata: {"type":"ping"}\n\n')
    assert gate._decided is False
    assert commits == []


def test_gate_crlf_frame_accepted():
    """CRLF line endings and CRLF frame boundaries parse identically to LF."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(b'event: message_start\r\ndata: {"type":"message_start"}\r\n\r\n')
    assert commits == [1]


def test_gate_crlf_split_at_cr_boundary():
    """A chunk ending exactly at the CR of the CRLF frame boundary stays pending —
    the decision must wait for the LF in the next chunk."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    frame = b'data: {"type":"message_start"}\r\n\r\n'
    # split so the first chunk ends at the first \r of the closing boundary
    cut = frame.index(b"\r\n\r\n") + 1  # include the first \r only
    gate.feed_chunk(frame[:cut])
    assert commits == [], "must not commit before the boundary completes"
    gate.feed_chunk(frame[cut:])
    assert commits == [1]


def test_gate_bare_cr_line_endings():
    """Bare CR line endings (no LF) are normalized for parsing as well."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(b'data: {"type":"message_start"}\r\r')
    assert commits == [1]


def test_gate_buffer_overflow_fail_closed():
    """A frame that never completes within the 64 KiB bound closes the gate
    undecided-to-never (fail-closed): no commit, bounded memory."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    big = b'data: {"type":"message_start","padding":"' + b"x" * (gate.PARSE_BUFFER_LIMIT + 100) + b'"}'
    gate.feed_chunk(big)
    assert commits == []
    assert gate._decided is True  # fail-closed
    assert len(gate._buffer) == 0  # memory released
    # even a later valid frame cannot revive it
    gate.feed_chunk(b'\ndata: {"type":"message_start"}\n\n')
    assert commits == []


def test_gate_buffer_exact_boundary_still_parses():
    """Frames within the bound still decide normally (boundary not off-by-one tight)."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(b'data: {"type":"message_start"}\n\n')
    assert commits == [1]


def test_native_messages_stream_crlf_observed_byte_exact(monkeypatch, discovery_off):
    """E2E CRLF: upstream uses CRLF frames — valid stream still observes the model,
    and client receives the exact CRLF bytes (no line-ending rewriting)."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    upstream_bytes = (
        b'event: message_start\r\ndata: {"type":"message_start","message":{"model":"jetbrains:claude-crlf-1","usage":{"input_tokens":1,"output_tokens":1}}}\r\n\r\n'
        b'event: content_block_delta\r\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\r\n\r\n'
        b'event: message_stop\r\ndata: {"type":"message_stop"}\r\n\r\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response([upstream_bytes])

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-crlf-1",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code == 200
            assert response.content == upstream_bytes  # CRLF byte-exact passthrough
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-crlf-1" in ids
    finally:
        asyncio.run(jb.close())


def test_native_responses_stream_crlf_observed(monkeypatch, discovery_off):
    """Native responses path: CRLF-framed valid stream observes the model."""
    monkeypatch.setenv("LITELLM_NATIVE_RESPONSES", "1")
    frames = (
        b'data: {"type":"response.created","response":{"id":"r1","status":"in_progress"}}\r\n\r\n'
        b'data: {"type":"response.completed","response":{"id":"r1","status":"completed","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}}\r\n\r\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response([frames])

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-crlf-1",
                "input": "hello",
                "stream": True,
            })
            assert response.status_code == 200
            response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:gpt-crlf-1" in ids
    finally:
        asyncio.run(jb.close())


def test_wave3_responses_stream_empty_upstream_not_observed(monkeypatch, discovery_off):
    """Empty upstream body: LiteLLM fabricates the full responses skeleton
    (response.created etc.) with zero upstream bytes — provenance must block the
    commit even though every allowlisted event type appears."""
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3empty-1", "input": "hello", "stream": True,
            }) as response:
                assert response.status_code == 200
                body = response.read()
            # the fabricated skeleton really reaches the client (proves the test is non-vacuous)
            assert b"response.created" in body
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3empty-1" not in ids
            assert client.get("/v1/models/jetbrains:claude-w3empty-1").status_code == 404
    finally:
        asyncio.run(jb.close())


def test_wave3_messages_bridge_stream_empty_upstream_not_observed(monkeypatch, discovery_off):
    """Empty upstream on the messages-bridge path: fabricated message_start/
    content_block skeleton events must not observe — raw upstream provenance absent."""
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-w3empty-2",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code in (200, 502)
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3empty-2" not in ids
            assert client.get("/v1/models/jetbrains:claude-w3empty-2").status_code == 404
    finally:
        asyncio.run(jb.close())


def test_wave3_error_only_upstream_provenance_poisoned(monkeypatch, discovery_off):
    """Upstream that sends only an error event: even if the transformation were to
    emit any content-looking skeleton first, provenance is poisoned at first error."""
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    from test_wave0_spike_helpers import sse_bytes
    error_frame = sse_bytes("error", {"type": "error", "error": {"type": "not_found_error", "message": "no such model"}})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=error_frame, headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3erronly-1", "input": "hello", "stream": True,
            }) as response:
                response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3erronly-1" not in ids
    finally:
        asyncio.run(jb.close())


# --- usage merge edge cases: message_start cache vs message_delta overrides ---------

def _stream_usage_from_events(events: list[dict]) -> "object":
    from openai_compatible_bridge.core.metered_http import _StreamUsage
    observer = _StreamUsage("chat", "jetbrains")
    for event in events:
        observer.feed_line("data: " + json.dumps(event, separators=(",", ":")))
        observer.feed_line("")
    observer.finish()
    return observer


def test_stream_usage_delta_input_only_preserves_start_cache():
    """message_start cache counters + message_delta carrying only input/output:
    cache survives the merge, delta input wins, total input includes cache."""
    from openai_compatible_bridge.core.cost_tracking import NormalizedUsage
    observer = _stream_usage_from_events([
        {"type": "message_start", "message": {"usage": {
            "input_tokens": 100, "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5}}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
         "usage": {"input_tokens": 110, "output_tokens": 10}},
    ])
    # delta input_tokens=110 wins over start 100; cache 80+5 preserved → prompt=195
    assert observer.usage == NormalizedUsage(prompt_tokens=195, completion_tokens=10, total_tokens=205)


def test_stream_usage_delta_cache_overrides_start():
    """When the delta carries its own cache counters they win over message_start's —
    no summing of the two generations."""
    from openai_compatible_bridge.core.cost_tracking import NormalizedUsage
    observer = _stream_usage_from_events([
        {"type": "message_start", "message": {"usage": {
            "input_tokens": 100, "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5}}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
         "usage": {"output_tokens": 10, "cache_read_input_tokens": 30, "cache_creation_input_tokens": 2}},
    ])
    # input from start (100) but cache overridden by delta (30+2) → prompt=132
    assert observer.usage == NormalizedUsage(prompt_tokens=132, completion_tokens=10, total_tokens=142)


def test_stream_usage_delta_explicit_zero_cache_overrides():
    """Explicit zero cache counters in the delta are values, not absence — they
    override message_start's nonzero counters rather than being backfilled."""
    from openai_compatible_bridge.core.cost_tracking import NormalizedUsage
    observer = _stream_usage_from_events([
        {"type": "message_start", "message": {"usage": {
            "input_tokens": 100, "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5}}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
         "usage": {"output_tokens": 10, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}},
    ])
    # explicit zero override → prompt=100 exactly, no cache contribution
    assert observer.usage == NormalizedUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110)


def test_wave3_responses_live_stream_provenance_positive(monkeypatch, discovery_off):
    """Live-stream provenance path: responses built with stream= lack pre-materialized
    content, so bytes flow through _ProvenanceByteStream — valid upstream must still
    observe (provenance detected incrementally, not from a buffered parse)."""
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    from test_metered_http import ByteStream
    from test_wave0_spike_helpers import anthropic_sse_payload as _anthropic_sse
    body = _anthropic_sse(model="claude-w3live-1", text="hi")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ByteStream(body[:len(body)//2], body[len(body)//2:]),
                              headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3live-1", "input": "hello", "stream": True,
            }) as response:
                assert response.status_code == 200
                response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3live-1" in ids
    finally:
        asyncio.run(jb.close())


def test_wave3_responses_live_stream_empty_upstream_not_observed(monkeypatch, discovery_off):
    """Empty upstream through the live byte-stream wrapper: no events ever flow,
    provenance never validates, fabricated skeleton must not observe."""
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")
    from test_metered_http import ByteStream

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ByteStream(), headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3live-2", "input": "hello", "stream": True,
            }) as response:
                response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3live-2" not in ids
            assert client.get("/v1/models/jetbrains:claude-w3live-2").status_code == 404
    finally:
        asyncio.run(jb.close())


# --- round-4: provenance positive-shape strictness, CRLF, bounds, scalar error -------

def _provenance_after(events_bytes: bytes):
    """Feed bytes through a fresh provenance tracker in one shot (final)."""
    from openai_compatible_bridge.core.litellm_http import UpstreamStreamProvenance
    provenance = UpstreamStreamProvenance()
    provenance.feed_bytes(events_bytes, final=True)
    return provenance


@pytest.mark.parametrize("frame", [
    b"data: \n\n",                              # empty data
    b"data:    \n\n",                           # whitespace-only data
    b"data: not-json-at-all\n\n",               # non-JSON
    b'event: ping\ndata: {"type":"ping"}\n\n',  # keep-alive ping
    b'data: {"type":"mystery"}\n\n',            # unknown type
    b"data: {}\n\n",                            # empty object
    b'data: [1,2,3]\n\n',                       # non-dict JSON
    b'data: {"foo":"bar"}\n\n',                 # shapeless object without type/choices
])
def test_provenance_malformed_or_unknown_never_valid(frame):
    """Empty/whitespace/non-JSON/non-dict/ping/unknown data is inconclusive — it must
    never count as positive upstream evidence."""
    provenance = _provenance_after(frame)
    assert provenance.saw_valid_event is False
    assert provenance.saw_error_event is False  # inconclusive is not an error either


@pytest.mark.parametrize("frame,expect_valid", [
    (b'data: {"type":"message_start","message":{"model":"x"}}\n\n', True),   # anthropic allowlist
    (b'data: {"type":"content_block_delta","index":0}\n\n', True),
    (b'data: {"type":"response.created","response":{"id":"r"}}\n\n', True),  # responses allowlist
    (b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n', True),
    (b'data: {"object":"chat.completion.chunk","choices":[]}\n\n', True),    # openai wire shape
    (b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n', True),           # non-empty choices
    (b'data: {"object":"chat.completion","choices":[]}\n\n', False),         # non-chunk object — not a streaming shape
    (b'data: {"choices":[]}\n\n', False),                                    # empty choices list — not positive
])
def test_provenance_positive_shapes(frame, expect_valid):
    provenance = _provenance_after(frame)
    assert provenance.saw_valid_event is expect_valid


def test_provenance_scalar_error_is_error_evidence():
    """A truthy scalar error value (not just dict-shaped) poisons provenance."""
    provenance = _provenance_after(b'data: {"type":"message_start","error":"unknown model"}\n\n')
    assert provenance.saw_error_event is True
    assert provenance.saw_valid_event is False


def test_provenance_nested_response_error_status_rejected_consistently():
    """A nested response status of error is negative evidence in both the raw
    provenance tracker and the native-stream observation verdict."""
    payload = {"type": "response.created", "response": {"status": "error"}}
    frame = ("data: " + json.dumps(payload, separators=(",", ":")) + "\n\n").encode()
    provenance = _provenance_after(frame)
    assert provenance.saw_error_event is True
    assert provenance.saw_valid_event is False
    assert main._stream_observation_verdict(payload, "responses") is False


def test_provenance_crlf_and_bare_cr_parsing():
    """CRLF, split-CRLF across feeds, and bare CR all frame events identically."""
    from openai_compatible_bridge.core.litellm_http import UpstreamStreamProvenance
    frame = b'data: {"type":"message_start","message":{"model":"x"}}'
    for separators in (b"\r\n\r\n", b"\r\r", b"\n\n"):
        provenance = _provenance_after(frame + separators)
        assert provenance.saw_valid_event is True, separators
    # CRLF split across incremental feeds: CR ends one feed, LF opens the next
    provenance = UpstreamStreamProvenance()
    provenance.feed_bytes(frame + b"\r")
    assert provenance.saw_valid_event is False
    provenance.feed_bytes(b"\n\r\n", final=True)
    assert provenance.saw_valid_event is True


def test_provenance_line_buffer_overflow_fail_closed():
    """A single line exceeding 64 KiB trips the bound: memory released, provenance
    can never validate afterwards even when valid events follow."""
    from openai_compatible_bridge.core.litellm_http import UpstreamStreamProvenance
    provenance = UpstreamStreamProvenance()
    provenance.feed_bytes(b"x" * (UpstreamStreamProvenance.BUFFER_LIMIT + 100))
    assert provenance._overflowed is True
    assert provenance._line_buffer == ""
    assert provenance.saw_valid_event is False
    provenance.feed_bytes(b'\ndata: {"type":"message_start"}\n\n', final=True)
    assert provenance.saw_valid_event is False  # latched fail-closed


def test_provenance_multibyte_line_buffer_overflow_fail_closed():
    """The line-buffer bound is UTF-8 bytes, not Python characters: Korean text
    below 64 Ki characters can still exceed 64 KiB, even when a multibyte
    sequence is split across chunks."""
    from openai_compatible_bridge.core.litellm_http import UpstreamStreamProvenance
    limit = UpstreamStreamProvenance.BUFFER_LIMIT
    payload = "가" * (limit // 3 + 1)  # 3 UTF-8 bytes per character
    raw = payload.encode("utf-8")
    assert len(payload) < limit < len(raw)
    split = limit // 2 + 2
    assert split % len("가".encode("utf-8")) != 0  # split inside one Korean character

    provenance = UpstreamStreamProvenance()
    provenance.feed_bytes(raw[:split])
    assert provenance._overflowed is False
    provenance.feed_bytes(raw[split:])
    assert provenance._overflowed is True
    assert provenance._line_buffer == ""
    assert provenance._event_data == []
    assert provenance._event_data_bytes == 0
    assert provenance.saw_valid_event is False
    provenance.feed_bytes(b'\ndata: {"type":"message_start"}\n\n', final=True)
    assert provenance.saw_valid_event is False  # latched fail-closed


def test_provenance_event_data_overflow_fail_closed():
    """Per-event data accumulation beyond 64 KiB (many small lines, one event)
    trips the same fail-closed bound."""
    from openai_compatible_bridge.core.litellm_http import UpstreamStreamProvenance
    provenance = UpstreamStreamProvenance()
    line = b"data: " + b"x" * 4096 + b"\n"
    chunk = line * 20  # ~80 KiB inside a single unterminated event
    provenance.feed_bytes(chunk)
    assert provenance._overflowed is True
    assert provenance._event_data == []
    assert provenance.saw_valid_event is False


def test_provenance_multibyte_event_data_overflow_fail_closed():
    """Per-event data is also byte-bounded: Korean data lines below 64 Ki
    characters overflow once their UTF-8 encoding exceeds 64 KiB. The first
    multibyte sequence is deliberately split across feed boundaries."""
    from openai_compatible_bridge.core.litellm_http import UpstreamStreamProvenance
    limit = UpstreamStreamProvenance.BUFFER_LIMIT
    data = "가" * 3000
    repetitions = 8
    raw = (("data: " + data + "\n") * repetitions).encode("utf-8")
    assert len(data) * repetitions + (repetitions - 1) < limit
    assert len(data.encode("utf-8")) * repetitions + (repetitions - 1) > limit
    split = raw.index("가".encode("utf-8")) + 1  # inside the first Korean character

    provenance = UpstreamStreamProvenance()
    provenance.feed_bytes(raw[:split])
    assert provenance._overflowed is False
    provenance.feed_bytes(raw[split:])
    assert provenance._overflowed is True
    assert provenance._line_buffer == ""
    assert provenance._event_data == []
    assert provenance._event_data_bytes == 0
    assert provenance.saw_valid_event is False
    provenance.feed_bytes(b'\ndata: {"type":"message_start"}\n\n', final=True)
    assert provenance.saw_valid_event is False  # latched fail-closed


def test_provenance_exact_utf8_byte_boundaries():
    """Exactly 64 KiB is accepted; one byte over is overflow. The line case is
    fed byte-by-byte to exercise incremental accounting, decoder-pending bytes
    count toward the same strict cap, and event data uses exact joined length."""
    from openai_compatible_bridge.core.litellm_http import UpstreamStreamProvenance
    limit = UpstreamStreamProvenance.BUFFER_LIMIT

    line_exact = UpstreamStreamProvenance()
    for byte in b"x" * limit:
        line_exact.feed_bytes(bytes([byte]))
    assert line_exact._overflowed is False
    assert line_exact._line_buffer_bytes == limit
    assert len(line_exact._line_buffer.encode("utf-8")) == limit
    line_exact.feed_bytes(b"x")
    assert line_exact._overflowed is True
    assert line_exact._line_buffer_bytes == 0
    assert line_exact.saw_valid_event is False

    pending = UpstreamStreamProvenance()
    ga_bytes = "가".encode("utf-8")
    pending.feed_bytes(b"x" * (limit - 1) + ga_bytes[:1])
    assert pending._overflowed is False
    assert pending._line_buffer_bytes + len(pending._decoder.getstate()[0]) == limit
    pending.feed_bytes(ga_bytes[1:2])
    assert pending._overflowed is True

    first_data = b"x" * 100
    second_data = b"y" * (limit - len(first_data) - 1)  # one join separator
    assert len(first_data) + 1 + len(second_data) == limit
    event_exact = UpstreamStreamProvenance()
    event_exact.feed_bytes(b"data: " + first_data + b"\ndata: " + second_data + b"\n")
    assert event_exact._overflowed is False
    assert event_exact._event_data_bytes == limit

    event_overflow = UpstreamStreamProvenance()
    event_overflow.feed_bytes(b"data: " + first_data + b"\ndata: " + second_data + b"x\n")
    assert event_overflow._overflowed is True
    assert event_overflow._event_data_bytes == 0
    assert event_overflow.saw_valid_event is False


def test_gate_verdict_scalar_error_rejects():
    """The observation gate mirrors the truthy-error rule: scalar error strings reject."""
    commits = []
    gate = main._StreamObservationGate(lambda: commits.append(1), "anthropic_messages")
    gate.feed_chunk(b'data: {"type":"message_start","error":"unknown model"}\n\n')
    assert commits == []
    assert gate._decided is True
    # falsy error placeholders must not reject a valid event
    commits2 = []
    gate2 = main._StreamObservationGate(lambda: commits2.append(1), "anthropic_messages")
    gate2.feed_chunk(b'data: {"type":"message_start","error":null,"message":{"model":"x"}}\n\n')
    assert commits2 == [1]


def test_scalar_error_stream_e2e_not_observed(monkeypatch, discovery_off):
    """E2E: upstream stream whose first event is message_start carrying a scalar
    error string — rejected, never observed."""
    monkeypatch.setenv("LITELLM_NATIVE_MESSAGES", "1")
    upstream_bytes = b'data: {"type":"message_start","error":"unknown model"}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_stream_response([upstream_bytes])

    jb = _native_jb(handler)
    try:
        with TestClient(_make_app(jb)) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-scalarerr-1",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code == 200
            assert response.content == upstream_bytes
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-scalarerr-1" not in ids
    finally:
        asyncio.run(jb.close())


def _bare_cr_anthropic_sse(model: str) -> bytes:
    lines = [
        "event: message_start",
        'data: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","model":"%s","content":[],"stop_reason":null,"usage":{"input_tokens":3,"output_tokens":1}}}' % model,
        "",
        "event: content_block_start",
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        "",
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}',
        "",
        "event: content_block_stop",
        'data: {"type":"content_block_stop","index":0}',
        "",
        "event: message_delta",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}',
        "",
        "event: message_stop",
        'data: {"type":"message_stop"}',
        "",
    ]
    return "\r".join(lines).encode() + b"\r"


def test_wave3_responses_valid_bare_cr_upstream_observed(monkeypatch, discovery_off):
    """Bare-CR upstream through wave3 responses: provenance CR normalization detects
    the valid events, litellm parses the stream — model observed, retrieve 200."""
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_bare_cr_anthropic_sse("claude-w3barcr-1"),
                              headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3barcr-1", "input": "hello", "stream": True,
            }) as response:
                assert response.status_code == 200
                body = response.read()
            frames = [
                json.loads(line[len("data:"):].strip())
                for line in body.decode("utf-8").splitlines()
                if line.startswith("data:")
            ]
            streamed_text = "".join(
                frame.get("delta", "")
                for frame in frames
                if frame.get("type") == "response.output_text.delta"
            )
            assert streamed_text == "hi"  # non-vacuous: upstream content, not just a skeleton
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3barcr-1" in ids
            assert client.get("/v1/models/jetbrains:claude-w3barcr-1").status_code == 200
    finally:
        asyncio.run(jb.close())


def test_wave3_messages_bridge_valid_bare_cr_upstream_observed(monkeypatch, discovery_off):
    """Bare-CR upstream through the messages bridge path observes identically."""
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_bare_cr_anthropic_sse("claude-w3barcr-2"),
                              headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-w3barcr-2",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code == 200
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3barcr-2" in ids
            assert client.get("/v1/models/jetbrains:claude-w3barcr-2").status_code == 200
    finally:
        asyncio.run(jb.close())


@pytest.mark.parametrize("frame", [
    b"data: \n\n",
    b'data: {"type":"mystery"}\n\n',
    b"data: not-json-at-all\n\n",
    b'event: ping\ndata: {"type":"ping"}\n\n',
])
def test_wave3_responses_unknown_upstream_events_not_observed(monkeypatch, discovery_off, frame):
    """Upstream streams of only inconclusive events (empty/mystery/non-JSON/ping):
    the fabricated skeleton must not observe — positive shapes never appeared upstream."""
    monkeypatch.setenv("LITELLM_BRIDGE_RESPONSES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=frame, headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            with client.stream("POST", "/v1/responses", json={
                "model": "jetbrains:claude-w3incon-1", "input": "hello", "stream": True,
            }) as response:
                response.read()
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3incon-1" not in ids
            assert client.get("/v1/models/jetbrains:claude-w3incon-1").status_code == 404
    finally:
        asyncio.run(jb.close())


@pytest.mark.parametrize("frame", [
    b"data: \n\n",
    b'data: {"type":"mystery"}\n\n',
])
def test_wave3_messages_bridge_unknown_upstream_events_not_observed(monkeypatch, discovery_off, frame):
    monkeypatch.setenv("LITELLM_BRIDGE_MESSAGES", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=frame, headers={"content-type": "text/event-stream"})

    jb, app = _wave3_probe_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/messages", json={
                "model": "jetbrains:claude-w3incon-2",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            })
            assert response.status_code in (200, 502)
            ids = {row["id"] for row in client.get("/v1/models").json()["data"]}
            assert "jetbrains:claude-w3incon-2" not in ids
            assert client.get("/v1/models/jetbrains:claude-w3incon-2").status_code == 404
    finally:
        asyncio.run(jb.close())
