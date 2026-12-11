"""VERTEX_CHAT_DISABLED / VERTEX_DISABLED provider-scoped blocking tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import openai_compatible_bridge.providers.vertex as vertex
from openai_compatible_bridge.main import create_app


class _FakeChat:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "text": "hello",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    async def close(self) -> None:
        pass


class _FakeEmbedding:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def embed(self, **kwargs):
        self.calls.append(kwargs)
        return [{"values": [0.1, 0.2], "token_count": 3}]

    async def close(self) -> None:
        pass


class _FakeRerank:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def rank(self, **kwargs):
        self.calls.append(kwargs)
        return [{"id": "0", "score": 0.5}]

    async def close(self) -> None:
        pass


class _FakeProvider:
    async def close(self) -> None:
        pass


def _make_app():
    vertex_chat = _FakeChat()
    compat_chat = _FakeChat()
    ollama_chat = _FakeChat()
    embedding = _FakeEmbedding()
    rerank = _FakeRerank()
    app = create_app(
        embedding_client_factory=lambda: embedding,
        chat_client_factory=lambda: vertex_chat,
        rerank_client_factory=lambda: rerank,
        ollama_chat_client_factory=lambda: ollama_chat,
        foundry_chat_client_factory=_FakeProvider,
        openai_compatible_chat_client_factory=lambda: compat_chat,
        jetbrains_chat_client_factory=_FakeProvider,
    )
    fakes = {
        "vertex_chat": vertex_chat,
        "compat_chat": compat_chat,
        "ollama_chat": ollama_chat,
        "embedding": embedding,
        "rerank": rerank,
    }
    return app, fakes


CHAT_BODY = {
    "model": "gemini-2.5-flash",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 16,
}


def test_vertex_chat_disabled_blocks_vertex_surfaces_but_allows_embeddings_and_non_vertex(monkeypatch):
    monkeypatch.setenv("VERTEX_CHAT_DISABLED", "1")
    monkeypatch.delenv("VERTEX_DISABLED", raising=False)
    monkeypatch.setenv("OPENAI_COMPAT_DEFAULT_BASE_URL", "https://compat.test/v1")
    app, fakes = _make_app()

    with TestClient(app) as client:
        resp = client.post("/v1/chat/completions", json=CHAT_BODY)
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "vertex_chat_disabled"
        assert fakes["vertex_chat"].calls == []

        resp = client.post(
            "/v1/messages",
            json={
                "model": "gemini-2.5-flash",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["type"] == "permission_error"
        assert fakes["vertex_chat"].calls == []

        resp = client.post(
            "/v1/responses",
            json={"model": "gemini-2.5-flash", "input": "hi", "max_output_tokens": 16},
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "vertex_chat_disabled"
        assert fakes["vertex_chat"].calls == []

        resp = client.post(
            "/v1/rerank",
            json={
                "model": "semantic-ranker-default-004",
                "query": "q",
                "documents": [{"text": "doc"}],
            },
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "vertex_chat_disabled"
        assert fakes["rerank"].calls == []

        resp = client.post("/v1/embeddings", json={"model": "text-embedding-005", "input": "hi"})
        assert resp.status_code == 200, resp.text
        assert len(fakes["embedding"].calls) == 1

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "compat:upstream-1", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert resp.status_code == 200, resp.text
        assert len(fakes["compat_chat"].calls) == 1

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "ollama:llama3.1", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert resp.status_code == 200, resp.text
        assert len(fakes["ollama_chat"].calls) == 1
        assert fakes["vertex_chat"].calls == []


def test_vertex_disabled_blocks_embeddings_too(monkeypatch):
    monkeypatch.setenv("VERTEX_DISABLED", "1")
    monkeypatch.delenv("VERTEX_CHAT_DISABLED", raising=False)
    app, fakes = _make_app()

    with TestClient(app) as client:
        resp = client.post("/v1/embeddings", json={"model": "text-embedding-005", "input": "hi"})
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "vertex_disabled"
        assert fakes["embedding"].calls == []

        resp = client.post("/v1/chat/completions", json=CHAT_BODY)
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "vertex_disabled"
        assert fakes["vertex_chat"].calls == []


def test_registry_filter_drops_vertex_chat_and_rerank_keeps_embeddings(monkeypatch):
    monkeypatch.setenv("VERTEX_CHAT_DISABLED", "1")
    monkeypatch.delenv("VERTEX_DISABLED", raising=False)
    monkeypatch.setenv(
        "MODEL_REGISTRY_JSON",
        '{"my-vertex-chat": {"provider": "vertex", "api": "generateContent", "kind": "chat"},'
        ' "my-vertex-embed": {"api": "predict"}}',
    )
    try:
        registry = vertex._build_registry()
        assert "gemini-2.5-flash" not in registry
        assert "semantic-ranker-default-004" not in registry
        assert "my-vertex-chat" not in registry
        assert "text-embedding-005" in registry
        assert "my-vertex-embed" in registry
        assert "gemini-2.5-flash" in vertex.BLOCKED_VERTEX_MODELS
        assert "text-embedding-005" not in vertex.BLOCKED_VERTEX_MODELS

        monkeypatch.setenv("VERTEX_DISABLED", "1")
        monkeypatch.delenv("MODEL_REGISTRY_JSON", raising=False)
        registry = vertex._build_registry()
        assert "text-embedding-005" not in registry
        assert "text-embedding-005" in vertex.BLOCKED_VERTEX_MODELS
    finally:
        monkeypatch.delenv("VERTEX_CHAT_DISABLED", raising=False)
        monkeypatch.delenv("VERTEX_DISABLED", raising=False)
        monkeypatch.delenv("MODEL_REGISTRY_JSON", raising=False)
        vertex._build_registry()
