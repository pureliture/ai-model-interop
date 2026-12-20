from __future__ import annotations

from fastapi.testclient import TestClient
import pytest
from starlette.requests import ClientDisconnect

import openai_compatible_bridge.providers.vertex as vertex
import openai_compatible_bridge.main as bridge_main
from openai_compatible_bridge.core.cost_tracking import CostLedger
from openai_compatible_bridge.main import create_app


class _FakeProvider:
    async def close(self) -> None:
        pass


class _UnexpectedVertexChat(_FakeProvider):
    async def generate(self, **_kwargs):
        raise AssertionError("Vertex chat provider should not handle Ollama aliases")


class _FakeOllamaChat(_FakeProvider):
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "text": "hello from ollama",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }

    async def stream_chat(self, **kwargs):
        self.calls.append(kwargs)
        yield {"delta_text": "hel", "finish_reason": None, "usage": None}
        yield {
            "delta_text": "lo",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }


class _FailingStreamOllamaChat(_FakeProvider):
    async def generate(self, **_kwargs):
        raise AssertionError("streaming test should not call generate")

    async def stream_chat(self, **_kwargs):
        from openai_compatible_bridge.providers.vertex import VertexAPIError

        raise VertexAPIError(502, "ollama stream failed", code="connection_error")
        yield {}


class _ScriptedOllamaChat(_FakeProvider):
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict] = []
        self.stream_calls: list[dict] = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        if not self.outcomes:
            raise AssertionError("unexpected Ollama generate call")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def stream_chat(self, **kwargs):
        from openai_compatible_bridge.providers.vertex import VertexAPIError

        self.stream_calls.append(kwargs)
        raise VertexAPIError(502, "streamed invalid schema output", code="invalid_schema_output")
        yield {}


def _register_ollama_alias():
    old_registry = vertex.MODEL_REGISTRY.copy()
    vertex.MODEL_REGISTRY["llama-local"] = {
        "provider": "ollama",
        "kind": "chat",
        "provider_model": "llama3.1",
    }
    return old_registry


def _restore_registry(old_registry):
    vertex.MODEL_REGISTRY.clear()
    vertex.MODEL_REGISTRY.update(old_registry)


def _ollama_pricing_json() -> str:
    return """
    {
      "source": "unit-test",
      "version": "2026-06-22",
      "currency": "USD",
      "models": {
        "llama-local": {
          "chat": {
            "input_per_million": "0.10",
            "output_per_million": "0.20"
          }
        }
      }
    }
    """


def _enable_ollama_cost_tracking(monkeypatch, tmp_path, *, pricing_json: str | None = None):
    ledger_path = tmp_path / "ollama-cost.db"
    monkeypatch.setenv("COST_TRACKING_ENABLED", "true")
    monkeypatch.setenv("COST_LEDGER_BACKEND", "sqlite")
    monkeypatch.setenv("COST_PROVIDER_BILLING_JSON", '{"ollama":"metered"}')
    monkeypatch.setenv("COST_LEDGER_PATH", str(ledger_path))
    monkeypatch.setenv("COST_PRICING_JSON", pricing_json or _ollama_pricing_json())
    monkeypatch.setenv("COST_SHORT_WINDOW_SECONDS", "60")
    monkeypatch.setenv("COST_SHORT_WINDOW_LIMIT_USD", "1.00")
    monkeypatch.setenv("COST_DAILY_LIMIT_USD", "4.00")
    return ledger_path


def _ollama_cost_app(monkeypatch, responses=None):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    attempts = []
    responses = list(responses) if responses is not None else [{
        "message": {"role": "assistant", "content": "hello from ollama"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 3,
        "eval_count": 4,
    }]

    def respond(request):
        assert request.method == "POST"
        assert str(request.url) == "http://ollama.test/api/chat"
        attempts.append(json.loads(request.content))
        assert responses, "예상한 횟수보다 많은 Ollama HTTP 시도"
        return httpx.Response(200, json=responses.pop(0))

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: async_client(
        *args, transport=httpx.MockTransport(respond), **kwargs,
    ))
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
    )
    return app, attempts


def _ollama_cost_events(ledger_path):
    ledger = CostLedger(ledger_path)
    try:
        return ledger.fetch_events()
    finally:
        ledger.close()


def _enable_structured_output_repair(monkeypatch):
    monkeypatch.setenv("STRUCTURED_OUTPUT_REPAIR_ENABLED", "true")
    monkeypatch.setenv(
        "STRUCTURED_OUTPUT_REPAIR_MODELS",
        "ollama:qwen3.5:cloud,ollama:gemma4:31b-cloud,ollama:glm-5.2:cloud",
    )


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


def _valid_name_result(name: str = "Ada") -> dict:
    return {
        "text": f'{{"name":"{name}"}}',
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }


def test_ollama_response_format_json_object_maps_to_json():
    from openai_compatible_bridge.providers.ollama import _ollama_format_from_response_format

    assert _ollama_format_from_response_format({"type": "json_object"}) == "json"


def test_ollama_response_format_json_schema_maps_to_schema_only():
    from openai_compatible_bridge.providers.ollama import _ollama_format_from_response_format

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    result = _ollama_format_from_response_format(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "ExtractedEntities",
                "schema": schema,
                "strict": True,
            },
        }
    )

    assert result == schema
    assert result is schema
    assert "name" not in result
    assert "strict" not in result


def test_ollama_response_format_json_schema_missing_schema_errors():
    from openai_compatible_bridge.providers.ollama import VertexAPIError, _ollama_format_from_response_format

    with pytest.raises(VertexAPIError) as excinfo:
        _ollama_format_from_response_format(
            {
                "type": "json_schema",
                "json_schema": {"name": "ExtractedEntities", "strict": True},
            }
        )

    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "invalid_request"


def test_ollama_think_defaults_to_enabled():
    from openai_compatible_bridge.providers.ollama import OLLAMA_THINK

    assert OLLAMA_THINK is True


def test_ollama_timeout_can_override_global_timeout(monkeypatch):
    import importlib
    import openai_compatible_bridge.providers.ollama as ollama

    monkeypatch.setenv("HTTP_TIMEOUT_SECONDS", "61")
    monkeypatch.setenv("OLLAMA_HTTP_TIMEOUT_SECONDS", "123")
    importlib.reload(ollama)
    try:
        assert ollama.HTTP_TIMEOUT_SECONDS == 123.0
    finally:
        monkeypatch.delenv("HTTP_TIMEOUT_SECONDS", raising=False)
        monkeypatch.delenv("OLLAMA_HTTP_TIMEOUT_SECONDS", raising=False)
        importlib.reload(ollama)


def test_ollama_chat_alias_routes_to_ollama_provider():
    fake_ollama = _FakeOllamaChat()
    old_registry = _register_ollama_alias()
    try:
        app = create_app(
            embedding_client_factory=_FakeProvider,
            chat_client_factory=_UnexpectedVertexChat,
            rerank_client_factory=_FakeProvider,
            ollama_chat_client_factory=lambda: fake_ollama,
            cost_accounting_factory=lambda: None,
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        assert response.status_code == 200
        body = response.json()
        assert body["model"] == "llama-local"
        assert body["choices"][0]["message"]["content"] == "hello from ollama"
        assert fake_ollama.calls[0]["model"] == "llama3.1"
    finally:
        _restore_registry(old_registry)


def test_dynamic_ollama_chat_model_routes_without_registry_alias():
    fake_ollama = _FakeOllamaChat()
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:minimax-m3:cloud",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "ollama:minimax-m3:cloud"
    assert body["choices"][0]["message"]["content"] == "hello from ollama"
    assert fake_ollama.calls[0]["model"] == "minimax-m3:cloud"


def test_dynamic_ollama_chat_model_requires_native_model():
    fake_ollama = _FakeOllamaChat()
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_model"
    assert error["param"] == "model"
    assert fake_ollama.calls == []


def test_dynamic_ollama_models_are_not_listed():
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    model_ids = {item["id"] for item in response.json()["data"]}
    assert "ollama:minimax-m3:cloud" not in model_ids


def test_ollama_chat_alias_streams_openai_sse():
    fake_ollama = _FakeOllamaChat()
    old_registry = _register_ollama_alias()
    try:
        app = create_app(
            embedding_client_factory=_FakeProvider,
            chat_client_factory=_UnexpectedVertexChat,
            rerank_client_factory=_FakeProvider,
            ollama_chat_client_factory=lambda: fake_ollama,
            cost_accounting_factory=lambda: None,
        )

        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            ) as response:
                body = response.read().decode()

        assert response.status_code == 200
        assert '"model": "llama-local"' in body
        assert '"content": "hel"' in body
        assert '"content": "lo"' in body
        assert "data: [DONE]" in body
        assert fake_ollama.calls[0]["model"] == "llama3.1"
    finally:
        _restore_registry(old_registry)


def test_ollama_stream_error_with_cost_disabled_returns_sse_error():
    old_registry = _register_ollama_alias()
    try:
        app = create_app(
            embedding_client_factory=_FakeProvider,
            chat_client_factory=_UnexpectedVertexChat,
            rerank_client_factory=_FakeProvider,
            ollama_chat_client_factory=_FailingStreamOllamaChat,
            cost_accounting_factory=lambda: None,
        )

        with TestClient(app) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            ) as response:
                body = response.read().decode()

        assert response.status_code == 200
        assert '"code": "connection_error"' in body
        assert "data: [DONE]" in body
    finally:
        _restore_registry(old_registry)


def test_ollama_chat_auth_rejects_before_provider_dispatch(monkeypatch):
    fake_ollama = _FakeOllamaChat()
    old_registry = _register_ollama_alias()
    old_key = bridge_main.BRIDGE_API_KEY
    try:
        monkeypatch.setattr(bridge_main, "BRIDGE_API_KEY", "secret-key")
        app = create_app(
            embedding_client_factory=_FakeProvider,
            chat_client_factory=_UnexpectedVertexChat,
            rerank_client_factory=_FakeProvider,
            ollama_chat_client_factory=lambda: fake_ollama,
            cost_accounting_factory=lambda: None,
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        assert response.status_code == 401
        assert fake_ollama.calls == []
    finally:
        monkeypatch.setattr(bridge_main, "BRIDGE_API_KEY", old_key)
        _restore_registry(old_registry)


def test_ollama_chat_invalid_json_schema_missing_schema_returns_400(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class NoNetworkAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            raise AssertionError("invalid schema should be rejected before Ollama HTTP")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", NoNetworkAsyncClient)
    old_registry = _register_ollama_alias()
    try:
        app = create_app(
            embedding_client_factory=_FakeProvider,
            chat_client_factory=_UnexpectedVertexChat,
            rerank_client_factory=_FakeProvider,
            ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
            cost_accounting_factory=lambda: None,
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "messages": [{"role": "user", "content": "hello"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "ExtractedEntities", "strict": True},
                    },
                },
            )

        assert response.status_code == 400
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == "invalid_request"
        assert posted == []
    finally:
        _restore_registry(old_registry)


def test_ollama_chat_invalid_json_schema_shape_returns_400_without_upstream(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class NoNetworkAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            raise AssertionError("invalid schema should be rejected before Ollama HTTP")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", NoNetworkAsyncClient)
    old_registry = _register_ollama_alias()
    try:
        app = create_app(
            embedding_client_factory=_FakeProvider,
            chat_client_factory=_UnexpectedVertexChat,
            rerank_client_factory=_FakeProvider,
            ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
            cost_accounting_factory=lambda: None,
        )

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "messages": [{"role": "user", "content": "hello"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"schema": {"type": "not-a-json-schema-type"}},
                    },
                },
            )

        assert response.status_code == 400
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == "invalid_request"
        assert posted == []
    finally:
        _restore_registry(old_registry)


def test_dynamic_ollama_json_schema_capture_uses_native_model_and_schema(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []
    schema = {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            }
        },
        "required": ["entities"],
    }

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": '{"entities":[{"name":"Ada"}]}'},
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 7,
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract entities"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "ExtractedEntities", "schema": schema, "strict": True},
                },
            },
        )

    assert response.status_code == 200
    body = posted[0]["json"]
    assert body["model"] == "qwen3.5:cloud"
    assert body["think"] is True
    assert body["format"] == schema
    assert "name" not in body["format"]
    assert "strict" not in body["format"]


def test_dynamic_ollama_json_schema_mismatch_returns_502_with_request_capture(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": '{"other":"Ada"}'},
                "done_reason": "stop",
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract entities"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "ExtractedEntities", "schema": schema, "strict": True},
                },
            },
        )

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "invalid_schema_output"
    assert "Ada" not in error["message"]
    body = posted[0]["json"]
    assert body["model"] == "qwen3.5:cloud"
    assert body["format"] == schema
    assert "name" not in body["format"]
    assert "strict" not in body["format"]


def test_dynamic_ollama_json_schema_repair_chain_stops_after_first_valid_attempt(monkeypatch, caplog):
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    _enable_structured_output_repair(monkeypatch)
    caplog.set_level("INFO", logger="structured_output_repair")
    schema = _name_schema()
    fake_ollama = _ScriptedOllamaChat(
        [
            VertexAPIError(502, "invalid schema output SECRET_RAW_OUTPUT", code="invalid_schema_output"),
            VertexAPIError(502, "invalid schema output SECRET_RAW_OUTPUT", code="invalid_schema_output"),
            _valid_name_result(),
        ]
    )
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract a name"}],
                "response_format": _schema_response_format(schema),
            },
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == '{"name":"Ada"}'
    assert [call["model"] for call in fake_ollama.calls] == [
        "qwen3.5:cloud",
        "qwen3.5:cloud",
        "gemma4:31b-cloud",
    ]
    assert fake_ollama.calls[1]["temperature"] == 0
    assert fake_ollama.calls[2]["temperature"] == 0
    assert "SECRET_RAW_OUTPUT" not in repr(fake_ollama.calls[1]["messages"])
    assert "SECRET_RAW_OUTPUT" not in repr(fake_ollama.calls[2]["messages"])
    assert "structured_output_repair" in caplog.text
    assert "gemma4:31b-cloud" in caplog.text
    assert "SECRET_RAW_OUTPUT" not in caplog.text


def test_dynamic_ollama_json_schema_repair_chain_all_invalid_returns_502(monkeypatch):
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    _enable_structured_output_repair(monkeypatch)
    schema = _name_schema()
    fake_ollama = _ScriptedOllamaChat(
        [
            VertexAPIError(502, "invalid schema output", code="invalid_schema_output"),
            VertexAPIError(502, "invalid schema output", code="invalid_schema_output"),
            VertexAPIError(502, "invalid schema output", code="invalid_schema_output"),
            VertexAPIError(502, "invalid schema output", code="invalid_schema_output"),
        ]
    )
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract a name"}],
                "response_format": _schema_response_format(schema),
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "invalid_schema_output"
    assert [call["model"] for call in fake_ollama.calls] == [
        "qwen3.5:cloud",
        "qwen3.5:cloud",
        "gemma4:31b-cloud",
        "glm-5.2:cloud",
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_dynamic_ollama_json_schema_repair_missing_candidate_pricing_fails_closed(monkeypatch, tmp_path, stream):
    _enable_structured_output_repair(monkeypatch)
    ledger_path = _enable_ollama_cost_tracking(
        monkeypatch,
        tmp_path,
        pricing_json="""
        {
          "source": "unit-test",
          "version": "2026-06-23",
          "currency": "USD",
          "models": {
            "ollama:qwen3.5:cloud": {
              "chat": {
                "input_per_million": "0.10",
                "output_per_million": "0.20"
              }
            }
          }
        }
        """,
    )
    schema = _name_schema()
    invalid_result = {
        "message": {"role": "assistant", "content": '{"other":"Ada"}'},
        "done": True, "done_reason": "stop", "prompt_eval_count": 2, "eval_count": 3,
    }
    app, attempts = _ollama_cost_app(monkeypatch, [invalid_result, invalid_result])

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract a name"}],
                "response_format": _schema_response_format(schema),
                "stream": stream,
            },
        )

    if stream:
        import json

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        chunks = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
        assert len(chunks) == 2
        assert chunks[-1] == "[DONE]"
        assert json.loads(chunks[0])["error"]["code"] == "cost_config_error"
    else:
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "cost_config_error"
    assert [call["model"] for call in attempts] == [
        "qwen3.5:cloud",
        "qwen3.5:cloud",
    ]
    events = _ollama_cost_events(ledger_path)
    assert len(events) == 2
    assert all(event["status"] == "finalized" for event in events)
    assert all(event["prompt_tokens"] == 2 and event["completion_tokens"] == 3 for event in events)


@pytest.mark.parametrize("stream", [False, True])
def test_dynamic_ollama_json_schema_repair_budget_gate_blocks_before_candidate_call(monkeypatch, tmp_path, stream):
    _enable_structured_output_repair(monkeypatch)
    ledger_path = _enable_ollama_cost_tracking(
        monkeypatch,
        tmp_path,
        pricing_json="""
        {
          "source": "unit-test",
          "version": "2026-06-23",
          "currency": "USD",
          "models": {
            "ollama:*": {
              "chat": {
                "input_per_million": "1000.00",
                "output_per_million": "1000.00"
              }
            }
          }
        }
        """,
    )
    monkeypatch.setenv("COST_CHAT_DEFAULT_MAX_OUTPUT_TOKENS", "1")
    monkeypatch.setenv("COST_SHORT_WINDOW_LIMIT_USD", "0.003")
    schema = _name_schema()
    app, attempts = _ollama_cost_app(monkeypatch, [{
        "message": {"role": "assistant", "content": '{"other":"Ada"}'},
        "done": True, "done_reason": "stop",
    }])

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 1,
                "response_format": _schema_response_format(schema),
                "stream": stream,
            },
        )

    if stream:
        import json

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        chunks = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
        assert len(chunks) == 2
        assert chunks[-1] == "[DONE]"
        assert json.loads(chunks[0])["error"]["code"] == "budget_exceeded"
    else:
        assert response.status_code == 429
        assert response.json()["error"]["code"] == "budget_exceeded"
    assert [call["model"] for call in attempts] == ["qwen3.5:cloud"]
    events = _ollama_cost_events(ledger_path)
    assert len(events) == 2
    assert {event["status"] for event in events} == {"reserved", "blocked"}
    reserved = next(event for event in events if event["status"] == "reserved")
    assert reserved["billing_eligible"] == 1
    assert reserved["estimated_cost_usd"] == reserved["forecast_cost_usd"] == "0.002"


def test_dynamic_ollama_json_schema_repair_aggregates_available_usage(monkeypatch):
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    _enable_structured_output_repair(monkeypatch)
    schema = _name_schema()
    initial_error = VertexAPIError(502, "invalid schema output", code="invalid_schema_output")
    initial_error.raw = {
        "usage": {"prompt_tokens": 7, "completion_tokens": 8, "total_tokens": 15}
    }
    fake_ollama = _ScriptedOllamaChat([initial_error, _valid_name_result()])
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract a name"}],
                "response_format": _schema_response_format(schema),
            },
        )

    assert response.status_code == 200
    assert response.json()["usage"] == {
        "prompt_tokens": 9,
        "completion_tokens": 11,
        "total_tokens": 20,
    }


def test_dynamic_ollama_json_schema_repair_non_schema_error_is_raw_safe(monkeypatch):
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    _enable_structured_output_repair(monkeypatch)
    schema = _name_schema()
    fake_ollama = _ScriptedOllamaChat(
        [
            VertexAPIError(502, "invalid schema output", code="invalid_schema_output"),
            VertexAPIError(502, "RAW_SECRET_FROM_UPSTREAM", code="connection_error"),
        ]
    )
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract a name"}],
                "response_format": _schema_response_format(schema),
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "structured_output_repair_error"
    assert "RAW_SECRET_FROM_UPSTREAM" not in response.text


def test_dynamic_ollama_json_schema_repair_invalid_model_config_fails_closed(monkeypatch):
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    _enable_structured_output_repair(monkeypatch)
    monkeypatch.setenv("STRUCTURED_OUTPUT_REPAIR_MODELS", "not-an-ollama-model")
    schema = _name_schema()
    fake_ollama = _ScriptedOllamaChat(
        [VertexAPIError(502, "invalid schema output", code="invalid_schema_output")]
    )
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "extract a name"}],
                "response_format": _schema_response_format(schema),
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "cost_config_error"
    assert [call["model"] for call in fake_ollama.calls] == ["qwen3.5:cloud"]


def test_dynamic_ollama_stream_json_schema_repair_uses_buffered_valid_result(monkeypatch):
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    _enable_structured_output_repair(monkeypatch)
    schema = _name_schema()
    fake_ollama = _ScriptedOllamaChat(
        [
            VertexAPIError(502, "invalid schema output", code="invalid_schema_output"),
            _valid_name_result(),
        ]
    )
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: fake_ollama,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "stream": True,
                "messages": [{"role": "user", "content": "extract a name"}],
                "response_format": _schema_response_format(schema),
            },
        ) as response:
            body = response.read().decode()

    assert response.status_code == 200
    assert '"content": "{\\"name\\":\\"Ada\\"}"' in body
    assert '"code": "invalid_schema_output"' not in body
    assert fake_ollama.stream_calls == []
    assert [call["model"] for call in fake_ollama.calls] == [
        "qwen3.5:cloud",
        "qwen3.5:cloud",
    ]


@pytest.mark.anyio
async def test_dynamic_ollama_stream_buffered_success_disconnect_finalizes_usage(monkeypatch, tmp_path):
    _enable_structured_output_repair(monkeypatch)
    ledger_path = _enable_ollama_cost_tracking(
        monkeypatch,
        tmp_path,
        pricing_json="""
        {
          "source": "unit-test",
          "version": "2026-06-23",
          "currency": "USD",
          "models": {
            "ollama:*": {
              "chat": {
                "input_per_million": "0.10",
                "output_per_million": "0.20"
              }
            }
          }
        }
        """,
    )
    payload = bridge_main.OpenAIChatRequest(
        model="ollama:qwen3.5:cloud",
        stream=True,
        messages=[{"role": "user", "content": "extract a name"}],
        response_format=_schema_response_format(_name_schema()),
    )
    app, attempts = _ollama_cost_app(monkeypatch, [{
        "message": {"role": "assistant", "content": '{"name":"Ada"}'},
        "done": True, "done_reason": "stop", "prompt_eval_count": 2, "eval_count": 3,
    }])
    sent_start = False

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        nonlocal sent_start
        if message["type"] == "http.response.start":
            sent_start = True
            return
        raise OSError("client disconnected")

    async with app.router.lifespan_context(app):
        accounting = app.state.cost_accounting
        ctx = accounting.reservation(
            endpoint="chat",
            model=payload.model,
            forecast_usage=bridge_main._chat_forecast_usage(payload),
            provider="ollama",
        )
        ctx.preflight_now()
        response = bridge_main._chat_completions_stream_buffered_structured_repair(
            app.state.ollama_chat_client,
            payload,
            [{"role": "user", "content": "extract a name"}],
            ctx,
            provider_model="qwen3.5:cloud",
        )
        try:
            with pytest.raises(ClientDisconnect):
                await response(
                    {
                        "type": "http",
                        "method": "POST",
                        "path": "/v1/chat/completions",
                        "asgi": {"spec_version": "2.4"},
                    },
                    receive,
                    send,
                )
        finally:
            await response.body_iterator.aclose()

    assert sent_start is True
    assert len(attempts) == 1
    events = _ollama_cost_events(ledger_path)
    assert len(events) == 1
    event = events[0]
    assert event["status"] == "finalized"
    assert event["billing_eligible"] == 1
    assert event["prompt_tokens"] == 2
    assert event["completion_tokens"] == 3


def test_dynamic_ollama_stream_json_schema_mismatch_returns_sse_error_without_content(monkeypatch):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    streamed: list[dict] = []
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            yield json.dumps({"done": False, "message": {"content": '{"other":'}})
            yield json.dumps({
                "done": True,
                "done_reason": "stop",
                "message": {"content": '"Ada"}'},
            })

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            streamed.append({"method": method, "url": url, "json": json, "headers": headers})
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "stream": True,
                "messages": [{"role": "user", "content": "extract entities"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "ExtractedEntities", "schema": schema, "strict": True},
                },
            },
        ) as response:
            body = response.read().decode()

    assert response.status_code == 200
    assert '"code": "invalid_schema_output"' in body
    assert '"content":' not in body
    assert "Ada" not in body
    assert "data: [DONE]" in body
    assert streamed[0]["json"]["format"] == schema


def test_dynamic_ollama_reasoning_effort_overrides_default_think(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": "ok"},
                "done_reason": "stop",
                "prompt_eval_count": 1,
                "eval_count": 1,
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "Reply OK."}],
                "reasoning_effort": "medium",
            },
        )

    assert response.status_code == 200
    assert posted[0]["json"]["model"] == "qwen3.5:cloud"
    assert posted[0]["json"]["think"] == "medium"


def test_dynamic_ollama_reasoning_object_effort_overrides_top_level(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": "ok"},
                "done_reason": "stop",
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:glm-5.2:cloud",
                "messages": [{"role": "user", "content": "Reply OK."}],
                "reasoning_effort": "high",
                "reasoning": {"effort": "low"},
            },
        )

    assert response.status_code == 200
    assert posted[0]["json"]["model"] == "glm-5.2:cloud"
    assert posted[0]["json"]["think"] == "low"


def test_dynamic_ollama_invalid_reasoning_effort_returns_400_without_upstream(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class NoNetworkAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            raise AssertionError("invalid reasoning should be rejected before Ollama HTTP")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", NoNetworkAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "Reply OK."}],
                "reasoning_effort": "extreme",
            },
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"
    assert posted == []


def test_dynamic_ollama_invalid_reasoning_object_effort_returns_400_without_upstream(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class NoNetworkAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            raise AssertionError("invalid reasoning should be rejected before Ollama HTTP")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", NoNetworkAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "Reply OK."}],
                "reasoning": {"effort": "extreme"},
            },
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"
    assert posted == []


def test_dynamic_ollama_malformed_reasoning_returns_400_without_upstream(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class NoNetworkAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            raise AssertionError("malformed reasoning should be rejected before Ollama HTTP")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", NoNetworkAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "Reply OK."}],
                "reasoning": "medium",
            },
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["code"] == "invalid_request"
    assert posted == []


def test_dynamic_ollama_empty_after_think_strip_returns_model_error(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": "<think>hidden reasoning</think>"},
                "done_reason": "length",
                "prompt_eval_count": 5,
                "eval_count": 32,
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_UnexpectedVertexChat,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=lambda: OllamaChatClient(base_url="http://ollama.test"),
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "Reply OK."}],
            },
        )

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "empty_content_after_think_strip"
    assert "raw_content_chars=" in error["message"]
    assert "normalized_content_chars=0" in error["message"]
    assert "thinking_chars=" in error["message"]
    assert "hidden reasoning" not in error["message"]


def test_ollama_embeddings_and_rerank_are_rejected_before_provider_call():
    fake_ollama = _FakeOllamaChat()
    old_registry = _register_ollama_alias()
    try:
        app = create_app(
            embedding_client_factory=_FakeProvider,
            chat_client_factory=_UnexpectedVertexChat,
            rerank_client_factory=_FakeProvider,
            ollama_chat_client_factory=lambda: fake_ollama,
            cost_accounting_factory=lambda: None,
        )

        with TestClient(app) as client:
            embeddings = client.post(
                "/v1/embeddings",
                json={"model": "llama-local", "input": "hello"},
            )
            rerank = client.post(
                "/v1/rerank",
                json={"model": "llama-local", "query": "hello", "documents": ["a"]},
            )

        assert embeddings.status_code == 400
        assert embeddings.json()["error"]["code"] == "invalid_model"
        assert rerank.status_code == 400
        assert rerank.json()["error"]["code"] == "invalid_model"
        assert fake_ollama.calls == []
    finally:
        _restore_registry(old_registry)


def test_ollama_chat_cost_success_records_usage(monkeypatch, tmp_path):
    ledger_path = _enable_ollama_cost_tracking(monkeypatch, tmp_path)
    old_registry = _register_ollama_alias()
    try:
        app, attempts = _ollama_cost_app(monkeypatch)

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        assert response.status_code == 200
        assert response.json()["model"] == "llama-local"
        assert response.json()["choices"][0]["message"]["content"] == "hello from ollama"
        assert response.json()["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
        assert [call["model"] for call in attempts] == ["llama3.1"]
        events = _ollama_cost_events(ledger_path)
        assert len(events) == 1
        event = events[0]
        assert event["endpoint"] == "chat"
        assert event["model"] == "llama-local"
        assert event["provider"] == "ollama"
        assert event["status"] == "finalized"
        assert event["prompt_tokens"] == 3
        assert event["completion_tokens"] == 4
    finally:
        _restore_registry(old_registry)


def test_dynamic_ollama_chat_cost_uses_explicit_wildcard_pricing(monkeypatch, tmp_path):
    ledger_path = _enable_ollama_cost_tracking(
        monkeypatch,
        tmp_path,
        pricing_json="""
        {
          "source": "unit-test",
          "version": "2026-06-23",
          "currency": "USD",
          "models": {
            "ollama:*": {
              "chat": {
                "input_per_million": "0.10",
                "output_per_million": "0.20"
              }
            }
          }
        }
        """,
    )
    app, attempts = _ollama_cost_app(monkeypatch)

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama:qwen3.5:cloud",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert response.status_code == 200
    assert [call["model"] for call in attempts] == ["qwen3.5:cloud"]
    events = _ollama_cost_events(ledger_path)
    assert len(events) == 1
    event = events[0]
    assert event["model"] == "ollama:qwen3.5:cloud"
    assert event["status"] == "finalized"
    assert event["pricing_source"] == "unit-test"


def test_ollama_chat_missing_pricing_fails_closed(monkeypatch, tmp_path):
    _enable_ollama_cost_tracking(
        monkeypatch,
        tmp_path,
        pricing_json='{"source":"unit-test","version":"2026-06-22","currency":"USD","models":{"other-model":{"chat":{"input_per_million":"1","output_per_million":"1"}}}}',
    )
    old_registry = _register_ollama_alias()
    try:
        app, attempts = _ollama_cost_app(monkeypatch)

        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "llama-local",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        assert response.status_code == 503
        assert response.json()["error"]["code"] == "cost_config_error"
        assert attempts == []
    finally:
        _restore_registry(old_registry)


def test_create_app_uses_ollama_chat_client_by_default(monkeypatch):
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    created: list[object] = []

    class TrackingOllamaClient(OllamaChatClient):
        def __init__(self) -> None:
            created.append(self)

        async def close(self) -> None:
            pass

    monkeypatch.setattr("openai_compatible_bridge.main.OllamaChatClient", TrackingOllamaClient)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        cost_accounting_factory=lambda: None,
    )

    with TestClient(app):
        pass

    assert created


@pytest.mark.anyio
async def test_ollama_chat_client_generate_normalizes_response(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": "local answer"},
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 7,
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    result = await client.generate(
        model="llama3.1",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=12,
        temperature=0.2,
        top_p=0.9,
        stop=["done"],
    )

    assert posted[0]["url"] == "http://ollama.test/api/chat"
    assert posted[0]["json"]["model"] == "llama3.1"
    assert posted[0]["json"]["stream"] is False
    assert posted[0]["json"]["think"] is True
    assert result == {
        "text": "local answer",
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
    }


@pytest.mark.anyio
async def test_ollama_chat_client_generate_strips_think_block(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": "<think>hidden reasoning</think>visible answer"},
                "done_reason": "stop",
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    result = await client.generate(
        model="minimax-m3:cloud",
        messages=[{"role": "user", "content": "hello"}],
    )

    assert result["text"] == "visible answer"


@pytest.mark.anyio
async def test_ollama_chat_client_generate_rejects_thinking_only_response(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    class MockResponse:
        status_code = 200

        def json(self):
            return {
                "message": {"role": "assistant", "content": "", "thinking": "hidden reasoning"},
                "done_reason": "length",
                "prompt_eval_count": 5,
                "eval_count": 32,
            }

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    with pytest.raises(VertexAPIError) as excinfo:
        await client.generate(
            model="qwen3.5:cloud",
            messages=[{"role": "user", "content": "hello"}],
        )

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "empty_content_after_think_strip"
    assert "raw_content_chars=0" in excinfo.value.message
    assert "normalized_content_chars=0" in excinfo.value.message
    assert "thinking_chars=16" in excinfo.value.message
    assert "hidden reasoning" not in excinfo.value.message


@pytest.mark.anyio
async def test_ollama_chat_client_generate_json_object_uses_json_format(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []

    class MockResponse:
        status_code = 200

        def json(self):
            return {"message": {"content": "{}"}, "done_reason": "stop"}

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    await client.generate(
        model="llama3.1",
        messages=[{"role": "user", "content": "hello"}],
        response_format={"type": "json_object"},
    )

    assert posted[0]["json"]["format"] == "json"
    assert posted[0]["json"]["think"] is True


@pytest.mark.anyio
async def test_ollama_chat_client_generate_json_schema_uses_schema_format(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    posted: list[dict] = []
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    class MockResponse:
        status_code = 200

        def json(self):
            return {"message": {"content": '{"name":"Ada"}'}, "done_reason": "stop"}

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            posted.append({"url": url, "json": json, "headers": headers})
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    await client.generate(
        model="llama3.1",
        messages=[{"role": "user", "content": "hello"}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "ExtractedEntities", "schema": schema, "strict": True},
        },
    )

    assert posted[0]["json"]["format"] == schema
    assert "name" not in posted[0]["json"]["format"]
    assert "strict" not in posted[0]["json"]["format"]
    assert posted[0]["json"]["think"] is True


@pytest.mark.anyio
async def test_ollama_chat_client_generate_http_error_is_raw_safe(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    class MockResponse:
        status_code = 500
        text = "RAW_SECRET_FROM_OLLAMA"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    with pytest.raises(VertexAPIError) as excinfo:
        await client.generate(
            model="qwen3.5:cloud",
            messages=[{"role": "user", "content": "hello"}],
        )

    assert excinfo.value.code == "500"
    assert excinfo.value.message == "Ollama request failed"
    assert "RAW_SECRET_FROM_OLLAMA" not in excinfo.value.message


@pytest.mark.anyio
async def test_ollama_chat_client_generate_json_schema_rejects_non_json_content(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    class MockResponse:
        status_code = 200

        def json(self):
            return {"message": {"content": "not json"}, "done_reason": "stop"}

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    with pytest.raises(VertexAPIError) as excinfo:
        await client.generate(
            model="llama3.1",
            messages=[{"role": "user", "content": "hello"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ExtractedEntities", "schema": schema, "strict": True},
            },
        )

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "invalid_schema_output"
    assert "not json" not in excinfo.value.message


@pytest.mark.anyio
async def test_ollama_chat_client_generate_json_schema_rejects_schema_mismatch(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }

    class MockResponse:
        status_code = 200

        def json(self):
            return {"message": {"content": '{"other":"Ada"}'}, "done_reason": "stop"}

        @property
        def text(self):
            return "{}"

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            return MockResponse()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    with pytest.raises(VertexAPIError) as excinfo:
        await client.generate(
            model="llama3.1",
            messages=[{"role": "user", "content": "hello"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ExtractedEntities", "schema": schema, "strict": True},
            },
        )

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "invalid_schema_output"
    assert "Ada" not in excinfo.value.message


@pytest.mark.anyio
async def test_ollama_chat_client_stream_chat_normalizes_events(monkeypatch):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            yield json.dumps({"message": {"content": "hel"}, "done": False})
            yield json.dumps({"message": {"content": "lo"}, "done": False})
            yield json.dumps({
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 2,
                "eval_count": 3,
            })

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            assert json["think"] is True
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    events = [
        event
        async for event in client.stream_chat(
            model="llama3.1",
            messages=[{"role": "user", "content": "hello"}],
        )
    ]

    assert events == [
        {"delta_text": "hel", "finish_reason": None, "usage": None},
        {"delta_text": "lo", "finish_reason": None, "usage": None},
        {
            "delta_text": "",
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        },
    ]


def _mock_ollama_stream_client(monkeypatch, lines):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            for line in lines:
                yield line

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    return OllamaChatClient(base_url="http://ollama.test")


@pytest.mark.anyio
async def test_ollama_chat_client_stream_chat_error_line_raises_upstream_error(monkeypatch):
    import json
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    client = _mock_ollama_stream_client(monkeypatch, [
        json.dumps({"message": {"content": "hel"}, "done": False}),
        json.dumps({"error": "model runner crashed"}),
    ])

    with pytest.raises(VertexAPIError) as excinfo:
        async for _event in client.stream_chat(
            model="llama3.1",
            messages=[{"role": "user", "content": "hello"}],
        ):
            pass

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "upstream_stream_error"
    assert "model runner crashed" in excinfo.value.message


@pytest.mark.anyio
@pytest.mark.parametrize("done_value", [False, "true", 1], ids=["incomplete", "string_true", "integer_one"])
async def test_ollama_chat_client_stream_chat_eof_without_done_raises_incomplete_stream(monkeypatch, done_value):
    import json
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    client = _mock_ollama_stream_client(monkeypatch, [
        json.dumps({"message": {"content": "hel"}, "done": done_value}),
    ])

    with pytest.raises(VertexAPIError) as excinfo:
        async for _event in client.stream_chat(
            model="llama3.1",
            messages=[{"role": "user", "content": "hello"}],
        ):
            pass

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "incomplete_upstream_stream"


@pytest.mark.anyio
async def test_ollama_chat_client_stream_chat_strips_split_think_block(monkeypatch):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            yield json.dumps({"message": {"content": "A <thi"}, "done": False})
            yield json.dumps({"message": {"content": "nk>hidden reasoning</thi"}, "done": False})
            yield json.dumps({"message": {"content": "nk> B"}, "done": False})
            yield json.dumps({
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 2,
                "eval_count": 3,
            })

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    events = [
        event
        async for event in client.stream_chat(
            model="minimax-m3:cloud",
            messages=[{"role": "user", "content": "hello"}],
        )
    ]

    assert [event["delta_text"] for event in events] == ["A ", "", " B", ""]
    assert events[-1]["finish_reason"] == "stop"
    assert events[-1]["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}


@pytest.mark.anyio
async def test_ollama_chat_client_stream_chat_rejects_thinking_only_response(monkeypatch):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            yield json.dumps({"message": {"content": "<think>hidden"}, "done": False})
            yield json.dumps({"message": {"content": " reasoning</think>"}, "done": False})
            yield json.dumps({
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 2,
                "eval_count": 32,
            })

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    with pytest.raises(VertexAPIError) as excinfo:
        _ = [
            event
            async for event in client.stream_chat(
                model="qwen3.5:cloud",
                messages=[{"role": "user", "content": "hello"}],
            )
        ]

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "empty_content_after_think_strip"
    assert "raw_content_chars=" in excinfo.value.message
    assert "normalized_content_chars=0" in excinfo.value.message
    assert "hidden reasoning" not in excinfo.value.message


@pytest.mark.anyio
async def test_ollama_chat_client_stream_chat_json_schema_uses_schema_format(monkeypatch):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    streamed: list[dict] = []
    schema = {
        "type": "object",
        "properties": {"episode_indices": {"type": "array", "items": {"type": "integer"}}},
        "required": ["episode_indices"],
    }

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            yield json.dumps({
                "done": True,
                "done_reason": "stop",
                "message": {"content": '{"episode_indices":[0]}'},
            })

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            streamed.append({"method": method, "url": url, "json": json, "headers": headers})
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    events = [
        event
        async for event in client.stream_chat(
            model="llama3.1",
            messages=[{"role": "user", "content": "hello"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "ExtractedEdges", "schema": schema, "strict": True},
            },
        )
    ]

    assert events[-1]["finish_reason"] == "stop"
    assert streamed[0]["json"]["format"] == schema
    assert "name" not in streamed[0]["json"]["format"]
    assert "strict" not in streamed[0]["json"]["format"]
    assert streamed[0]["json"]["think"] is True


@pytest.mark.anyio
async def test_ollama_chat_client_stream_chat_json_schema_rejects_schema_mismatch(monkeypatch):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    streamed: list[dict] = []
    schema = {
        "type": "object",
        "properties": {"episode_indices": {"type": "array", "items": {"type": "integer"}}},
        "required": ["episode_indices"],
        "additionalProperties": False,
    }

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            yield json.dumps({"done": False, "message": {"content": '{"wrong":'}})
            yield json.dumps({
                "done": True,
                "done_reason": "stop",
                "message": {"content": '"shape"}'},
            })

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            streamed.append({"method": method, "url": url, "json": json, "headers": headers})
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    with pytest.raises(VertexAPIError) as excinfo:
        _ = [
            event
            async for event in client.stream_chat(
                model="llama3.1",
                messages=[{"role": "user", "content": "hello"}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "ExtractedEdges", "schema": schema, "strict": True},
                },
            )
        ]

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "invalid_schema_output"
    assert "shape" not in excinfo.value.message
    assert streamed[0]["json"]["format"] == schema


@pytest.mark.anyio
async def test_ollama_chat_client_stream_chat_reasoning_none_disables_think_for_request(monkeypatch):
    import json
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient

    streamed: list[dict] = []

    class MockStreamResponse:
        status_code = 200

        async def aiter_lines(self):
            yield json.dumps({
                "done": True,
                "done_reason": "stop",
                "message": {"content": "ok"},
            })

        async def aread(self):
            return b""

    class MockStreamContext:
        async def __aenter__(self):
            return MockStreamResponse()

        async def __aexit__(self, exc_type, exc, tb):
            return None

    class MockAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def stream(self, method, url, *, json=None, headers=None):
            streamed.append({"method": method, "url": url, "json": json, "headers": headers})
            return MockStreamContext()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    events = [
        event
        async for event in client.stream_chat(
            model="qwen3.5:cloud",
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort="none",
        )
    ]

    assert events[-1]["finish_reason"] == "stop"
    assert streamed[0]["json"]["think"] is False


@pytest.mark.anyio
async def test_ollama_chat_client_connection_error_maps_to_provider_error(monkeypatch):
    import httpx
    from openai_compatible_bridge.providers.ollama import OllamaChatClient
    from openai_compatible_bridge.providers.vertex import VertexAPIError

    class FailingAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def post(self, url, *, json=None, headers=None):
            raise httpx.ConnectError("offline")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(httpx, "AsyncClient", FailingAsyncClient)

    client = OllamaChatClient(base_url="http://ollama.test")
    with pytest.raises(VertexAPIError) as excinfo:
        await client.generate(model="llama3.1", messages=[{"role": "user", "content": "hello"}])

    assert excinfo.value.status_code == 502
    assert excinfo.value.code == "connection_error"
