"""LiteLLM native passthrough tests for the JetBrains OpenAI Responses path."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient

from openai_compatible_bridge.core.async_cost import AsyncCostAccounting
from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.core.cost_tracking import (
    CostBudgetExceeded,
    CostTrackingConfig,
    NormalizedUsage,
    PricingCatalog,
    SQLiteCostRepository,
)
from openai_compatible_bridge.litellm_responses import (
    iter_native_responses_sse,
    prepare_native_responses_request,
    run_native_responses,
)
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient
from test_cost_backend import cost_env


class _FakeProvider:
    async def close(self) -> None:
        pass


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


def _native_jb(handler) -> JetBrainsChatClient:
    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    jb.litellm_transport = httpx.MockTransport(handler)
    return jb


def _batch(batch_id: str, namespace: str, tool_name: str) -> dict:
    return {
        "type": "additional_tools",
        "id": batch_id,
        "role": "developer",
        "tools": [
            {
                "type": "namespace",
                "name": namespace,
                "description": f"{namespace} tools",
                "tools": [
                    {
                        "type": "function",
                        "name": tool_name,
                        "description": "call tool",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "pattern": r"\p{L}+"},
                                "cache_control": {"type": "string"},
                            },
                            "required": ["cache_control"],
                        },
                    }
                ],
            }
        ],
    }


def _native_payload(**extra) -> dict:
    payload = {
        "model": "jetbrains:gpt-6.1-terra",
        "instructions": "Codex instructions",
        "input": [
            _batch("batch-1", "collaboration", "spawn_agent"),
            _batch("batch-2", "workspace", "read_file"),
            {"type": "message", "role": "user", "content": "inspect the repo"},
        ],
        "tools": [
            {
                "type": "namespace",
                "name": "collaboration",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "parameters": {
                            "type": "object",
                            "properties": {"cache_control": {"type": "string"}},
                            "required": ["cache_control"],
                        },
                    }
                ],
            },
            {"type": "custom", "name": "apply_patch", "description": "Patch files"},
        ],
        "include": ["reasoning.encrypted_content"],
        "store": False,
        "future_vendor_field": {"preserve": True},
    }
    payload.update(extra)
    return payload


def _response_payload(output: list[dict], *, response_id: str = "resp_native_1") -> dict:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 123,
        "status": "completed",
        "model": "gpt-6.1-terra",
        "output": output,
        "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        "vendor_extension": {"echoed": True},
    }


def _sse_event(event_type: str, payload: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps({'type': event_type, **payload}, separators=(',', ':'), ensure_ascii=False)}\n\n"


def _sse_frames(raw: str) -> list[dict]:
    return [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:")]


def test_prepare_accepts_incremental_additional_tools_and_expands_native_continuation() -> None:
    cache = ConversationStateCache()
    incremental = {"type": "additional_tools", "role": "developer", "tools": []}
    prepared = prepare_native_responses_request(
        {"model": "jetbrains:gpt-6.1-terra", "input": [incremental, "hello"]},
        state_cache=cache,
    )
    assert prepared.wire_input[0] == incremental

    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted"}
    output = {"type": "function_call", "name": "spawn_agent", "namespace": "collaboration", "call_id": "call_1", "arguments": "{}"}
    cache.save_response(
        "resp_prev",
        messages=[],
        custom_tool_names=set(),
        responses_items=[incremental, reasoning, output],
        instructions="system one",
    )
    continued = prepare_native_responses_request(
        {
            "model": "jetbrains:gpt-6.1-terra",
            "previous_response_id": "resp_prev",
            "instructions": "system one",
            "input": [{"type": "function_call_output", "call_id": "call_1", "output": "done"}],
        },
        state_cache=cache,
    )
    assert continued.wire_input == [
        incremental,
        reasoning,
        output,
        {"type": "function_call_output", "call_id": "call_1", "output": "done"},
    ]
    assert continued.instructions == "system one"


def test_native_route_nonstream_passes_tools_namespace_custom_reasoning_and_future_fields(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    captured: list[dict] = []
    captured_headers: list[dict] = []
    captured_urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        captured_headers.append(dict(request.headers))
        captured_urls.append(request.url)
        return httpx.Response(200, json=_response_payload([
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted"},
            {
                "type": "function_call",
                "name": "spawn_agent",
                "namespace": "collaboration",
                "call_id": "call_1",
                "arguments": "{\"task\":\"inspect\"}",
            },
            {"type": "custom_tool_call", "name": "apply_patch", "call_id": "call_2", "input": "*** Begin Patch\n*** End Patch"},
        ]))

    jb = _native_jb(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json=_native_payload())
            assert response.status_code == 200, response.text
            data = response.json()
    finally:
        asyncio.run(jb.close())

    assert len(captured) == 1
    assert captured_urls[0].path == "/v1/responses"
    upstream = captured[0]
    assert upstream["model"] == "gpt-6.1-terra"
    assert upstream["input"] == _native_payload()["input"]
    assert upstream["tools"] == _native_payload()["tools"]
    assert upstream["include"] == ["reasoning.encrypted_content"]
    assert upstream["future_vendor_field"] == {"preserve": True}
    assert "previous_response_id" not in upstream
    assert "nsf__" not in json.dumps(upstream)
    headers = captured_headers[0]
    assert headers["authorization"] == "Bearer jb-token"
    assert headers["x-llm-model"] == "openai"
    assert headers["x-keep-path"] == "true"
    assert headers["grazie-agent"]

    assert data["id"] == "resp_native_1"
    assert data["vendor_extension"] == {"echoed": True}
    assert data["usage"] == {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    assert data["output"][0]["encrypted_content"] == "encrypted"
    assert data["output"][1]["namespace"] == "collaboration"
    assert data["output"][1]["name"] == "spawn_agent"
    assert data["output"][2]["type"] == "custom_tool_call"
    assert "cost" not in json.dumps(data.get("usage", {}))


def test_native_route_stream_is_byte_exact_and_continuation_replays_raw_items(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    captured: list[dict] = []

    terminal_response = _response_payload([
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted"},
        {
            "type": "function_call",
            "id": "grazie_vendor_call_id",
            "name": "spawn_agent",
            "namespace": "collaboration",
            "call_id": "call_1",
            "arguments": "{\"task\":\"inspect\"}",
        },
    ])
    terminal_response["usage"] = {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16}
    upstream_sse = "".join([
        _sse_event("response.created", {"sequence_number": 1, "response": {**terminal_response, "status": "in_progress", "output": []}}),
        _sse_event("response.future_vendor_event", {"sequence_number": 2, "vendor": {"exact": True}}),
        _sse_event("response.completed", {"sequence_number": 3, "response": terminal_response}),
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        captured.append(body)
        if not body.get("stream"):
            return httpx.Response(200, json=_response_payload([], response_id="resp_continue"))
        return httpx.Response(200, content=upstream_sse.encode(), headers={"content-type": "text/event-stream"})

    jb = _native_jb(handler)
    app = _make_app(jb)
    state_cache = ConversationStateCache(maxsize=32, ttl_seconds=300)
    try:
        with TestClient(app) as client:
            app.state.conversation_state = state_cache
            with client.stream("POST", "/v1/responses", json=_native_payload(stream=True)) as response:
                assert response.status_code == 200
                raw = response.read().decode()
            assert raw == upstream_sse
            frames = _sse_frames(raw)
            assert frames[1]["vendor"] == {"exact": True}
            completed = frames[-1]["response"]
            assert completed["output"][1]["namespace"] == "collaboration"
            assert "cost" not in json.dumps(completed["usage"])

            continuation = client.post(
                "/v1/responses",
                json={
                    "model": "jetbrains:gpt-6.1-terra",
                    "previous_response_id": "resp_native_1",
                    "input": [{"type": "function_call_output", "call_id": "call_1", "output": "done"}],
                },
            )
            assert continuation.status_code == 200, continuation.text
    finally:
        asyncio.run(jb.close())

    assert captured[0]["stream"] is True
    assert captured[0]["model"] == "gpt-6.1-terra"
    replayed = captured[1]["input"]
    assert replayed[: len(_native_payload()["input"])] == _native_payload()["input"]
    assert replayed[len(_native_payload()["input"]):] == [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted"},
        {
            "type": "function_call",
            "id": "grazie_vendor_call_id",
            "name": "spawn_agent",
            "namespace": "collaboration",
            "call_id": "call_1",
            "arguments": "{\"task\":\"inspect\"}",
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "done"},
    ]
    assert "previous_response_id" not in captured[1]


def test_feature_flag_off_keeps_legacy_namespace_flattening(monkeypatch) -> None:
    monkeypatch.delenv("LITELLM_CODEX_JETBRAINS", raising=False)
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={
            "output": [{"type": "function_call", "call_id": "call_1", "name": "nsf__collaboration__spawn_agent__wJ3C6ZbGE2_v", "arguments": "{}"}],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        })

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    asyncio.run(jb.http.aclose())
    jb.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": [_batch("batch-1", "collaboration", "spawn_agent"), "hello"],
            })
            assert response.status_code == 200, response.text
    finally:
        asyncio.run(jb.close())

    assert captured[0]["tools"][0]["name"].startswith("nsf__collaboration__spawn_agent__")
    assert response.json()["output"][0]["namespace"] == "collaboration"


@pytest.mark.parametrize("body,code,message", [
    (
        {"error": {"message": "test context window exceeded", "code": "context_length_exceeded"}},
        "context_length_exceeded",
        "test context window exceeded",
    ),
    ({"error": None}, "400", "JetBrains returned a malformed error response."),
])
@pytest.mark.parametrize("stream", [False, True])
def test_native_stream_rejection_is_http_error(monkeypatch, stream: bool, body: dict, code: str, message: str) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=body)

    jb = _native_jb(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": "hello",
                "stream": stream,
            })
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == code
    assert error["message"] == message


def test_native_image_remote_url_rejected_before_send(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(200, json=_response_payload([]))

    jb = _native_jb(handler)
    app = _make_app(jb)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "https://mock.invalid/image.png"}],
                }],
            })
    finally:
        asyncio.run(jb.close())

    assert response.status_code == 400
    assert upstream_calls == 0


def test_native_route_stream_budget_rejection_before_headers(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    env = cost_env(tmp_path) | {"COST_SHORT_WINDOW_LIMIT_USD": "0.000001"}
    pricing = json.loads(env["COST_PRICING_JSON"])
    pricing["models"] = {
        "jetbrains:*": {"chat": {"input_per_million": "1", "output_per_million": "2"}}
    }
    env["COST_PRICING_JSON"] = json.dumps(pricing)
    config = CostTrackingConfig.from_env(env)
    ledger = SQLiteCostRepository(config.ledger_path)
    ledger.initialize()
    accounting = AsyncCostAccounting(
        config=config,
        ledger=ledger,
        pricing=PricingCatalog.from_config(config),
        billing={"jetbrains": "metered"},
    )
    upstream_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(200, json=_response_payload([]))

    jb = _native_jb(handler)
    app = _make_app(jb, accounting)
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": "hello",
                "stream": True,
            })
    finally:
        asyncio.run(jb.close())
        asyncio.run(accounting.aclose())

    assert response.status_code == 429
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["code"] == "budget_exceeded"
    assert upstream_calls == 0


@pytest.mark.parametrize("stream", [False, True])
def test_native_cost_accounting_records_actual_usage(tmp_path, stream: bool) -> None:
    async def run() -> None:
        config = CostTrackingConfig.from_env(cost_env(tmp_path))
        ledger = SQLiteCostRepository(config.ledger_path)
        ledger.initialize()
        accounting = AsyncCostAccounting(
            config=config,
            ledger=ledger,
            pricing=PricingCatalog.from_config(config),
            billing={"jetbrains": "metered"},
        )
        class Client:
            base_url = "https://grazie.test"
            token = "cost-token"
            auth_mode = None
            grazie_agent = None

        terminal = _response_payload([], response_id="resp_cost") | {"status": "incomplete"}
        stream_body = _sse_event("response.incomplete", {"response": terminal}).encode()

        def handler(request: httpx.Request) -> httpx.Response:
            if stream:
                return httpx.Response(
                    200,
                    content=stream_body,
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(200, json=_response_payload([], response_id="resp_cost"))

        cache = ConversationStateCache()
        prepared = prepare_native_responses_request(
            {"model": "jetbrains:gpt-6.1-terra", "input": "hello", "stream": stream},
            state_cache=cache,
        )
        try:
            async with accounting.reservation(
                endpoint="chat",
                model="gemini-2.5-flash",
                forecast_usage=NormalizedUsage(prompt_tokens=1),
                provider="jetbrains",
            ):
                if stream:
                    chunks = []
                    async for chunk in iter_native_responses_sse(
                        prepared=prepared,
                        chat_client=Client(),
                        resolved_config={},
                        provider_model="gpt-6.1-terra",
                        accounting=accounting,
                        state_cache=cache,
                        _transport=httpx.MockTransport(handler),
                    ):
                        chunks.append(chunk)
                    assert b"".join(chunks) == stream_body
                else:
                    result = await run_native_responses(
                        prepared=prepared,
                        chat_client=Client(),
                        resolved_config={},
                        provider_model="gpt-6.1-terra",
                        accounting=accounting,
                        state_cache=cache,
                        _transport=httpx.MockTransport(handler),
                    )
                    assert result["usage"]["total_tokens"] == 150
            await accounting.flush()
            rows = ledger.fetch_events()
            assert len(rows) == 1
            assert rows[0]["status"] == "finalized"
            assert rows[0]["prompt_tokens"] == 100
            assert rows[0]["completion_tokens"] == 50
            assert Decimal(rows[0]["estimated_cost_usd"]) == Decimal("0.0002")
        finally:
            await accounting.aclose()
            ledger.close()
    asyncio.run(run())


def test_native_cost_preflight_blocks_before_upstream_send(tmp_path) -> None:
    async def run() -> None:
        config = CostTrackingConfig.from_env(cost_env(tmp_path) | {"COST_SHORT_WINDOW_LIMIT_USD": "0.000001"})
        ledger = SQLiteCostRepository(config.ledger_path)
        ledger.initialize()
        accounting = AsyncCostAccounting(
            config=config,
            ledger=ledger,
            pricing=PricingCatalog.from_config(config),
            billing={"jetbrains": "metered"},
        )
        calls = 0
        class Client:
            base_url = "https://grazie.test"
            token = "cost-token"
            auth_mode = None
            grazie_agent = None

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=_response_payload([]))

        cache = ConversationStateCache()
        prepared = prepare_native_responses_request(
            {"model": "jetbrains:gpt-6.1-terra", "input": "hello"},
            state_cache=cache,
        )
        try:
            with pytest.raises(CostBudgetExceeded):
                async with accounting.reservation(
                    endpoint="chat",
                    model="gemini-2.5-flash",
                    forecast_usage=NormalizedUsage(prompt_tokens=1, completion_tokens=4096),
                    provider="jetbrains",
                ):
                    await run_native_responses(
                        prepared=prepared,
                        chat_client=Client(),
                        resolved_config={},
                        provider_model="gpt-6.1-terra",
                        accounting=accounting,
                        state_cache=cache,
                        _transport=httpx.MockTransport(handler),
                    )
            assert calls == 0
        finally:
            await accounting.aclose()
            ledger.close()
    asyncio.run(run())
