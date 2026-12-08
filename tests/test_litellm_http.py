from __future__ import annotations

import asyncio
import json

import httpx

from openai_compatible_bridge.core.async_cost import AsyncCostAccounting
from openai_compatible_bridge.core.cost_tracking import (
    CostTrackingConfig,
    NormalizedUsage,
    PricingCatalog,
    SQLiteCostRepository,
)
from test_cost_backend import cost_env

from openai_compatible_bridge.core.litellm_http import (
    AUTH_HEADER_NAMES,
    MeteredLiteLLMHTTPHandler,
    _ObservedStreamingResponse,
    close_litellm_handler,
    strip_headers,
)


class Accounting:
    def __init__(self) -> None:
        self.before = []
        self.records = []

    async def before_attempt(self, provider: str):
        self.before.append(provider)
        return None

    def record_attempt(self, reservation, usage) -> None:
        self.records.append((reservation, usage))


def test_strip_headers_removes_all_provider_auth_shapes_case_insensitively() -> None:
    headers = httpx.Headers({
        "Authorization": "Bearer bearer-secret",
        "X-Api-Key": "api-key-secret",
        "X-Goog-Api-Key": "google-secret",
        "X-Provider-Trace": "keep",
    })

    strip_headers(headers)

    assert "authorization" not in headers
    assert "x-api-key" not in headers
    assert "x-goog-api-key" not in headers
    assert headers["x-provider-trace"] == "keep"


def test_strip_headers_can_select_a_provider_specific_subset() -> None:
    headers = httpx.Headers({
        "Authorization": "Bearer bearer-secret",
        "X-Api-Key": "api-key-secret",
        "X-Goog-Api-Key": "google-secret",
    })

    strip_headers(headers, ("x-api-key", "x-goog-api-key"))

    assert headers["authorization"] == "Bearer bearer-secret"
    assert "x-api-key" not in headers
    assert "x-goog-api-key" not in headers
    assert AUTH_HEADER_NAMES == frozenset({"authorization", "x-api-key", "x-goog-api-key"})


def test_metered_litellm_handler_admits_by_provider_strips_headers_and_closes_owned_client() -> None:
    async def run() -> None:
        captured = []
        accounting = Accounting()

        def upstream(request: httpx.Request) -> httpx.Response:
            captured.append(dict(request.headers))
            return httpx.Response(200, json={"ok": True})

        handler = MeteredLiteLLMHTTPHandler(
            accounting=accounting,
            provider="jetbrains",
            strip_header_names=AUTH_HEADER_NAMES,
            transport=httpx.MockTransport(upstream),
        )
        client = handler.client
        try:
            response = await client.post(
                "https://grazie.test/v1/responses",
                headers={
                    "Authorization": "Bearer wrong-or-stale-secret",
                    "X-API-Key": "wrong-api-key",
                    "X-Goog-Api-Key": "wrong-google-key",
                    "X-LLM-Model": "openai",
                },
                json={"input": "hello"},
            )
            assert response.status_code == 200
            assert accounting.before == ["jetbrains"]
            assert "authorization" not in captured[0]
            assert "x-api-key" not in captured[0]
            assert "x-goog-api-key" not in captured[0]
            assert captured[0]["x-llm-model"] == "openai"
            assert handler.last_response is response
        finally:
            await close_litellm_handler(handler)
        assert client.is_closed

    asyncio.run(run())


def test_metered_litellm_handler_passes_real_budget_gate_and_records_usage(tmp_path) -> None:
    async def run() -> None:
        config = CostTrackingConfig.from_env(cost_env(tmp_path))
        ledger = SQLiteCostRepository(config.ledger_path)
        ledger.initialize()
        accounting = AsyncCostAccounting(
            config=config,
            ledger=ledger,
            pricing=PricingCatalog.from_config(config),
            billing={"vertex": "metered"},
        )

        def upstream(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True})

        handler = MeteredLiteLLMHTTPHandler(
            accounting=accounting,
            provider="vertex",
            transport=httpx.MockTransport(upstream),
        )
        usage = NormalizedUsage(prompt_tokens=3, completion_tokens=5, total_tokens=8)
        try:
            async with accounting.reservation(
                endpoint="chat",
                model="gemini-2.5-flash",
                forecast_usage=NormalizedUsage(prompt_tokens=1),
                provider="vertex",
            ):
                response = await handler.client.post(
                    "https://vertex.test/v1/chat",
                    json={"input": "hello"},
                )
                assert response.status_code == 200
                handler.record_usage(usage)
            await accounting.flush()
            rows = ledger.fetch_events()
            assert len(rows) == 1
            assert rows[0]["status"] == "finalized"
            assert rows[0]["provider"] == "vertex"
            assert rows[0]["prompt_tokens"] == 3
            assert rows[0]["completion_tokens"] == 5
        finally:
            await close_litellm_handler(handler)
            await accounting.aclose()
            ledger.close()

    asyncio.run(run())


class _ChunkedStream(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        pass


def test_observed_streaming_response_is_byte_exact_and_records_terminal_usage() -> None:
    async def run() -> None:
        terminal = {
            "id": "resp_observed",
            "status": "completed",
            "output": [],
            "usage": {"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
        }
        body = (
            "event: response.completed\n"
            f"data: {json.dumps({'type': 'response.completed', 'response': terminal}, separators=(',', ':'))}\n\n"
        ).encode()
        midpoint = len(body) // 2
        response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkedStream(body[:midpoint], body[midpoint:]),
        )
        records = []
        observed = _ObservedStreamingResponse(
            response,
            records.append,
            endpoint="chat",
            provider="jetbrains",
        )

        chunks = [chunk async for chunk in observed.aiter_bytes(chunk_size=7)]

        assert b"".join(chunks) == body
        assert observed.terminal_response == terminal
        assert records == [NormalizedUsage(prompt_tokens=3, completion_tokens=5, total_tokens=8)]

    asyncio.run(run())
