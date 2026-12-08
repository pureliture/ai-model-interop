from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from test_cost_backend import cost_env

from openai_compatible_bridge.core.async_cost import (
    AsyncCostAccounting,
    build_async_cost_accounting,
)
from openai_compatible_bridge.core.cost_policy import PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS
from openai_compatible_bridge.core.cost_tracking import (
    CostConfigError,
    DisabledCostAccounting,
    NormalizedUsage,
)
from openai_compatible_bridge.litellm_responses import JETBRAINS_OPENAI_RESPONSES_REGISTRATION
from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient


class _FakeProvider:
    async def close(self) -> None:
        pass


def _responses_payload() -> dict:
    return {
        "id": "resp_cost_c",
        "object": "response",
        "created_at": 123,
        "status": "completed",
        "model": "gpt-6.1-terra",
        "output": [],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    }


def _jetbrains_app(accounting, upstream_handler):
    jetbrains = JetBrainsChatClient(base_url="https://grazie.test", token="jetbrains-secret")
    jetbrains.litellm_transport = httpx.MockTransport(upstream_handler)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jetbrains,
        cost_accounting_factory=lambda: accounting,
    )
    return app, jetbrains


def test_cost_tracking_default_remains_disabled() -> None:
    assert isinstance(build_async_cost_accounting({}), DisabledCostAccounting)
    assert isinstance(
        build_async_cost_accounting({"COST_TRACKING_ENABLED": "false"}),
        DisabledCostAccounting,
    )


def test_jetbrains_product_default_is_subscription_in_registry_and_billing_map(tmp_path) -> None:
    accounting = build_async_cost_accounting(cost_env(tmp_path))
    direct = AsyncCostAccounting(config=None, billing={})
    try:
        assert PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS["jetbrains"] == "subscription"
        assert JETBRAINS_OPENAI_RESPONSES_REGISTRATION.cost_classification == "subscription"
        assert isinstance(accounting, AsyncCostAccounting)
        assert accounting.billing["jetbrains"] == "subscription"
        assert direct.billing["jetbrains"] == "subscription"
    finally:
        asyncio.run(accounting.aclose())
        asyncio.run(direct.aclose())


def test_jetbrains_bypasses_cost_admission_when_billing_json_and_pricing_are_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    accounting = build_async_cost_accounting({
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
    })
    upstream_calls = 0

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(200, json=_responses_payload())

    app, jetbrains = _jetbrains_app(accounting, upstream)
    try:
        assert isinstance(accounting, AsyncCostAccounting)
        assert accounting.gate is None
        assert accounting.billing["jetbrains"] == "subscription"
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "model": "jetbrains:gpt-6.1-terra",
                "input": "hello",
            })
        assert response.status_code == 200, response.text
        assert response.json()["id"] == "resp_cost_c"
        assert upstream_calls == 1
    finally:
        asyncio.run(jetbrains.close())
        asyncio.run(accounting.aclose())


def test_unknown_metered_provider_remains_fail_closed_with_config_diagnostic(tmp_path) -> None:
    async def run() -> None:
        accounting = build_async_cost_accounting(cost_env(tmp_path))
        try:
            assert isinstance(accounting, AsyncCostAccounting)
            assert accounting.gate is not None
            async with accounting.reservation(
                endpoint="chat",
                model="gemini-2.5-flash",
                provider="vertex",
                forecast_usage=NormalizedUsage(prompt_tokens=1),
            ):
                with pytest.raises(CostConfigError) as error:
                    await accounting.before_attempt("vertex")
            message = str(error.value)
            assert "COST_PROVIDER_BILLING_JSON" in message
            assert "vertex" in message
        finally:
            await accounting.aclose()

    asyncio.run(run())


def test_invalid_billing_json_does_not_reclassify_jetbrains_as_unknown(tmp_path) -> None:
    async def run() -> None:
        accounting = build_async_cost_accounting(cost_env(tmp_path) | {
            "COST_PROVIDER_BILLING_JSON": "not-json",
        })
        try:
            assert isinstance(accounting, AsyncCostAccounting)
            assert accounting.billing["jetbrains"] == "subscription"
            assert await accounting.before_attempt("jetbrains") is None
        finally:
            await accounting.aclose()

    asyncio.run(run())


def test_explicit_metered_operator_classification_cannot_reclassify_jetbrains(tmp_path) -> None:
    billing = {"jetbrains": "metered", "vertex": "metered"}
    accounting = build_async_cost_accounting(cost_env(tmp_path) | {
        "COST_PROVIDER_BILLING_JSON": json.dumps(billing),
    })
    try:
        assert isinstance(accounting, AsyncCostAccounting)
        assert accounting.billing["jetbrains"] == "subscription"
        assert accounting.gate is not None
        assert "jetbrains" not in accounting.gate.config.tracked_providers
        assert "vertex" in accounting.gate.config.tracked_providers
    finally:
        asyncio.run(accounting.aclose())
