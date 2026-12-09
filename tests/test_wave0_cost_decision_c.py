"""Wave 0 Cost Decision C evidence for classification-based admission control."""

import json

import pytest

from openai_compatible_bridge.core.async_cost import AsyncCostAccounting, build_async_cost_accounting
from openai_compatible_bridge.core.cost_tracking import (
    CostConfigError,
    CostReservation,
    DisabledCostAccounting,
    NormalizedUsage,
)
from openai_compatible_bridge.core.litellm_http import before_metered_attempt
from test_wave0_spike_helpers import run_async


def _enabled_env(tmp_path, billing: dict[str, str]) -> dict[str, str]:
    return {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": json.dumps(
            {
                "models": {
                    "gemini-2.5-flash": {
                        "chat": {"input_per_million": "1", "output_per_million": "2"},
                    }
                }
            }
        ),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "1",
        "COST_DAILY_LIMIT_USD": "4.00",
        "COST_PROVIDER_BILLING_JSON": json.dumps(billing),
    }


def test_cost_tracking_disabled_is_default_and_native_path_bypasses_jetbrains_without_503():
    accounting = build_async_cost_accounting({})
    assert isinstance(accounting, DisabledCostAccounting)
    assert accounting.enabled is False
    assert accounting.readiness()["healthy"] is True

    async def scenario():
        assert await before_metered_attempt(accounting, "jetbrains") is None

    run_async(scenario())


def test_subscription_and_nonbillable_bypass_while_metered_requires_reservation(tmp_path):
    billing = {"jetbrains": "subscription", "ollama": "nonbillable", "vertex": "metered"}
    accounting = build_async_cost_accounting(_enabled_env(tmp_path, billing))
    assert isinstance(accounting, AsyncCostAccounting)

    async def scenario():
        try:
            assert await accounting.before_attempt("jetbrains") is None
            assert await accounting.before_attempt("ollama") is None
            async with accounting.reservation(
                endpoint="chat",
                model="gemini-2.5-flash",
                provider="vertex",
                forecast_usage=NormalizedUsage(prompt_tokens=1),
            ):
                reservation = await accounting.before_attempt("vertex")
                assert isinstance(reservation, CostReservation)
        finally:
            await accounting.aclose()

    run_async(scenario())


def test_unknown_provider_classification_fails_closed(tmp_path):
    billing = {"vertex": "metered", "jetbrains": "subscription"}
    accounting = build_async_cost_accounting(_enabled_env(tmp_path, billing))
    assert isinstance(accounting, AsyncCostAccounting)

    async def scenario():
        try:
            with pytest.raises(CostConfigError, match="classification=None"):
                await accounting.before_attempt("unknown-metered-provider")
        finally:
            await accounting.aclose()

    run_async(scenario())


@pytest.mark.parametrize(
    "billing_json",
    [None, "", "{}", "not-json", '{"jetbrains":123}'],
    ids=["missing", "empty-string", "empty-object", "malformed", "invalid-classification"],
)
def test_jetbrains_product_default_bypasses_cost_admission_without_503(tmp_path, billing_json):
    """Enabled cost tracking must not turn absent/invalid operator billing config into a JetBrains 503."""

    env = _enabled_env(tmp_path, {"vertex": "metered"})
    if billing_json is None:
        env.pop("COST_PROVIDER_BILLING_JSON")
    else:
        env["COST_PROVIDER_BILLING_JSON"] = billing_json
    accounting = build_async_cost_accounting(env)
    assert isinstance(accounting, AsyncCostAccounting)

    async def scenario():
        try:
            assert accounting.billing["jetbrains"] == "subscription"
            assert await before_metered_attempt(accounting, "jetbrains") is None
        finally:
            await accounting.aclose()

    run_async(scenario())
