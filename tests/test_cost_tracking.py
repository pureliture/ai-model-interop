from __future__ import annotations

import contextlib
import copy
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Iterator, Mapping

import pytest

from openai_compatible_bridge.core.cost_tracking import (
    LEDGER_ALLOWED_FIELDS,
    BillingExportPermissionDenied,
    BudgetGate,
    CostAccountingStore,
    CostBudgetExceeded,
    CostConfigError,
    CostEstimator,
    CostLedger,
    CostLedgerValidationError,
    CostTrackingError,
    CostSubsystemHealth,
    CostSubsystemUnhealthy,
    CostTrackingConfig,
    InMemoryCostRepository,
    ICostRepository,
    NormalizedUsage,
    PricingCatalog,
    ReconciliationJob,
    ReconciliationResult,
    SQLiteCostRepository,
    CostUsageSummary,
    read_provider_daily_usage_summary_from_sqlite,
    _coerce_day,
    _iso,
    _normalize_ledger_value,
)


def _pricing_json() -> str:
    return json.dumps(
        {
            "source": "unit-test",
            "version": "2026-06-22",
            "currency": "USD",
            "models": {
                "chat-model": {
                    "chat": {
                        "input_per_million": "0.10",
                        "output_per_million": "0.30",
                    }
                },
                "embedding-model": {
                    "embeddings": {
                        "embedding_per_million": "0.20",
                    }
                },
                "rerank-model": {
                    "rerank": {
                        "rerank_per_unit": "0.005",
                    }
                },
            },
        }
    )


def test_config_disabled_has_no_budget_defaults():
    config = CostTrackingConfig.from_env({})

    assert config.enabled is False
    assert config.short_window_limit_usd is None
    assert config.daily_limit_usd is None
    assert config.ledger_path is None


def test_config_enabled_requires_ledger_pricing_and_budgets(tmp_path):
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "1.25",
        "COST_DAILY_LIMIT_USD": "4.00",
    }

    config = CostTrackingConfig.from_env(env)

    assert config.enabled is True
    assert config.ledger_path == tmp_path / "cost.db"
    assert config.short_window_seconds == 60
    assert config.short_window_limit_usd == Decimal("1.25")
    assert config.daily_limit_usd == Decimal("4.00")


def test_config_enabled_accepts_unlimited_budget_limits(tmp_path):
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "unlimited",
        "COST_DAILY_LIMIT_USD": "unlimited",
    }

    config = CostTrackingConfig.from_env(env)

    assert config.enabled is True
    assert config.short_window_limit_usd is None
    assert config.daily_limit_usd is None


def test_config_enabled_accepts_provider_scope(tmp_path):
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "unlimited",
        "COST_DAILY_LIMIT_USD": "unlimited",
        "COST_TRACKING_PROVIDERS": "ollama, vertex",
    }

    config = CostTrackingConfig.from_env(env)

    assert config.tracked_providers == ("ollama", "vertex")


def test_config_enabled_fails_closed_when_budget_missing(tmp_path):
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "1.25",
    }

    with pytest.raises(CostConfigError, match="COST_DAILY_LIMIT_USD"):
        CostTrackingConfig.from_env(env)


def test_admin_enabled_requires_separate_admin_key(tmp_path):
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_ADMIN_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "1.25",
        "COST_DAILY_LIMIT_USD": "4.00",
    }

    with pytest.raises(CostConfigError, match="COST_ADMIN_API_KEY"):
        CostTrackingConfig.from_env(env)


def test_pricing_catalog_estimates_chat_embeddings_and_rerank():
    catalog = PricingCatalog.from_json(_pricing_json())
    estimator = CostEstimator(catalog)

    chat_cost = estimator.estimate(
        model="chat-model",
        endpoint="chat",
        usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    embedding_cost = estimator.estimate(
        model="embedding-model",
        endpoint="embeddings",
        usage=NormalizedUsage(embedding_tokens=2000, total_tokens=2000),
    )
    rerank_cost = estimator.estimate(
        model="rerank-model",
        endpoint="rerank",
        usage=NormalizedUsage(rerank_units=3),
    )

    assert chat_cost == Decimal("0.00025")
    assert embedding_cost == Decimal("0.0004")
    assert rerank_cost == Decimal("0.015")


def test_pricing_catalog_rejects_negative_prices():
    raw = json.loads(_pricing_json())
    raw["models"]["chat-model"]["chat"]["input_per_million"] = "-0.01"

    with pytest.raises(CostConfigError, match="input_per_million"):
        PricingCatalog.from_json(json.dumps(raw))


def test_pricing_catalog_missing_entry_fails_closed():
    catalog = PricingCatalog.from_json(_pricing_json())
    estimator = CostEstimator(catalog)

    with pytest.raises(CostConfigError, match="missing pricing"):
        estimator.estimate(
            model="chat-model",
            endpoint="embeddings",
            usage=NormalizedUsage(embedding_tokens=1),
        )


def test_pricing_catalog_uses_explicit_ollama_wildcard_for_dynamic_chat_models():
    catalog = PricingCatalog.from_json(
        json.dumps(
            {
                "source": "unit-test",
                "version": "2026-06-23",
                "currency": "USD",
                "models": {
                    "ollama:*": {
                        "chat": {
                            "input_per_million": "0.25",
                            "output_per_million": "0.50",
                        }
                    }
                },
            }
        )
    )
    estimator = CostEstimator(catalog)

    cost = estimator.estimate(
        model="ollama:qwen3.5:cloud",
        endpoint="chat",
        usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=2000),
    )

    assert cost == Decimal("0.00125")


def test_pricing_catalog_exact_ollama_model_overrides_wildcard():
    catalog = PricingCatalog.from_json(
        json.dumps(
            {
                "source": "unit-test",
                "version": "2026-06-23",
                "currency": "USD",
                "models": {
                    "ollama:*": {
                        "chat": {
                            "input_per_million": "10.00",
                            "output_per_million": "10.00",
                        }
                    },
                    "ollama:qwen3.5:cloud": {
                        "chat": {
                            "input_per_million": "0.25",
                            "output_per_million": "0.50",
                        }
                    },
                },
            }
        )
    )
    estimator = CostEstimator(catalog)

    cost = estimator.estimate(
        model="ollama:qwen3.5:cloud",
        endpoint="chat",
        usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=2000),
    )

    assert cost == Decimal("0.00125")


def test_ledger_creates_allowlist_schema(tmp_path):
    ledger = CostLedger(tmp_path / "cost.db")
    ledger.initialize()

    rows = ledger.connection.execute("PRAGMA table_info(cost_events)").fetchall()
    columns = [row["name"] for row in rows]

    assert columns == list(LEDGER_ALLOWED_FIELDS)
    assert ledger.connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='cost_daily_aggregates'"
    ).fetchone()
    assert ledger.connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='cost_reconciliation_results'"
    ).fetchone()


def test_ledger_persists_only_allowlisted_fields(tmp_path):
    ledger = CostLedger(tmp_path / "cost.db")
    row = ledger.record_event(
        {
            "reservation_id": "res-1",
            "internal_request_id": "req-1",
            "endpoint": "chat",
            "model": "chat-model",
            "status": "finalized",
            "billing_eligible": True,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "forecast_cost_usd": Decimal("0.00001"),
            "estimated_cost_usd": Decimal("0.00002"),
            "currency": "USD",
            "pricing_source": "unit-test",
            "pricing_version": "2026-06-22",
            "created_at": "2026-06-22T00:00:00Z",
            "finalized_at": "2026-06-22T00:00:01Z",
            "reconciliation_status": "pending",
        }
    )

    stored = ledger.fetch_events()[0]

    assert set(stored) == set(LEDGER_ALLOWED_FIELDS)
    assert row["event_id"].startswith("costevt-")
    assert stored["billing_eligible"] == 1
    assert stored["estimated_cost_usd"] == "0.00002"
    assert stored["endpoint"] == "chat"


def test_ledger_rejects_non_allowlisted_payload_fields(tmp_path):
    ledger = CostLedger(tmp_path / "cost.db")

    with pytest.raises(CostLedgerValidationError, match="prompt"):
        ledger.record_event({"endpoint": "chat", "prompt": "do not persist me"})

    with pytest.raises(CostLedgerValidationError, match="raw_provider_response"):
        ledger.record_event({"endpoint": "chat", "raw_provider_response": {"secret": True}})

    assert ledger.fetch_events() == []


def test_ledger_retention_prunes_old_request_events(tmp_path):
    now = datetime(2026, 6, 22, tzinfo=timezone.utc)
    ledger = CostLedger(tmp_path / "cost.db", request_retention_days=90)
    ledger.record_event(
        {
            "endpoint": "chat",
            "model": "chat-model",
            "status": "finalized",
            "billing_eligible": True,
            "estimated_cost_usd": Decimal("1.00"),
            "created_at": "2026-02-01T00:00:00Z",
        }
    )
    ledger.record_event(
        {
            "endpoint": "chat",
            "model": "chat-model",
            "status": "finalized",
            "billing_eligible": True,
            "estimated_cost_usd": Decimal("2.00"),
            "created_at": "2026-06-01T00:00:00Z",
        }
    )

    deleted = ledger.prune(now=now)

    assert deleted["cost_events"] == 1
    events = ledger.fetch_events()
    assert len(events) == 1
    assert events[0]["estimated_cost_usd"] == "2.00"


def test_ledger_failure_marks_cost_subsystem_unhealthy(tmp_path, monkeypatch):
    ledger = CostLedger(tmp_path / "cost.db")
    health = CostSubsystemHealth()
    store = CostAccountingStore(ledger, health)

    def fail_write(fields):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(ledger, "record_event", fail_write)

    with pytest.raises(CostSubsystemUnhealthy, match="disk full"):
        store.record_event({"endpoint": "chat"})

    assert health.healthy is False
    with pytest.raises(CostSubsystemUnhealthy, match="disk full"):
        store.ensure_healthy()


def _enabled_config(
    tmp_path,
    *,
    short_limit="1.00",
    daily_limit="4.00",
    consumer_limits: Mapping[str, str] | None = None,
) -> CostTrackingConfig:
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": short_limit,
        "COST_DAILY_LIMIT_USD": daily_limit,
    }
    if consumer_limits is not None:
        env["COST_CONSUMER_LIMITS_JSON"] = json.dumps(consumer_limits)
    return CostTrackingConfig.from_env(env)


def test_config_consumer_limits_parse_and_default_fallback(tmp_path):
    config = _enabled_config(
        tmp_path,
        consumer_limits={"repowise": "1.50", "kagent": "1.50", "free": "unlimited", "default": "0.25"},
    )

    assert config.consumer_limit_for("repowise") == (True, Decimal("1.50"))
    assert config.consumer_limit_for("kagent") == (True, Decimal("1.50"))
    assert config.consumer_limit_for("free") == (True, None)
    assert config.consumer_limit_for("unregistered") == (True, Decimal("0.25"))
    assert config.consumer_limit_for(None) == (False, None)


@pytest.mark.parametrize("raw", [
    "{",
    "[]",
    json.dumps({"Bad": "1.00"}),
    json.dumps({"repowise": "0"}),
    json.dumps({"repowise": "-1.00"}),
    json.dumps({"repowise": {}}),
])
def test_config_consumer_limits_reject_unsafe_values(tmp_path, raw):
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "1.00",
        "COST_DAILY_LIMIT_USD": "4.00",
        "COST_CONSUMER_LIMITS_JSON": raw,
    }

    with pytest.raises(CostConfigError, match="COST_CONSUMER_LIMITS_JSON"):
        CostTrackingConfig.from_env(env)


def test_budget_gate_reserves_and_finalizes_success(tmp_path):
    config = _enabled_config(tmp_path)
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    reservation = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    gate.finalize_success(
        reservation,
        NormalizedUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )

    event = ledger.fetch_events()[0]
    assert event["status"] == "finalized"
    assert event["billing_eligible"] == 1
    assert event["prompt_tokens"] == 10
    assert event["completion_tokens"] == 20
    assert event["estimated_cost_usd"] == "0.000007"


def test_budget_gate_blocks_short_window_before_upstream(tmp_path):
    config = _enabled_config(tmp_path, short_limit="0.0001", daily_limit="4.00")
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    with pytest.raises(CostBudgetExceeded) as excinfo:
        gate.preflight(
            endpoint="chat",
            model="chat-model",
            forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        )

    block = excinfo.value.block
    assert block.limit_type == "short_window"
    assert block.configured_limit == Decimal("0.0001")
    event = ledger.fetch_events()[0]
    assert event["status"] == "blocked"
    assert event["billing_eligible"] == 0
    assert event["limit_type"] == "short_window"


def test_budget_gate_blocks_daily_window(tmp_path):
    config = _enabled_config(tmp_path, short_limit="10.00", daily_limit="0.0001")
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    with pytest.raises(CostBudgetExceeded) as excinfo:
        gate.preflight(
            endpoint="chat",
            model="chat-model",
            forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        )

    assert excinfo.value.block.limit_type == "daily"
    assert ledger.fetch_events()[0]["limit_type"] == "daily"


def test_budget_gate_consumer_limit_isolates_consumers_and_records_events(tmp_path):
    config = _enabled_config(
        tmp_path,
        short_limit="1.00",
        daily_limit="4.00",
        consumer_limits={"consumer-a": "0.0003", "consumer-b": "0.0003"},
    )
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))
    usage = NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    first = gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage, consumer="consumer-a")
    assert first is not None
    with pytest.raises(CostBudgetExceeded) as excinfo:
        gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage, consumer="consumer-a")

    block = excinfo.value.block
    assert block.limit_type == "consumer"
    assert block.consumer == "consumer-a"
    assert block.configured_limit == Decimal("0.0003")
    assert block.current_estimated_spend == Decimal("0.00025")

    assert gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage, consumer="consumer-b") is not None
    assert gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage) is not None

    events = ledger.fetch_events()
    assert [event["consumer"] for event in events] == ["consumer-a", "consumer-a", "consumer-b", None]
    assert events[0]["status"] == "reserved"
    assert events[1]["status"] == "blocked"
    assert events[1]["limit_type"] == "consumer"

    status = gate.admin_status(consumer="consumer-a")
    assert status["consumer_limits"]["consumer-a"] == "0.0003"
    assert status["consumer"]["id"] == "consumer-a"
    assert status["consumer"]["configured"] is True
    assert status["consumer"]["limit"] == "0.0003"
    assert status["consumer"]["estimated_spend"] == "0.00025"
    assert status["consumer"]["blocked"] is False


def test_budget_gate_global_daily_limit_can_block_before_consumer_limit(tmp_path):
    config = _enabled_config(
        tmp_path,
        short_limit="1.00",
        daily_limit="0.0004",
        consumer_limits={"consumer-a": "0.001"},
    )
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))
    usage = NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    assert gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage, consumer="consumer-a") is not None
    with pytest.raises(CostBudgetExceeded) as excinfo:
        gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage, consumer="consumer-a")

    assert excinfo.value.block.limit_type == "daily"
    assert excinfo.value.block.consumer is None
    assert ledger.fetch_events()[1]["consumer"] == "consumer-a"


def test_budget_gate_default_consumer_limit_applies_only_to_identified_unregistered_consumers(tmp_path):
    config = _enabled_config(
        tmp_path,
        short_limit="1.00",
        daily_limit="4.00",
        consumer_limits={"default": "0.0003"},
    )
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))
    usage = NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    assert gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage, consumer="new-consumer") is not None
    with pytest.raises(CostBudgetExceeded) as excinfo:
        gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage, consumer="new-consumer")
    assert excinfo.value.block.limit_type == "consumer"
    assert excinfo.value.block.consumer == "new-consumer"

    # 헤더가 없는 요청은 default consumer 상한이 아니라 전역 상한만 적용한다.
    assert gate.preflight(endpoint="chat", model="chat-model", forecast_usage=usage) is not None
    status = gate.admin_status(consumer="new-consumer")
    assert status["consumer"]["limit_source"] == "default"


def test_budget_gate_rejects_invalid_consumer_before_writing_events(tmp_path):
    config = _enabled_config(tmp_path, consumer_limits={"consumer-a": "1.00"})
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    with pytest.raises(CostConfigError, match="consumer"):
        gate.preflight(
            endpoint="chat",
            model="chat-model",
            forecast_usage=NormalizedUsage(prompt_tokens=1),
            consumer="BadConsumer",
        )

    assert ledger.fetch_events() == []


def test_sqlite_initialize_adds_consumer_to_pre_consumer_ledger(tmp_path):
    path = tmp_path / "cost.db"
    conn = sqlite3.connect(path)
    old_columns = [name for name in LEDGER_ALLOWED_FIELDS if name != "consumer"]
    column_sql = []
    for name in old_columns:
        if name == "event_id":
            column_sql.append("event_id TEXT PRIMARY KEY")
        elif name in {"billing_eligible", "prompt_tokens", "completion_tokens", "total_tokens", "embedding_tokens", "rerank_units"}:
            column_sql.append(f"{name} INTEGER")
        else:
            column_sql.append(f"{name} TEXT")
    conn.execute(f"CREATE TABLE cost_events ({', '.join(column_sql)})")
    conn.commit()
    conn.close()

    ledger = CostLedger(path)
    try:
        columns = {row["name"] for row in ledger.connection.execute("PRAGMA table_info(cost_events)").fetchall()}
        assert "consumer" in columns
    finally:
        ledger.close()


def test_budget_gate_unlimited_limits_track_without_blocking(tmp_path):
    config = _enabled_config(tmp_path, short_limit="unlimited", daily_limit="unlimited")
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    reservation = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=2_000_000, completion_tokens=2_000_000),
    )
    gate.finalize_success(
        reservation,
        NormalizedUsage(prompt_tokens=2_000_000, completion_tokens=2_000_000),
    )

    status = gate.admin_status()
    event = ledger.fetch_events()[0]
    assert event["status"] == "finalized"
    assert status["short_window"]["limit"] == "unlimited"
    assert status["short_window"]["blocked"] is False
    assert status["daily"]["limit"] == "unlimited"
    assert status["daily"]["blocked"] is False


def test_budget_gate_provider_scope_skips_untracked_provider_without_pricing(tmp_path):
    env = {
        "COST_TRACKING_ENABLED": "true",
        "COST_LEDGER_PATH": str(tmp_path / "cost.db"),
        "COST_PRICING_JSON": _pricing_json(),
        "COST_SHORT_WINDOW_SECONDS": "60",
        "COST_SHORT_WINDOW_LIMIT_USD": "unlimited",
        "COST_DAILY_LIMIT_USD": "unlimited",
        "COST_TRACKING_PROVIDERS": "ollama",
    }
    config = CostTrackingConfig.from_env(env)
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    skipped = gate.preflight(
        endpoint="chat",
        model="vertex-chat-model-without-pricing",
        forecast_usage=NormalizedUsage(prompt_tokens=100, completion_tokens=50),
        provider="vertex",
    )
    tracked = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=100, completion_tokens=50),
        provider="ollama",
    )

    assert skipped is None
    assert tracked is not None
    events = ledger.fetch_events()
    assert len(events) == 1
    assert events[0]["provider"] == "ollama"


def test_admin_status_provider_filter_reports_usage_and_unlimited_enforcement(tmp_path):
    config = _enabled_config(tmp_path, short_limit="unlimited", daily_limit="unlimited")
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    vertex = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=100, completion_tokens=100),
        provider="vertex",
    )
    assert vertex is not None
    gate.finalize_success(vertex, NormalizedUsage(prompt_tokens=10, completion_tokens=10))
    ollama = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=100, completion_tokens=100),
        provider="ollama",
    )
    assert ollama is not None
    gate.finalize_success(ollama, NormalizedUsage(prompt_tokens=3, completion_tokens=4))

    status = gate.admin_status(provider="ollama")

    assert status["view_provider"] == "ollama"
    assert status["daily"]["usage_tokens"] == 7
    assert status["daily"]["prompt_tokens"] == 3
    assert status["daily"]["completion_tokens"] == 4
    assert status["daily"]["limit_kind"] == "unlimited"
    assert status["daily"]["enforcement"] == "disabled"
    assert status["daily"]["blocked"] is False


def test_provider_daily_usage_summary_handles_old_ledger_schema(tmp_path):
    path = tmp_path / "cost.db"
    conn = sqlite3.connect(path)
    old_columns = [name for name in LEDGER_ALLOWED_FIELDS if name != "provider"]
    column_sql = []
    for name in old_columns:
        if name == "event_id":
            column_sql.append("event_id TEXT PRIMARY KEY")
        else:
            column_sql.append(f"{name} TEXT")
    conn.execute(f"CREATE TABLE cost_events ({', '.join(column_sql)})")
    conn.execute(
        "INSERT INTO cost_events (event_id, endpoint, model, status, billing_eligible, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        ("old-1", "chat", "legacy", "finalized", "1", _iso(datetime.now(timezone.utc))),
    )
    conn.commit()
    conn.close()

    assert read_provider_daily_usage_summary_from_sqlite(path, "ollama") is None

    ledger = CostLedger(path)
    try:
        columns = {row["name"] for row in ledger.connection.execute("PRAGMA table_info(cost_events)").fetchall()}
        assert "provider" in columns
    finally:
        ledger.close()


def test_budget_gate_release_nonbillable_removes_reserved_spend(tmp_path):
    config = _enabled_config(tmp_path, short_limit="0.0003", daily_limit="4.00")
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    reservation = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    gate.release_nonbillable(reservation, "upstream_error")
    second = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )

    events = ledger.fetch_events()
    assert events[0]["status"] == "released_upstream_error"
    assert events[0]["billing_eligible"] == 0
    assert second.reservation_id != reservation.reservation_id


def test_budget_gate_estimated_only_keeps_forecast_spend(tmp_path):
    config = _enabled_config(tmp_path)
    ledger = CostLedger(tmp_path / "cost.db")
    gate = BudgetGate(config=config, ledger=ledger, pricing=PricingCatalog.from_json(_pricing_json()))

    reservation = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    gate.finalize_estimated_only(reservation, "missing_usage")

    event = ledger.fetch_events()[0]
    assert event["status"] == "estimated_only"
    assert event["billing_eligible"] == 1
    assert event["estimated_cost_usd"] == event["forecast_cost_usd"]


class _FakeBillingAdapter:
    def __init__(self, value=None, exc=None):
        self.value = value
        self.exc = exc
        self.days = []

    def daily_cost(self, day):
        self.days.append(day)
        if self.exc is not None:
            raise self.exc
        return self.value


def _ledger_with_reconciliation_event(tmp_path, *, amount="1.00") -> CostLedger:
    ledger = CostLedger(tmp_path / "cost.db")
    ledger.record_event(
        {
            "endpoint": "chat",
            "model": "chat-model",
            "status": "finalized",
            "billing_eligible": True,
            "estimated_cost_usd": Decimal(amount),
            "created_at": "2026-06-21T12:00:00Z",
        }
    )
    return ledger


def test_reconciliation_matched_persists_result(tmp_path):
    ledger = _ledger_with_reconciliation_event(tmp_path, amount="1.00")
    adapter = _FakeBillingAdapter(value="1.00")
    job = ReconciliationJob(ledger=ledger, billing_adapter=adapter)

    result = job.reconcile_day("2026-06-21")

    assert result.status == "matched"
    assert result.wrapper_estimated_cost_usd == Decimal("1.00")
    assert result.billing_export_cost == Decimal("1.00")
    assert result.delta_usd == Decimal("0.00")
    latest = ledger.latest_reconciliation_result()
    assert latest is not None
    assert latest["status"] == "matched"


def test_reconciliation_mismatch_persists_delta(tmp_path):
    ledger = _ledger_with_reconciliation_event(tmp_path, amount="1.00")
    job = ReconciliationJob(ledger=ledger, billing_adapter=_FakeBillingAdapter(value="1.50"))

    result = job.reconcile_day("2026-06-21")

    assert result.status == "mismatch"
    assert result.delta_usd == Decimal("-0.50")
    latest = ledger.latest_reconciliation_result()
    assert latest is not None
    assert latest["status"] == "mismatch"
    assert latest["delta_usd"] == "-0.50"


def test_reconciliation_pending_when_billing_row_missing(tmp_path):
    ledger = _ledger_with_reconciliation_event(tmp_path, amount="1.00")
    job = ReconciliationJob(ledger=ledger, billing_adapter=_FakeBillingAdapter(value=None))

    result = job.reconcile_day("2026-06-21")

    assert result.status == "pending"
    assert result.billing_export_cost is None
    latest = ledger.latest_reconciliation_result()
    assert latest is not None
    assert latest["status"] == "pending"


def test_reconciliation_unavailable_without_adapter(tmp_path):
    ledger = _ledger_with_reconciliation_event(tmp_path, amount="1.00")
    job = ReconciliationJob(ledger=ledger, billing_adapter=None)

    result = job.reconcile_day("2026-06-21")

    assert result.status == "unavailable"
    assert "not configured" in result.error_message
    latest = ledger.latest_reconciliation_result()
    assert latest is not None
    assert latest["status"] == "unavailable"


def test_reconciliation_permission_denied_is_error_not_request_path_failure(tmp_path):
    ledger = _ledger_with_reconciliation_event(tmp_path, amount="1.00")
    job = ReconciliationJob(
        ledger=ledger,
        billing_adapter=_FakeBillingAdapter(exc=BillingExportPermissionDenied("bigquery.jobs.create denied")),
    )

    result = job.reconcile_day("2026-06-21")

    assert result.status == "error"
    assert "permission denied" in result.error_message
    latest = ledger.latest_reconciliation_result()
    assert latest is not None
    assert latest["status"] == "error"
    assert "bigquery.jobs.create denied" in latest["error_message"]


def test_in_memory_cost_repository_interface_compliance():
    repo = InMemoryCostRepository()
    assert isinstance(repo, ICostRepository)
    assert isinstance(repo, SQLiteCostRepository)


def test_in_memory_cost_repository_budget_gate_integration(tmp_path):
    config = _enabled_config(tmp_path, short_limit="0.0003", daily_limit="4.00")
    repo = InMemoryCostRepository()
    gate = BudgetGate(config=config, ledger=repo, pricing=PricingCatalog.from_json(_pricing_json()))

    reservation = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    gate.finalize_success(
        reservation,
        NormalizedUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )

    event = repo.fetch_events()[0]
    assert event["status"] == "finalized"
    assert event["billing_eligible"] == 1
    assert event["estimated_cost_usd"] == "0.000007"

    with pytest.raises(CostBudgetExceeded):
        gate.preflight(
            endpoint="chat",
            model="chat-model",
            forecast_usage=NormalizedUsage(prompt_tokens=2000, completion_tokens=1000, total_tokens=3000),
        )

class MockCostRepository(ICostRepository):
    def __init__(self, now_fn=None) -> None:
        self.events: list[dict[str, Any]] = []
        self.reconciliation_results: dict[str, dict[str, Any]] = {}
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._backup_events: list[dict[str, Any]] | None = None
        self._backup_reconciliation: dict[str, dict[str, Any]] | None = None
        self._in_transaction = False

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        was_in_trans = self._in_transaction
        if not was_in_trans:
            self._in_transaction = True
            self._backup_events = copy.deepcopy(self.events)
            self._backup_reconciliation = copy.deepcopy(self.reconciliation_results)
        try:
            yield
        except Exception:
            if not was_in_trans:
                assert self._backup_events is not None
                assert self._backup_reconciliation is not None
                self.events = self._backup_events
                self.reconciliation_results = self._backup_reconciliation
            raise
        finally:
            if not was_in_trans:
                self._in_transaction = False
                self._backup_events = None
                self._backup_reconciliation = None

    def initialize(self) -> None:
        pass

    def close(self) -> None:
        pass

    def record_event(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        with self.transaction():
            return self.insert_event(fields)

    def prepare_event(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        import uuid
        unknown = sorted(set(fields) - set(LEDGER_ALLOWED_FIELDS))
        if unknown:
            raise CostLedgerValidationError(f"cost ledger event has non-allowlisted fields: {unknown}")
        row = {name: fields.get(name) for name in LEDGER_ALLOWED_FIELDS}
        row["event_id"] = row["event_id"] or f"costevt-{uuid.uuid4().hex}"
        row["created_at"] = row["created_at"] or _iso(self._now_fn())
        return {name: _normalize_ledger_value(name, value) for name, value in row.items()}

    def insert_event(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        normalized = self.prepare_event(fields)
        self.events.append(normalized)
        return normalized

    def fetch_events(self, *, limit: int = 100) -> list[dict[str, Any]]:
        sorted_events = sorted(self.events, key=lambda e: e["created_at"])
        return sorted_events[:limit]

    def sum_estimated_since(
        self,
        cutoff: datetime,
        statuses: tuple[str, ...] | None = None,
        providers: tuple[str, ...] | None = None,
        consumer: str | None = None,
    ) -> Decimal:
        cutoff_str = _iso(cutoff)
        total = Decimal("0")
        for e in self.events:
            if e["created_at"] < cutoff_str:
                continue
            if e["billing_eligible"] != 1:
                continue
            if statuses is not None and e["status"] not in statuses:
                continue
            if providers is not None and e.get("provider") not in providers:
                continue
            if consumer is not None and e.get("consumer") != consumer:
                continue
            if e["estimated_cost_usd"] is not None:
                total += Decimal(str(e["estimated_cost_usd"]))
        return total

    def daily_estimated_spend(
        self,
        day: str | date,
        providers: tuple[str, ...] | None = None,
        consumer: str | None = None,
    ) -> Decimal:
        day_value = _coerce_day(day)
        start = datetime(day_value.year, day_value.month, day_value.day, tzinfo=timezone.utc)
        end = start + timedelta(days=1)
        start_str = _iso(start)
        end_str = _iso(end)
        total = Decimal("0")
        for e in self.events:
            if e["created_at"] < start_str or e["created_at"] >= end_str:
                continue
            if e["billing_eligible"] != 1:
                continue
            if e["status"] not in {"reserved", "finalized", "estimated_only"}:
                continue
            if providers is not None and e.get("provider") not in providers:
                continue
            if consumer is not None and e.get("consumer") != consumer:
                continue
            if e["estimated_cost_usd"] is not None:
                total += Decimal(str(e["estimated_cost_usd"]))
        return total

    def usage_summary_since(
        self,
        cutoff: datetime,
        statuses: tuple[str, ...] | None = None,
        providers: tuple[str, ...] | None = None,
        consumer: str | None = None,
    ) -> CostUsageSummary:
        cutoff_str = _iso(cutoff)
        estimated_cost = Decimal("0")
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        event_count = 0
        for e in self.events:
            if e["created_at"] < cutoff_str:
                continue
            if e["billing_eligible"] != 1:
                continue
            if statuses is not None and e["status"] not in statuses:
                continue
            if providers is not None and e.get("provider") not in providers:
                continue
            if consumer is not None and e.get("consumer") != consumer:
                continue
            event_count += 1
            estimated_cost += Decimal(str(e["estimated_cost_usd"] or "0"))
            prompt_tokens += int(e["prompt_tokens"] or 0)
            completion_tokens += int(e["completion_tokens"] or 0)
            total_tokens += int(e["total_tokens"] or 0) or int(e["prompt_tokens"] or 0) + int(e["completion_tokens"] or 0)
        return CostUsageSummary(
            estimated_cost_usd=estimated_cost,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            event_count=event_count,
        )

    def record_reconciliation_result(self, result: ReconciliationResult) -> None:
        self.reconciliation_results[result.day] = {
            "day": result.day,
            "wrapper_estimated_cost_usd": None if result.wrapper_estimated_cost_usd is None else str(result.wrapper_estimated_cost_usd),
            "billing_export_cost": None if result.billing_export_cost is None else str(result.billing_export_cost),
            "delta_usd": None if result.delta_usd is None else str(result.delta_usd),
            "status": result.status,
            "checked_at": result.checked_at,
            "error_message": result.error_message,
        }

    def latest_reconciliation_result(self) -> dict[str, Any] | None:
        if not self.reconciliation_results:
            return None
        sorted_results = sorted(self.reconciliation_results.values(), key=lambda r: r["checked_at"], reverse=True)
        return sorted_results[0]

    def prune(self, *, now: datetime | None = None) -> dict[str, int]:
        current = now or self._now_fn()
        request_cutoff = _iso(current - timedelta(days=90))
        aggregate_cutoff = (current - timedelta(days=13 * 31)).date().isoformat()
        new_events = []
        pruned_events = 0
        for e in self.events:
            if e["created_at"] < request_cutoff:
                pruned_events += 1
            else:
                new_events.append(e)
        self.events = new_events
        new_recon = {}
        pruned_recon = 0
        for day, r in self.reconciliation_results.items():
            if day < aggregate_cutoff:
                pruned_recon += 1
            else:
                new_recon[day] = r
        self.reconciliation_results = new_recon
        return {
            "cost_events": pruned_events,
            "cost_daily_aggregates": 0,
            "cost_reconciliation_results": pruned_recon,
        }

    def update_reservation(
        self,
        reservation_id: str,
        *,
        status: str,
        billing_eligible: bool,
        usage: NormalizedUsage,
        estimated_cost_usd: Decimal,
        finalized_at: str,
    ) -> None:
        total_tokens = usage.total_tokens or usage.prompt_tokens + usage.completion_tokens + usage.embedding_tokens
        for e in self.events:
            if e["reservation_id"] == reservation_id:
                e["status"] = status
                e["billing_eligible"] = int(billing_eligible)
                e["prompt_tokens"] = usage.prompt_tokens
                e["completion_tokens"] = usage.completion_tokens
                e["total_tokens"] = total_tokens
                e["embedding_tokens"] = usage.embedding_tokens
                e["rerank_units"] = usage.rerank_units
                e["estimated_cost_usd"] = str(estimated_cost_usd)
                e["finalized_at"] = finalized_at
                return
        raise CostTrackingError(f"reservation not found: {reservation_id}")


def test_mock_cost_repository_budget_gate_integration(tmp_path):
    config = _enabled_config(tmp_path, short_limit="0.0003", daily_limit="4.00")
    repo = MockCostRepository()
    gate = BudgetGate(config=config, ledger=repo, pricing=PricingCatalog.from_json(_pricing_json()))

    reservation = gate.preflight(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
    )
    gate.finalize_success(
        reservation,
        NormalizedUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )

    event = repo.fetch_events()[0]
    assert event["status"] == "finalized"
    assert event["billing_eligible"] == 1
    assert event["estimated_cost_usd"] == "0.000007"

    with pytest.raises(CostBudgetExceeded):
        gate.preflight(
            endpoint="chat",
            model="chat-model",
            forecast_usage=NormalizedUsage(prompt_tokens=2000, completion_tokens=1000, total_tokens=3000),
        )


def test_mock_cost_repository_transaction_rollback():
    repo = MockCostRepository()
    repo.insert_event({
        "reservation_id": "res-existing",
        "internal_request_id": "req-existing",
        "endpoint": "chat",
        "model": "chat-model",
        "status": "reserved",
        "billing_eligible": True,
        "forecast_cost_usd": Decimal("0.001"),
        "estimated_cost_usd": Decimal("0.001"),
        "currency": "USD",
        "pricing_source": "unit-test",
        "pricing_version": "1.0",
        "created_at": None,
        "finalized_at": None,
        "reconciliation_status": None,
    })

    with pytest.raises(ValueError, match="force rollback"):
        with repo.transaction():
            repo.insert_event({
                "reservation_id": "res-new",
                "internal_request_id": "req-new",
                "endpoint": "chat",
                "model": "chat-model",
                "status": "reserved",
                "billing_eligible": True,
                "forecast_cost_usd": Decimal("0.002"),
                "estimated_cost_usd": Decimal("0.002"),
                "currency": "USD",
                "pricing_source": "unit-test",
                "pricing_version": "1.0",
                "created_at": None,
                "finalized_at": None,
                "reconciliation_status": None,
            })
            raise ValueError("force rollback")

    assert len(repo.events) == 1
    assert repo.events[0]["reservation_id"] == "res-existing"


@pytest.mark.anyio
async def test_budget_reservation_context_success(tmp_path):
    config = _enabled_config(tmp_path, short_limit="1.00", daily_limit="4.00")
    repo = MockCostRepository()
    gate = BudgetGate(config=config, ledger=repo, pricing=PricingCatalog.from_json(_pricing_json()))

    async with gate.reservation(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=100, completion_tokens=50),
    ) as ctx:
        ctx.complete(NormalizedUsage(prompt_tokens=10, completion_tokens=20))

    events = repo.fetch_events()
    assert len(events) == 1
    assert events[0]["status"] == "finalized"
    assert events[0]["estimated_cost_usd"] == "0.000007"


@pytest.mark.anyio
async def test_budget_reservation_context_exception(tmp_path):
    config = _enabled_config(tmp_path, short_limit="1.00", daily_limit="4.00")
    repo = MockCostRepository()
    gate = BudgetGate(config=config, ledger=repo, pricing=PricingCatalog.from_json(_pricing_json()))

    with pytest.raises(ValueError, match="some error"):
        async with gate.reservation(
            endpoint="chat",
            model="chat-model",
            forecast_usage=NormalizedUsage(prompt_tokens=100, completion_tokens=50),
        ):
            raise ValueError("some error")

    events = repo.fetch_events()
    assert len(events) == 1
    assert events[0]["status"] == "released_upstream_error"


@pytest.mark.anyio
async def test_budget_reservation_context_renew(tmp_path):
    config = _enabled_config(tmp_path, short_limit="1.00", daily_limit="4.00")
    repo = MockCostRepository()
    gate = BudgetGate(config=config, ledger=repo, pricing=PricingCatalog.from_json(_pricing_json()))

    async with gate.reservation(
        endpoint="chat",
        model="chat-model",
        forecast_usage=NormalizedUsage(prompt_tokens=100, completion_tokens=50),
    ) as ctx:
        ctx.renew(
            model="chat-model",
            forecast_usage=NormalizedUsage(prompt_tokens=200, completion_tokens=100),
        )
        ctx.complete(NormalizedUsage(prompt_tokens=20, completion_tokens=40))

    events = repo.fetch_events()
    assert len(events) == 2
    assert events[0]["status"] == "released_replaced"
    assert events[1]["status"] == "finalized"


def test_pricing_from_json_rejects_unknown_endpoint_and_missing_dimensions():
    """Step 2 잠금: adapter 스펙 검증이 from_json에서 직접 동작한다."""
    bad_endpoint = json.dumps(
        {
            "source": "unit-test",
            "version": "2026-06-22",
            "currency": "USD",
            "models": {"m": {"teleport": {"input_per_million": "0.10"}}},
        }
    )
    with pytest.raises(CostConfigError, match="explicit pricing rates are required"):
        PricingCatalog.from_json(bad_endpoint)

    missing_dim = json.dumps(
        {
            "source": "unit-test",
            "version": "2026-06-22",
            "currency": "USD",
            "models": {"m": {"chat": {"input_per_million": "0.10"}}},
        }
    )
    with pytest.raises(CostConfigError, match="explicit pricing rates are required"):
        PricingCatalog.from_json(missing_dim)
