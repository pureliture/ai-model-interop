"""Offline contract for non-blocking cost-ledger lock admission."""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from openai_compatible_bridge.core.cost_tracking import CostSubsystemUnhealthy
from openai_compatible_bridge.core.postgres_cost_repository import (
    ADVISORY_LOCK_KEY,
    PostgresCostRepository,
)


@contextmanager
def _connection_with_lock_result(result: bool, calls: list[tuple[str, tuple]]):
    class Conn:
        def execute(self, sql, params):
            calls.append((sql, params))
            return Mock(fetchone=Mock(return_value={params[0]: result}))

    yield Conn()


def test_transaction_uses_try_lock_and_fails_closed(monkeypatch):
    repo = PostgresCostRepository("unused")
    calls: list[tuple[str, tuple]] = []
    monkeypatch.setattr(
        repo,
        "_connection",
        lambda: _connection_with_lock_result(False, calls),
    )
    monkeypatch.setattr(repo, "_verify_schema_cached", lambda conn: None)

    with pytest.raises(CostSubsystemUnhealthy, match="비용 저장소가 사용 중"):
        with repo.transaction():
            pass

    assert calls
    assert all(sql == "SELECT pg_try_advisory_xact_lock(%s)" for sql, _ in calls)
    assert all(params == (ADVISORY_LOCK_KEY,) for _, params in calls)


def test_transaction_retries_try_lock_without_queueing(monkeypatch):
    repo = PostgresCostRepository("unused")
    calls: list[tuple[str, tuple]] = []
    results = iter([False, True])

    class Conn:
        def execute(self, sql, params):
            calls.append((sql, params))
            return Mock(fetchone=Mock(return_value={params[0]: next(results)}))

    @contextmanager
    def connection():
        yield Conn()

    sleeps: list[float] = []
    monkeypatch.setattr(repo, "_connection", connection)
    monkeypatch.setattr(repo, "_verify_schema_cached", lambda conn: None)
    monkeypatch.setattr(
        "openai_compatible_bridge.core.postgres_cost_repository.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )

    with repo.transaction():
        pass

    assert len(calls) == 2
    assert all(sql == "SELECT pg_try_advisory_xact_lock(%s)" for sql, _ in calls)
    assert sleeps and all(0 < value <= 0.01 for value in sleeps)


def test_transaction_permits_work_when_try_lock_succeeds(monkeypatch):
    repo = PostgresCostRepository("unused")
    calls: list[tuple[str, tuple]] = []
    monkeypatch.setattr(
        repo,
        "_connection",
        lambda: _connection_with_lock_result(True, calls),
    )
    monkeypatch.setattr(repo, "_verify_schema_cached", lambda conn: None)

    with repo.transaction():
        pass

    assert calls == [("SELECT pg_try_advisory_xact_lock(%s)", (ADVISORY_LOCK_KEY,))]
