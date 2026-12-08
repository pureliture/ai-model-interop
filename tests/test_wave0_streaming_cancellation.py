"""Wave 0 streaming/cancellation evidence gate."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "artifacts" / "wave0" / "golden-corpus"


def test_streaming_cancellation_matrix_is_explicit() -> None:
    contract = json.loads((CORPUS / "cross-cutting" / "streaming-cancellation.json").read_text())
    matrix = contract["cancellation_matrix"]
    assert "close the upstream response/stream" in matrix["client_disconnect"]
    assert "never synthesized as completed" in matrix["terminal_missing"]
    assert "closed exactly once" in matrix["resource_cleanup"]
    assert "LiteLLM stream aclose when present" in contract["resource_cleanup"]
    assert any("usage" in invariant for invariant in contract["required_sequence_invariants"])


def test_all_golden_cases_include_terminal_and_cleanup_behavior() -> None:
    for path in sorted((CORPUS / "cases").glob("*.json")):
        case = json.loads(path.read_text())
        behavior = case["cancellation_behavior"]
        assert behavior["terminal_missing"]
        assert behavior["resource_cleanup"]
        assert "usage" in case["usage_event"]["bridge_event"] or case["provider"] == "vertex"
