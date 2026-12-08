"""Replacement wire-contract test for Anthropic Messages ingress/provider shape."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "artifacts" / "wave0" / "golden-corpus"


def _anthropic_cases() -> list[dict]:
    return [
        json.loads(path.read_text())
        for path in sorted((CORPUS / "cases").glob("*.json"))
        if json.loads(path.read_text())["transport_target"] == "anthropic_messages"
    ]


def test_jetbrains_and_foundry_anthropic_transport_cases_are_recorded() -> None:
    cases = _anthropic_cases()
    assert {case["provider"] for case in cases} == {"jetbrains", "foundry"}
    for case in cases:
        body = case["expected_upstream_request"]["body"]
        assert body["messages"]
        assert isinstance(body["max_tokens"], int)
        assert body["stream"] is False
        assert case["expected_upstream_request"]["headers"]["anthropic-version"] == "2023-06-01"
        response = case["upstream_response"]["body"]
        assert response["type"] == "message"
        assert response["usage"]["input_tokens"] >= 0
        assert response["usage"]["output_tokens"] >= 0


def test_anthropic_error_and_usage_contracts_are_explicit() -> None:
    for case in _anthropic_cases():
        assert case["error_contract"]["upstream_example"]["type"]
        assert case["error_contract"]["pre_stream"]
        assert case["usage_event"]["upstream"].startswith("message_start")
        assert case["cancellation_behavior"]["resource_cleanup"]


def test_jetbrains_anthropic_thinking_policy_is_in_wire_baseline() -> None:
    case = json.loads((CORPUS / "cases" / "jetbrains-anthropic-messages.json").read_text())
    body = case["expected_upstream_request"]["body"]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "high"}
