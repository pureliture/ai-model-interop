"""Replacement wire-contract test for historical Responses namespace routing."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "artifacts" / "wave0" / "golden-corpus"


def test_namespace_cases_are_present_in_golden_corpus() -> None:
    case = json.loads((CORPUS / "cases" / "jetbrains-openai-responses-native-nonstream.json").read_text())
    input_items = case["public_request"]["input"]
    assert input_items[0]["type"] == "additional_tools"
    namespace = input_items[0]["tools"][0]
    assert namespace["type"] == "namespace"
    assert namespace["name"] == "collaboration"
    assert namespace["tools"][0]["name"] == "spawn_agent"

    upstream = case["expected_upstream_request"]["body"]
    assert upstream["input"] == input_items
    assert upstream["tools"][0]["type"] == "namespace"
    assert upstream["tools"][0]["name"] == "collaboration"


def test_namespace_identity_is_restored_on_response_wire_shape() -> None:
    case = json.loads((CORPUS / "cases" / "jetbrains-openai-responses-native-nonstream.json").read_text())
    function_call = case["upstream_response"]["body"]["output"][0]
    assert function_call["type"] == "function_call"
    assert function_call["namespace"] == "collaboration"
    assert function_call["name"] == "spawn_agent"
    assert function_call["arguments"] == '{"task":"inspect"}'


def test_required_namespace_parity_dimensions_are_enumerated() -> None:
    contract = json.loads((CORPUS / "cross-cutting" / "tool-namespace-contract.json").read_text())
    required = set(contract["required_parity_cases"])
    assert {
        "namespace tool",
        "ambiguous name",
        "same bare name across namespaces",
        "default/non-default namespace",
    } <= required
