"""Wave 0 tool/namespace/additional_tools contract gate."""

from __future__ import annotations

import json
from pathlib import Path

from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.litellm_responses import prepare_native_responses_request

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "artifacts" / "wave0" / "golden-corpus"


def _case(name: str) -> dict:
    return json.loads((CORPUS / "cases" / f"{name}.json").read_text())


def test_additional_tools_namespace_and_custom_tool_wire_baseline_is_preserved() -> None:
    case = _case("jetbrains-openai-responses-native-nonstream")
    prepared = prepare_native_responses_request(case["public_request"], state_cache=ConversationStateCache())

    assert prepared.wire_input == case["public_request"]["input"]
    assert prepared.extra_body["tools"] == case["public_request"]["tools"]
    assert prepared.wire_input[0]["type"] == "additional_tools"
    assert prepared.extra_body["tools"][0]["type"] == "namespace"
    assert prepared.extra_body["tools"][0]["tools"][0]["name"] == "spawn_agent"
    assert prepared.extra_body["tools"][1]["type"] == "custom"
    assert prepared.extra_body["tools"][1]["name"] == "apply_patch"

    output = case["upstream_response"]["body"]["output"]
    assert output[0]["namespace"] == "collaboration"
    assert output[1]["type"] == "custom_tool_call"
    assert "input" in output[1]
    assert "content" not in output[1]


def test_tool_contract_records_litellm_semantic_divergence_and_parity_cases() -> None:
    contract = json.loads((CORPUS / "cross-cutting" / "tool-namespace-contract.json").read_text())
    assert 'appends/deduplicates top-level tools' in contract["litellm_1_111_1"]["additional_tools"]
    assert '{namespace}__{tool}' in contract["litellm_1_111_1"]["namespace"]
    assert '{"content": <string>}' in contract["litellm_1_111_1"]["custom_tool"]
    assert '{"input": <string>}' in contract["bridge_baseline"]["custom_tool"]
    for required in (
        "additional_tools hoist",
        "tool_choice namespace",
        "collision",
        "streaming tool call reassembly",
        "previous_response_id/item_reference state",
    ):
        assert required in contract["required_parity_cases"]


def test_golden_cases_do_not_flatten_namespace_into_model_visible_name() -> None:
    case = _case("jetbrains-openai-responses-native-nonstream")
    upstream_text = json.dumps(case["expected_upstream_request"]["body"], sort_keys=True)
    response_text = json.dumps(case["upstream_response"]["body"], sort_keys=True)
    assert "__" not in upstream_text
    assert "__" not in response_text
    assert '"namespace"' in response_text
