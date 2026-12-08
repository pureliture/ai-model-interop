"""Wave 0 golden wire-contract corpus structural gate.

The corpus is mock/fixture-only evidence for the LiteLLM migration. These tests
assert that the corpus is complete enough to be a migration gate; they do not
contact any live upstream.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "artifacts" / "wave0" / "golden-corpus"


def _load(relative: str):
    return json.loads((CORPUS / relative).read_text())


def _cases() -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted((CORPUS / "cases").glob("*.json"))]


def test_manifest_and_matrix_cover_required_provider_transport_matrix() -> None:
    manifest = _load("manifest.json")
    matrix = _load("matrix.json")
    cases = _cases()

    assert manifest["case_count"] == len(cases) == matrix["case_count"] == 17
    by_provider: dict[str, set[str]] = {}
    for case in cases:
        by_provider.setdefault(case["provider"], set()).add(case["transport_target"])

    for provider, targets in matrix["required_provider_transport_coverage"].items():
        if provider == "xai_transport":
            assert any(case["transport_target"] == "xai_responses" for case in cases)
            continue
        assert by_provider[provider] == set(targets)

    assert {entry["case_id"] for entry in matrix["cases"]} == {case["case_id"] for case in cases}
    assert any(case["stream"] for case in cases)


def test_every_case_has_complete_wire_error_usage_and_cancellation_contract() -> None:
    required_case_keys = {
        "schema",
        "case_id",
        "endpoint",
        "provider",
        "transport_target",
        "litellm_provider",
        "baseline",
        "public_request",
        "expected_upstream_request",
        "upstream_response",
        "error_contract",
        "usage_event",
        "cancellation_behavior",
        "evidence",
        "parity_status",
    }
    for case in _cases():
        assert required_case_keys <= case.keys(), case["case_id"]
        upstream = case["expected_upstream_request"]
        assert upstream["method"] == "POST"
        assert "url_path" in upstream or "url_template" in upstream
        assert isinstance(upstream["headers"], dict) and upstream["headers"]
        assert isinstance(upstream["body"], dict)

        error = case["error_contract"]
        example = error["upstream_example"]
        assert isinstance(example["status"], int)
        assert example["type"]
        assert example["code"]
        assert "param" in example
        assert "redact" in error["redaction"]
        assert error["pre_stream"]
        assert error["mid_stream"]

        usage = case["usage_event"]
        assert usage["upstream"] and usage["bridge_event"]
        cancel = case["cancellation_behavior"]
        assert {
            "client_disconnect",
            "upstream_cancel",
            "terminal_missing",
            "resource_cleanup",
        } <= cancel.keys()
        assert case["evidence"], case["case_id"]


def test_streaming_golden_case_records_explicit_event_order_and_usage() -> None:
    case = json.loads((CORPUS / "cases" / "jetbrains-openai-responses-native-stream.json").read_text())
    events = case["upstream_response"]["event_sequence"]
    assert events[0]["event"] == "response.created"
    assert events[-1]["event"] == "response.completed"
    names = [event["event"] for event in events]
    assert names.index("response.output_item.added") < names.index("response.completed")
    assert names.count("response.function_call_arguments.delta") >= 2
    terminal = events[-1]["data"]["response"]
    assert terminal["usage"]["input_tokens"] > 0
    assert terminal["usage"]["output_tokens"] > 0
    assert case["upstream_response"]["wire_contract"] == "upstream SSE bytes pass through byte-for-byte; observer reads a copy only"


def test_cross_cutting_image_tool_and_streaming_policies_are_pinned() -> None:
    image = _load("cross-cutting/image-policy.json")
    assert image["limits"]["max_images"] == 8
    assert image["limits"]["max_image_bytes"] == 10 * 1024 * 1024
    assert image["limits"]["max_total_bytes"] == 20 * 1024 * 1024
    assert "base64 data URL only" in image["accept"]
    for rejected in ["remote http/https URL (SSRF)", "file_id", "detail"]:
        assert rejected in image["reject"]
    assert image["jetbrains_image_models"]["env"] == "JETBRAINS_AI_IMAGE_MODELS"
    assert "missing" in image["jetbrains_image_models"]["current_gap"]

    tools = _load("cross-cutting/tool-namespace-contract.json")
    assert "additional_tools" in tools["bridge_baseline"]
    assert tools["litellm_1_111_1"]["custom_tool"].find('{"content"') >= 0
    assert "custom tool call" in tools["required_parity_cases"]
    assert "previous_response_id/item_reference state" in tools["required_parity_cases"]

    streaming = _load("cross-cutting/streaming-cancellation.json")
    assert any("byte" in invariant.lower() for invariant in streaming["required_sequence_invariants"])
    assert "per-request handler close" in streaming["resource_cleanup"]


def test_corpus_contains_no_secret_material_or_live_upstream_evidence() -> None:
    blob = "\n".join(path.read_text() for path in CORPUS.rglob("*.json"))
    forbidden_patterns = [
        r"eyJ[A-Za-z0-9_-]{20,}",  # JWT-shaped payload
        r"ya29\.[A-Za-z0-9_-]+",  # Google access token prefix
        r"sk-[A-Za-z0-9]{20,}",
        r"xox[baprs]-[A-Za-z0-9-]+",
        r"-----BEGIN (?:RSA |EC |)PRIVATE KEY-----",
    ]
    for pattern in forbidden_patterns:
        assert not re.search(pattern, blob), pattern
    assert "live upstream smoke evidence is explicitly out of scope" in blob
