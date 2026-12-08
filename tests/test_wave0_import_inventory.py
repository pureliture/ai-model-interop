"""Wave 0 import inventory artifact gate."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "wave0"


def test_import_inventory_artifacts_exist_and_are_machine_readable() -> None:
    inventory = json.loads((ART / "import-inventory.json").read_text())
    assert inventory["schema"] == "wave0-import-inventory/v1"
    assert inventory["base_commit"] == "cca0109d74a5386bb857da65a2633f1667af4676"
    assert inventory["rows"]

    with (ART / "import-inventory.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(inventory["rows"])
    assert {
        "legacy_module",
        "exported_or_used_symbol",
        "importer",
        "importer_line",
        "importer_kind",
        "disposition",
        "replacement_artifact",
        "owner_wave",
        "flush_blocker",
    } <= set(rows[0])

    markdown = (ART / "import-inventory.md").read_text()
    assert "62개" in markdown and "65개" in markdown


def test_seed_dependencies_and_parity_mapping_are_represented() -> None:
    inventory = json.loads((ART / "import-inventory.json").read_text())
    rows = inventory["rows"]

    def has(importer: str, module: str, symbol: str) -> bool:
        return any(
            row["importer"] == importer
            and row["legacy_module"] == module
            and row["exported_or_used_symbol"] == symbol
            for row in rows
        )

    assert has("openai_compatible_bridge/litellm_responses.py", "openai_compatible_bridge.responses_ingress", "ResponsesBadRequest")
    assert has("openai_compatible_bridge/litellm_responses.py", "openai_compatible_bridge.responses_ingress", "_parse_responses_format")
    assert has("openai_compatible_bridge/litellm_responses.py", "openai_compatible_bridge.core.transforms", "STANDARD_REASONING_EFFORTS")
    assert has("openai_compatible_bridge/main.py", "openai_compatible_bridge.anthropic_ingress", "AnthropicStreamState")
    assert has("openai_compatible_bridge/main.py", "openai_compatible_bridge.responses_ingress", "ResponsesStreamState")
    assert has("openai_compatible_bridge/main.py", "openai_compatible_bridge.core.metered_http", "MeteredHTTPClient")

    parity = {row["delete_candidate"]: row for row in inventory["parity_mapping"]}
    assert set(parity) == {
        "tests/test_tool_bindings.py",
        "tests/test_responses_namespaces.py",
        "tests/test_responses_ingress.py",
        "tests/test_anthropic_ingress.py",
    }
    for row in parity.values():
        assert (ROOT / row["replacement"]).exists(), row["replacement"]


def test_refactor_and_acceptance_gap_classification_is_present() -> None:
    inventory = json.loads((ART / "import-inventory.json").read_text())
    refactor = {row["test_module"] for row in inventory["test_dispositions"] if row["current_classification"] == "refactor_required"}
    assert "tests/test_responses_namespace_route.py" in refactor
    assert "tests/test_pr72_data_integrity.py" in refactor
    assert "tests/test_metered_http.py" in refactor

    gaps = {row["item"] for row in inventory["acceptance_gaps"]}
    assert "JETBRAINS_AI_IMAGE_MODELS" in gaps
    assert "JetBrains cost classification default" in gaps
    assert "streaming cancellation/resource cleanup matrix" in gaps
    assert "error contract parity matrix" in gaps

    counts = inventory["counts"]
    assert counts["total_rows"] == len(inventory["rows"])
    assert counts["production_rows"] > 0
    assert counts["test_rows"] > 0
    assert counts["docs_rows"] > 0
    assert counts["flush_blocker_rows"] > 0
