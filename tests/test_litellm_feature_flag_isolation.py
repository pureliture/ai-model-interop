"""Ambient migration flag isolation regression coverage."""
from __future__ import annotations

import os


def test_litellm_migration_flags_start_unset_in_each_test() -> None:
    for name in (
        "LITELLM_NATIVE_RESPONSES",
        "LITELLM_NATIVE_MESSAGES",
        "LITELLM_CODEX_JETBRAINS",
        "LITELLM_CHAT_PROVIDERS",
        "LITELLM_BRIDGE_RESPONSES",
        "LITELLM_BRIDGE_MESSAGES",
    ):
        assert name not in os.environ, f"ambient {name} leaked into test environment"
