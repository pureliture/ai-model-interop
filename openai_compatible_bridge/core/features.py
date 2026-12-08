"""Runtime feature switches for protocol behavior that can be disabled without a rebuild."""

from __future__ import annotations

import os


def reasoning_replay_enabled() -> bool:
    """Capture/emit/replay opaque reasoning items unless explicitly disabled."""
    raw = os.getenv("BRIDGE_REASONING_REPLAY", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def litellm_codex_jetbrains_enabled() -> bool:
    """Delegate JetBrains OpenAI Responses traffic to LiteLLM native passthrough."""
    raw = os.getenv("LITELLM_CODEX_JETBRAINS", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def litellm_native_responses_enabled() -> bool:
    """Enable LiteLLM native Responses passthrough, with the legacy flag as fallback."""
    raw = os.getenv("LITELLM_NATIVE_RESPONSES")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return litellm_codex_jetbrains_enabled()


def litellm_native_messages_enabled() -> bool:
    """Delegate direct Anthropic Messages traffic to LiteLLM native passthrough."""
    raw = os.getenv("LITELLM_NATIVE_MESSAGES", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}
