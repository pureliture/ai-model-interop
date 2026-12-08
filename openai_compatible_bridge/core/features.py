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


def litellm_bridge_responses_enabled() -> bool:
    """Delegate non-native Responses ingress traffic to the LiteLLM chat bridge."""
    raw = os.getenv("LITELLM_BRIDGE_RESPONSES", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def litellm_bridge_messages_enabled() -> bool:
    """Delegate non-Anthropic Messages ingress traffic to the LiteLLM chat bridge."""
    raw = os.getenv("LITELLM_BRIDGE_MESSAGES", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


_CHAT_PROVIDER_ALIASES = {
    "openai_compat": "openai_compatible",
    "openai_compatible": "openai_compatible",
    "ollama": "ollama",
    "vertex": "vertex",
    "jetbrains": "jetbrains",
    "foundry": "foundry",
}
_IMPLEMENTED_LITELLM_CHAT_PROVIDERS = frozenset({"openai_compatible", "ollama", "vertex", "jetbrains", "foundry"})
_ALL_LITELLM_CHAT_PROVIDERS = frozenset({"openai_compatible", "ollama", "vertex", "jetbrains"})
_FLAG_FALSE_VALUES = {"0", "false", "no", "off"}


def litellm_chat_providers() -> frozenset[str]:
    """Return canonical chat providers enabled for LiteLLM native dispatch.

    `all` expands only to providers approved for broad enablement. Unknown,
    not-yet-implemented, or explicit-opt-in-only CSV entries never change their
    legacy route unless named directly.
    """
    raw = os.getenv("LITELLM_CHAT_PROVIDERS", "").strip().lower()
    if not raw or raw in _FLAG_FALSE_VALUES:
        return frozenset()
    tokens = {token.strip() for token in raw.split(",") if token.strip()}
    explicit = frozenset(
        canonical
        for token in tokens
        if (canonical := _CHAT_PROVIDER_ALIASES.get(token)) in _IMPLEMENTED_LITELLM_CHAT_PROVIDERS
    )
    if "all" in tokens:
        return _ALL_LITELLM_CHAT_PROVIDERS | ({"foundry"} if "foundry" in explicit else frozenset())
    return explicit


def litellm_chat_provider_enabled(provider: str) -> bool:
    canonical = _CHAT_PROVIDER_ALIASES.get(provider.strip().lower(), provider.strip().lower())
    return canonical in litellm_chat_providers()
