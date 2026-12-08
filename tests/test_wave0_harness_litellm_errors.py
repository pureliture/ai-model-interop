from __future__ import annotations

import httpx

from openai_compatible_bridge.core.litellm_errors import (
    map_litellm_error,
    redact_token,
    redact_tokens,
)
from openai_compatible_bridge.providers.vertex import VertexAPIError


class _Handler:
    admission_error = None

    def __init__(self, response: httpx.Response | None) -> None:
        self.last_response = response


def test_redact_token_masks_secret_without_changing_empty_token_behavior() -> None:
    assert redact_token("token-secret appears here", "token-secret") == "[redacted] appears here"
    assert redact_token("unchanged", "") == "unchanged"
    assert redact_token(None, "token-secret") is None
    assert redact_tokens(
        {"outer": ["token-secret", {"nested": "prefix-token-secret"}]},
        ("token-secret",),
    ) == {"outer": ["[redacted]", {"nested": "prefix-[redacted]"}]}


def test_map_litellm_error_uses_wire_response_and_redacts_provider_token() -> None:
    request = httpx.Request("POST", "https://grazie.test/v1/responses")
    response = httpx.Response(
        400,
        json={"error": {"message": "bad token-secret", "code": "token-secret-code"}},
        request=request,
    )

    mapped = map_litellm_error(
        RuntimeError("transport wrapper"),
        provider="jetbrains",
        token="token-secret",
        handler=_Handler(response),
        error_factory=VertexAPIError,
        provider_label="JetBrains",
    )

    assert isinstance(mapped, VertexAPIError)
    assert mapped.status_code == 400
    assert mapped.message == "bad [redacted]"
    assert mapped.code == "[redacted]-code"


def test_map_litellm_error_preserves_malformed_error_response_contract() -> None:
    request = httpx.Request("POST", "https://grazie.test/v1/responses")
    response = httpx.Response(400, json={"error": None}, request=request)

    mapped = map_litellm_error(
        RuntimeError("transport wrapper"),
        provider="jetbrains",
        token="token-secret",
        handler=_Handler(response),
        error_factory=VertexAPIError,
        provider_label="JetBrains",
    )

    assert isinstance(mapped, VertexAPIError)
    assert mapped.status_code == 400
    assert mapped.message == "JetBrains returned a malformed error response."
    assert mapped.code == "400"
