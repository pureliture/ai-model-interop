"""Wave 1B: Google generateContent proxy auth hook evidence."""

from __future__ import annotations

import json

import httpx
import pytest

from openai_compatible_bridge.litellm_google import (
    JETBRAINS_GOOGLE_GENERATE_CONTENT_REGISTRATION,
    google_request_context,
    run_google_generate_content,
)
from test_wave0_spike_helpers import RecordingAccounting, gemini_generate_content_payload, run_async


class JetBrainsClient:
    base_url = "https://grazie.test"
    token = "jetbrains-test-token"
    auth_mode = None
    grazie_agent = None


@pytest.mark.parametrize(
    ("auth_mode", "expected_header", "excluded_header"),
    [
        (None, "authorization", "grazie-authenticate-jwt"),
        ("jwt", "grazie-authenticate-jwt", "authorization"),
    ],
)
def test_google_proxy_hook_rewrites_auth_and_uses_custom_generate_content_url(
    monkeypatch,
    auth_mode,
    expected_header,
    excluded_header,
):
    def forbidden_adc(*args, **kwargs):
        raise AssertionError("ADC/google.auth.default must not be called when an explicit proxy credential is supplied")

    monkeypatch.setattr("google.auth.default", forbidden_adc)
    accounting = RecordingAccounting()
    captured: list[tuple[httpx.Request, dict]] = []

    def responder(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(200, json=gemini_generate_content_payload())

    async def scenario():
        context = google_request_context(
            chat_client=JetBrainsClient(),
            resolved_config={"auth_mode": auth_mode} if auth_mode else {},
            provider_model="gemini-2.5-flash",
            accounting=accounting,
            transport=httpx.MockTransport(responder),
        )
        result = await run_google_generate_content(
            registration=JETBRAINS_GOOGLE_GENERATE_CONTENT_REGISTRATION,
            context=context,
            messages=[{"role": "user", "content": "hello"}],
            optional_params={"max_tokens": 32},
        )
        assert result.choices[0].message.content == "ok"

    run_async(scenario())

    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == (
        "https://grazie.test/v1beta1/projects/jetbrains-grazie/locations/global/"
        "publishers/google/models/gemini-2.5-flash:generateContent"
    )
    assert "x-goog-api-key" not in request.headers
    assert request.headers.get("x-free-google-api") == "true"
    if expected_header == "authorization":
        assert request.headers.get("authorization") == "Bearer jetbrains-test-token"
    else:
        assert request.headers.get("grazie-authenticate-jwt") == "jetbrains-test-token"
    assert excluded_header not in request.headers
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]
    assert len(accounting.records) == 1
    assert accounting.records[0].prompt_tokens == 9
    assert accounting.records[0].completion_tokens == 4
    assert accounting.records[0].total_tokens == 13
