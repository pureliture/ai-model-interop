"""Wave 0 Spike B: Gemini custom Google-proxy URL and authentication rewrite behavior."""

import json

import httpx
import litellm

from test_wave0_spike_helpers import gemini_generate_content_payload, make_async_client, run_async

API_BASE = "https://google-proxy.test/google"
MODEL = "gemini/gemini-2.5-flash"


def test_gemini_custom_base_uses_generate_content_and_request_hook_rewrites_proxy_auth(monkeypatch):
    captured: list[tuple[httpx.Request, dict]] = []

    def forbidden_adc(*args, **kwargs):
        raise AssertionError("ADC/google.auth.default must not be called when an explicit api_key is supplied")

    monkeypatch.setattr("google.auth.default", forbidden_adc)

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append((request, json.loads(request.content.decode())))
            return httpx.Response(200, json=gemini_generate_content_payload())

        def rewrite_auth(request: httpx.Request) -> None:
            request.headers.pop("x-goog-api-key", None)
            request.headers["authorization"] = "Bearer test-jwt"
            request.headers["x-free-google-api"] = "true"

        client = make_async_client(responder, request_hook=rewrite_auth)
        try:
            result = await litellm.acompletion(
                model=MODEL,
                messages=[{"role": "user", "content": "hello"}],
                api_base=API_BASE,
                api_key="placeholder-google-key",
                client=client,
                num_retries=0,
            )
            assert result.choices[0].message.content == "ok"
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == f"{API_BASE}/models/gemini-2.5-flash:generateContent"
    assert "x-goog-api-key" not in request.headers
    assert request.headers.get("authorization") == "Bearer test-jwt"
    assert request.headers.get("x-free-google-api") == "true"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]


def test_gemini_default_auth_shape_leaks_google_api_key_header_without_rewrite():
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=gemini_generate_content_payload())

        client = make_async_client(responder)
        try:
            await litellm.acompletion(
                model=MODEL,
                messages=[{"role": "user", "content": "hello"}],
                api_base=API_BASE,
                api_key="placeholder-google-key",
                client=client,
                num_retries=0,
            )
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    assert captured[0].headers.get("x-goog-api-key") == "placeholder-google-key"
    assert "authorization" not in captured[0].headers
    assert "x-free-google-api" not in captured[0].headers
