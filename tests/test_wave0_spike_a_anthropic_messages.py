"""Wave 0 Spike A: direct Anthropic Messages passthrough behavior in LiteLLM 1.111.1."""

import json

import httpx
import litellm

from test_wave0_spike_helpers import (
    anthropic_message_payload,
    anthropic_sse_payload,
    make_async_client,
    run_async,
)

API_BASE = "https://grazie-proxy.test/anthropic"
MODEL = "anthropic/claude-sonnet-4-7-20260101"
UNREGISTERED_MODEL = "anthropic/claude-jetbrains-custom-sonnet"


def _messages_call(**overrides):
    kwargs = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 32000,
        "api_key": "placeholder-api-key",
        "api_base": API_BASE,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "xhigh"},
        "num_retries": 0,
    }
    kwargs.update(overrides)
    return litellm.anthropic_messages(**kwargs)


def test_nonstream_messages_custom_client_can_rewrite_auth_and_preserves_adaptive_thinking():
    captured: list[tuple[httpx.Request, dict]] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append((request, json.loads(request.content.decode())))
            return httpx.Response(200, json=anthropic_message_payload())

        def rewrite_auth(request: httpx.Request) -> None:
            request.headers.pop("x-api-key", None)
            request.headers["authorization"] = "Bearer test-jwt"

        client = make_async_client(responder, request_hook=rewrite_auth)
        try:
            result = await _messages_call(client=client, stream=False)
            assert result["usage"]["input_tokens"] == 11
            assert result["usage"]["output_tokens"] == 7
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == f"{API_BASE}/v1/messages"
    assert request.headers.get("authorization") == "Bearer test-jwt"
    assert "x-api-key" not in request.headers
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "xhigh"}


def test_builtin_bearer_flag_is_not_honored_on_native_messages_route():
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=anthropic_message_payload())

        client = make_async_client(responder)
        try:
            await _messages_call(client=client, stream=False, use_bearer_for_custom_base=True)
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    assert captured[0].headers.get("x-api-key") == "placeholder-api-key"
    assert "authorization" not in captured[0].headers


def test_unregistered_custom_model_name_drops_adaptive_thinking_fields():
    captured: list[dict] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode()))
            return httpx.Response(200, json=anthropic_message_payload())

        client = make_async_client(responder)
        try:
            await _messages_call(model=UNREGISTERED_MODEL, client=client, stream=False)
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    assert "thinking" not in captured[0]
    assert "output_config" not in captured[0]


def test_streaming_messages_public_route_reaches_transport_with_declared_optional_dependencies():
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, content=anthropic_sse_payload(), headers={"content-type": "text/event-stream"})

        client = make_async_client(responder)
        stream = None
        try:
            stream = await _messages_call(client=client, stream=True)
            chunks = [chunk async for chunk in stream]
            assert b"event: message_start" in b"".join(chunks)
            assert b"event: message_delta" in b"".join(chunks)
        finally:
            if stream is not None:
                await stream.aclose()
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    assert str(captured[0].url) == f"{API_BASE}/v1/messages"
