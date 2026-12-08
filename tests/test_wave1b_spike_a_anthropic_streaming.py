"""Wave 1B: Anthropic native streaming dependency, registration, and usage evidence."""

from __future__ import annotations

import asyncio
import json

import httpx
import litellm
import pytest

from openai_compatible_bridge.litellm_anthropic import (
    JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION,
    anthropic_request_context,
    ensure_anthropic_adaptive_model_registered,
    iter_anthropic_messages_sse,
)
from test_wave0_spike_helpers import (
    ChunkedSseStream,
    RecordingAccounting,
    anthropic_message_payload,
    anthropic_sse_payload,
    make_async_client,
    run_async,
)

API_BASE = "https://grazie-proxy.test/anthropic"


class JetBrainsClient:
    base_url = "https://grazie.test"
    token = "jetbrains-test-token"
    auth_mode = None
    grazie_agent = None


def _stream_context(
    *,
    provider_model: str,
    accounting: RecordingAccounting,
    transport: httpx.AsyncBaseTransport,
    auth_mode: str | None = None,
):
    return anthropic_request_context(
        chat_client=JetBrainsClient(),
        resolved_config={"auth_mode": auth_mode} if auth_mode else {},
        provider_model=provider_model,
        accounting=accounting,
        stream=True,
        transport=transport,
    )


def test_optional_dependency_closure_allows_public_streaming_route_to_reach_transport():
    import importlib.util

    assert importlib.util.find_spec("orjson") is not None
    assert importlib.util.find_spec("backoff") is not None
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, content=anthropic_sse_payload(), headers={"content-type": "text/event-stream"})

        client = make_async_client(responder)
        stream = None
        try:
            stream = await litellm.anthropic_messages(
                model="anthropic/claude-sonnet-4-6",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=32,
                api_key="placeholder-api-key",
                api_base=API_BASE,
                client=client,
                stream=True,
                num_retries=0,
            )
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


def test_capability_registration_turns_adaptive_thinking_from_drop_to_passthrough():
    model = "claude-wave1b-custom-sonnet"
    key = f"anthropic/{model}"
    litellm.model_cost.pop(key, None)
    captured_before: list[dict] = []
    captured_after: list[dict] = []

    async def call(captured: list[dict]):
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode()))
            return httpx.Response(200, json=anthropic_message_payload(model=model))

        client = make_async_client(responder)
        try:
            await litellm.anthropic_messages(
                model=f"anthropic/{model}",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=32000,
                api_key="placeholder-api-key",
                api_base=API_BASE,
                thinking={"type": "adaptive"},
                output_config={"effort": "xhigh"},
                client=client,
                stream=False,
                num_retries=0,
            )
        finally:
            await client.close()

    try:
        run_async(call(captured_before))
        assert "thinking" not in captured_before[0]
        assert "output_config" not in captured_before[0]

        assert ensure_anthropic_adaptive_model_registered(model) is True
        assert ensure_anthropic_adaptive_model_registered(model) is False
        run_async(call(captured_after))
        assert captured_after[0]["model"] == model
        assert captured_after[0]["thinking"] == {"type": "adaptive"}
        assert captured_after[0]["output_config"] == {"effort": "xhigh"}
    finally:
        litellm.model_cost.pop(key, None)


def test_native_messages_stream_is_byte_exact_and_collects_message_start_delta_usage():
    payload = anthropic_sse_payload()
    split = len(payload) // 2
    byte_stream = ChunkedSseStream([payload[:split], payload[split:]])
    accounting = RecordingAccounting()
    captured: list[tuple[httpx.Request, dict]] = []

    def responder(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=byte_stream,
            request=request,
        )

    async def scenario():
        context = _stream_context(
            provider_model="claude-wave1b-stream-sonnet",
            accounting=accounting,
            transport=httpx.MockTransport(responder),
        )
        chunks = []
        async for chunk in iter_anthropic_messages_sse(
            registration=JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION,
            context=context,
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=32000,
            optional_params={"thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"}},
        ):
            chunks.append(chunk)
        return b"".join(chunks)

    assert run_async(scenario()) == payload
    assert byte_stream.closed is True
    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == "https://grazie.test/v1/messages"
    assert request.headers.get("authorization") == "Bearer jetbrains-test-token"
    assert "x-api-key" not in request.headers
    assert body["model"] == "claude-wave1b-stream-sonnet"
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "xhigh"}
    assert len(accounting.records) == 1
    assert accounting.records[0].prompt_tokens == 11
    assert accounting.records[0].completion_tokens == 7
    assert accounting.records[0].total_tokens == 18


def test_native_messages_stream_uses_grazie_jwt_header_without_anthropic_key_leak():
    payload = anthropic_sse_payload()
    accounting = RecordingAccounting()
    captured: list[httpx.Request] = []

    def responder(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    async def scenario():
        context = _stream_context(
            provider_model="claude-wave1b-jwt-sonnet",
            accounting=accounting,
            transport=httpx.MockTransport(responder),
            auth_mode="jwt",
        )
        async for _chunk in iter_anthropic_messages_sse(
            registration=JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION,
            context=context,
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=32000,
        ):
            pass

    run_async(scenario())

    assert len(captured) == 1
    assert captured[0].headers.get("grazie-authenticate-jwt") == "jetbrains-test-token"
    assert "authorization" not in captured[0].headers
    assert "x-api-key" not in captured[0].headers


def test_native_messages_stream_cancellation_records_no_usage_and_closes_upstream():
    first, _rest = anthropic_sse_payload().split(b"event: content_block_start", 1)
    byte_stream = ChunkedSseStream([first], hang_after_first=True)
    accounting = RecordingAccounting()

    def responder(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=byte_stream,
            request=request,
        )

    async def scenario():
        context = _stream_context(
            provider_model="claude-wave1b-cancel-sonnet",
            accounting=accounting,
            transport=httpx.MockTransport(responder),
        )

        async def consume():
            async for _chunk in iter_anthropic_messages_sse(
                registration=JETBRAINS_ANTHROPIC_MESSAGES_REGISTRATION,
                context=context,
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=32000,
            ):
                pass

        task = asyncio.create_task(consume())
        await byte_stream.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run_async(scenario())

    assert accounting.records == [None]
    assert byte_stream.closed is True
