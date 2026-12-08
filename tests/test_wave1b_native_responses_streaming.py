"""Wave 1B: native Responses streaming registration, observer, usage, and cancellation evidence."""

from __future__ import annotations

import asyncio
import json

import httpx
import litellm
import pytest

import openai_compatible_bridge.litellm_responses as native_responses_module
from openai_compatible_bridge.core.conversation_state import ConversationStateCache
from openai_compatible_bridge.litellm_responses import (
    JETBRAINS_OPENAI_RESPONSES_REGISTRATION,
    iter_native_responses_sse,
    prepare_native_responses_request,
)
from test_wave0_spike_helpers import (
    ChunkedSseStream,
    RecordingAccounting,
    responses_payload,
    run_async,
    sse_bytes,
)


class JetBrainsClient:
    base_url = "https://grazie.test"
    token = "jetbrains-test-token"
    auth_mode = None
    grazie_agent = None


def _prepared(*, stream: bool = True):
    cache = ConversationStateCache()
    return cache, prepare_native_responses_request(
        {"model": "jetbrains:gpt-6.1-terra", "input": "hello", "stream": stream},
        state_cache=cache,
    )


def _responses_events() -> list[bytes]:
    terminal = responses_payload(model="gpt-6.1-terra")
    created = {**terminal, "status": "in_progress", "output": []}
    return [
        sse_bytes("response.created", {"sequence_number": 1, "response": created}),
        sse_bytes("response.completed", {"sequence_number": 2, "response": terminal}),
    ]


def test_streaming_route_self_registers_model_and_uses_raw_observer_for_byte_exact_usage(monkeypatch):
    key = JETBRAINS_OPENAI_RESPONSES_REGISTRATION.model_cost_key
    litellm.model_cost.pop(key, None)
    events = _responses_events()
    byte_stream = ChunkedSseStream(events)
    accounting = RecordingAccounting()
    captured: list[tuple[httpx.Request, dict]] = []
    observed_instances = []
    real_observed = native_responses_module._ObservedStreamingResponse

    class SpyObserved(real_observed):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            observed_instances.append(self)

    monkeypatch.setattr(native_responses_module, "_ObservedStreamingResponse", SpyObserved)

    def responder(request: httpx.Request) -> httpx.Response:
        captured.append((request, json.loads(request.content.decode())))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=byte_stream,
            request=request,
        )

    async def scenario():
        cache, prepared = _prepared(stream=True)
        chunks = []
        async for chunk in iter_native_responses_sse(
            prepared=prepared,
            chat_client=JetBrainsClient(),
            resolved_config={},
            provider_model="gpt-6.1-terra",
            accounting=accounting,
            state_cache=cache,
            _transport=httpx.MockTransport(responder),
        ):
            chunks.append(chunk)
        return b"".join(chunks)

    assert run_async(scenario()) == b"".join(events)
    assert key in litellm.model_cost
    assert len(observed_instances) == 1
    assert observed_instances[0].terminal_response is not None
    assert byte_stream.closed is True
    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == "https://grazie.test/v1/responses"
    assert request.headers.get("authorization") == "Bearer jetbrains-test-token"
    assert body["model"] == "gpt-6.1-terra"
    assert body["stream"] is True
    assert len(accounting.records) == 1
    assert accounting.records[0].prompt_tokens == 3
    assert accounting.records[0].completion_tokens == 2
    assert accounting.records[0].total_tokens == 5


def test_streaming_route_cancellation_records_no_usage_and_closes_upstream():
    first = _responses_events()[0]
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
        cache, prepared = _prepared(stream=True)

        async def consume():
            async for _chunk in iter_native_responses_sse(
                prepared=prepared,
                chat_client=JetBrainsClient(),
                resolved_config={},
                provider_model="gpt-6.1-terra",
                accounting=accounting,
                state_cache=cache,
                _transport=httpx.MockTransport(responder),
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
