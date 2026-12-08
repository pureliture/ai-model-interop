"""Wave 0 Spike D: streaming cancellation, terminal usage, and cleanup evidence."""

import asyncio

import httpx

from openai_compatible_bridge.core.litellm_http import _ObservedStreamingResponse
from test_wave0_spike_helpers import responses_payload, run_async, sse_bytes


class ProbeByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], *, hang_after_first: bool = False) -> None:
        self.chunks = chunks
        self.hang_after_first = hang_after_first
        self.closed = False
        self.started = asyncio.Event()

    async def __aiter__(self):
        try:
            for index, chunk in enumerate(self.chunks):
                self.started.set()
                yield chunk
                if self.hang_after_first and index == 0:
                    await asyncio.Event().wait()
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        self.closed = True


def _response(stream: ProbeByteStream) -> httpx.Response:
    request = httpx.Request("POST", "https://responses-proxy.test/v1/responses")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream, request=request)


def _observed(response: httpx.Response, recorded: list) -> _ObservedStreamingResponse:
    return _ObservedStreamingResponse(response, recorded.append, endpoint="chat", provider="jetbrains")


def _terminal_event(*, include_usage: bool = True, status: str = "completed") -> bytes:
    terminal = responses_payload()
    if not include_usage:
        terminal.pop("usage")
    terminal["status"] = status
    return sse_bytes("response.completed" if status == "completed" else "response.incomplete", {"sequence_number": 2, "response": terminal})


def test_full_stream_passes_bytes_unchanged_extracts_terminal_and_records_usage_once():
    chunks = [
        sse_bytes("response.created", {"sequence_number": 1, "response": {**responses_payload(), "status": "in_progress"}}),
        _terminal_event(),
    ]
    stream = ProbeByteStream(chunks)
    recorded = []
    observed = _observed(_response(stream), recorded)

    async def scenario():
        passed = b""
        async for chunk in observed.aiter_bytes():
            passed += chunk
        await observed.aclose()
        return passed

    passed = run_async(scenario())

    assert passed == b"".join(chunks)
    assert observed.terminal_response is not None
    assert len(recorded) == 1
    assert recorded[0].prompt_tokens == 3
    assert recorded[0].completion_tokens == 2
    assert recorded[0].total_tokens == 5
    assert stream.closed is True


def test_client_disconnect_marks_stream_failed_records_no_usage_and_closes_upstream():
    chunks = [
        sse_bytes("response.created", {"sequence_number": 1, "response": {**responses_payload(), "status": "in_progress"}}),
        _terminal_event(),
    ]
    stream = ProbeByteStream(chunks)
    recorded = []
    observed = _observed(_response(stream), recorded)

    async def scenario():
        iterator = observed.aiter_bytes()
        first = await iterator.__anext__()
        assert first == chunks[0]
        await iterator.aclose()
        await observed.aclose()

    run_async(scenario())

    assert recorded == [None]
    assert observed.terminal_response is None
    assert stream.closed is True


def test_consumer_cancellation_records_no_usage_and_closes_upstream():
    chunks = [sse_bytes("response.created", {"sequence_number": 1, "response": {**responses_payload(), "status": "in_progress"}})]
    stream = ProbeByteStream(chunks, hang_after_first=True)
    recorded = []
    observed = _observed(_response(stream), recorded)

    async def scenario():
        async def consume():
            async for _chunk in observed.aiter_bytes():
                pass

        task = asyncio.create_task(consume())
        await stream.started.wait()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        await observed.aclose()

    run_async(scenario())

    assert recorded == [None]
    assert stream.closed is True


def test_missing_terminal_usage_is_not_synthesized():
    stream = ProbeByteStream([_terminal_event(include_usage=False)])
    recorded = []
    observed = _observed(_response(stream), recorded)

    async def scenario():
        async for _chunk in observed.aiter_bytes():
            pass

    run_async(scenario())

    assert observed.terminal_response is not None
    assert recorded == [None]


def test_incomplete_terminal_usage_is_retained_when_valid():
    stream = ProbeByteStream([_terminal_event(status="incomplete")])
    recorded = []
    observed = _observed(_response(stream), recorded)

    async def scenario():
        async for _chunk in observed.aiter_bytes():
            pass

    run_async(scenario())

    assert len(recorded) == 1
    assert recorded[0].prompt_tokens == 3
    assert recorded[0].completion_tokens == 2


def test_malformed_terminal_json_discards_usage_observation_but_not_wire_bytes():
    malformed = b'event: response.completed\ndata: {"type":"response.completed","response":\n\n'
    stream = ProbeByteStream([malformed])
    recorded = []
    observed = _observed(_response(stream), recorded)

    async def scenario():
        passed = b""
        async for chunk in observed.aiter_bytes():
            passed += chunk
        return passed

    assert run_async(scenario()) == malformed
    assert observed.terminal_response is None
    assert recorded == [None]
