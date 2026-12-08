"""Shared mock-transport helpers for Wave 0 LiteLLM spike tests."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

T = TypeVar("T")


def run_async(coro: Awaitable[T]) -> T:
    import asyncio

    return asyncio.run(coro)


def sse_bytes(event: str, payload: dict[str, Any]) -> bytes:
    data = {"type": event, **payload}
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def make_async_client(
    responder: Callable[[httpx.Request], httpx.Response],
    *,
    request_hook: Callable[[httpx.Request], None] | None = None,
) -> AsyncHTTPHandler:
    hooks = None
    if request_hook is not None:
        async def async_request_hook(request: httpx.Request) -> None:
            request_hook(request)

        hooks = {"request": [async_request_hook]}
    return AsyncHTTPHandler(transport=httpx.MockTransport(responder), event_hooks=hooks)


class RecordingAccounting:
    def __init__(self) -> None:
        self.records = []

    async def before_attempt(self, provider: str):
        return object()

    def record_attempt(self, reservation, usage) -> None:
        self.records.append(usage)


class ChunkedSseStream(httpx.AsyncByteStream):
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


def anthropic_message_payload(*, model: str = "claude-sonnet-4-6", text: str = "ok") -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 7},
    }


def anthropic_sse_payload(*, model: str = "claude-sonnet-4-6", text: str = "ok") -> bytes:
    message_start = {
        "id": "msg_stream",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 11, "output_tokens": 1},
    }
    chunks = [
        sse_bytes("message_start", {"message": message_start}),
        sse_bytes("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        sse_bytes("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}}),
        sse_bytes("content_block_stop", {"index": 0}),
        sse_bytes(
            "message_delta",
            {"delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 7}},
        ),
        sse_bytes("message_stop", {}),
    ]
    return b"".join(chunks)


def responses_payload(*, model: str = "upstream-model", output: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": model,
        "output": output or [],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    }


def responses_sse_payload(*, model: str = "upstream-model") -> bytes:
    terminal = responses_payload(model=model)
    created = {**terminal, "status": "in_progress"}
    return b"".join(
        [
            sse_bytes("response.created", {"sequence_number": 1, "response": created}),
            sse_bytes("response.completed", {"sequence_number": 2, "response": terminal}),
        ]
    )


def gemini_generate_content_payload(text: str = "ok") -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4, "totalTokenCount": 13},
    }


def openai_chat_completion_payload(*, tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": None if tool_calls else "ok"}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl_test",
        "object": "chat.completion",
        "created": 1,
        "model": "upstream-chat",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
