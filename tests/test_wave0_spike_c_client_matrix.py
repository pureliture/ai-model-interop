"""Wave 0 Spike C: custom AsyncHTTPHandler ``client=`` propagation matrix."""

import ast
import inspect
import json
import textwrap

import httpx
import litellm
import pytest
from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler import GoogleBatchEmbeddings
from litellm.llms.vertex_ai.rerank.transformation import VertexAIRerankConfig
from litellm.llms.vertex_ai.vertex_embeddings.embedding_handler import VertexEmbedding

from test_wave0_spike_helpers import (
    anthropic_message_payload,
    gemini_generate_content_payload,
    make_async_client,
    responses_payload,
    responses_sse_payload,
    run_async,
)

DISPATCH_MODEL = "wave0-grazie-responses"


def _register_native_responses_model() -> None:
    litellm.register_model(
        {
            f"openai_like/{DISPATCH_MODEL}": {
                "litellm_provider": "openai_like",
                "mode": "responses",
                "supports_native_streaming": True,
                "supported_endpoints": ["/v1/responses"],
            }
        },
        persist_across_reloads=False,
        custom_llm_provider="openai_like",
        add_to_provider_model_sets=False,
    )


def _native_responses_kwargs(**overrides):
    kwargs = {
        "model": DISPATCH_MODEL,
        "custom_llm_provider": "openai_like",
        "input": "hello",
        "api_key": "placeholder-token",
        "api_base": "https://responses-proxy.test/v1",
        "extra_headers": {"X-Wave0-Test": "yes"},
        "extra_body": {"input": "hello", "model": "upstream-model"},
        "model_info": {"supported_endpoints": ["/v1/responses"]},
        "num_retries": 0,
    }
    kwargs.update(overrides)
    return kwargs


def test_native_responses_nonstream_uses_custom_client_headers_and_base():
    captured: list[tuple[httpx.Request, dict]] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append((request, json.loads(request.content.decode())))
            return httpx.Response(200, json=responses_payload())

        client = make_async_client(responder)
        try:
            result = await litellm.aresponses(**_native_responses_kwargs(client=client, stream=False))
            assert result.object == "response"
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == "https://responses-proxy.test/v1/responses"
    assert request.headers.get("authorization") == "Bearer placeholder-token"
    assert request.headers.get("x-wave0-test") == "yes"
    assert body["model"] == "upstream-model"
    assert body["stream"] is False


def test_native_responses_stream_registered_route_uses_custom_client_and_sends_stream_flag():
    _register_native_responses_model()
    captured: list[tuple[httpx.Request, dict]] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append((request, json.loads(request.content.decode())))
            return httpx.Response(
                200,
                content=responses_sse_payload(),
                headers={"content-type": "text/event-stream"},
            )

        client = make_async_client(responder)
        try:
            stream = await litellm.aresponses(**_native_responses_kwargs(client=client, stream=True))
            events = [event async for event in stream]
            assert [event.type for event in events] == ["response.created", "response.completed"]
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == "https://responses-proxy.test/v1/responses"
    assert request.headers.get("authorization") == "Bearer placeholder-token"
    assert body["stream"] is True


def test_responses_to_chat_bridge_against_anthropic_native_uses_custom_client():
    captured: list[tuple[httpx.Request, dict]] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append((request, json.loads(request.content.decode())))
            return httpx.Response(200, json=anthropic_message_payload())

        client = make_async_client(responder)
        try:
            result = await litellm.aresponses(
                model="anthropic/claude-sonnet-4-6",
                input="hello",
                api_key="placeholder-api-key",
                api_base="https://anthropic-proxy.test/anthropic",
                client=client,
                num_retries=0,
            )
            assert result.object == "response"
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    request, body = captured[0]
    assert str(request.url) == "https://anthropic-proxy.test/anthropic/v1/messages"
    assert request.headers.get("x-api-key") == "placeholder-api-key"
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]


def test_anthropic_native_messages_uses_custom_client():
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=anthropic_message_payload())

        client = make_async_client(responder)
        try:
            await litellm.anthropic_messages(
                model="anthropic/claude-sonnet-4-6",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=32,
                api_key="placeholder-api-key",
                api_base="https://anthropic-proxy.test/anthropic",
                client=client,
                num_retries=0,
            )
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    assert str(captured[0].url) == "https://anthropic-proxy.test/anthropic/v1/messages"


def test_anthropic_to_chat_adapter_against_gemini_uses_custom_client():
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=gemini_generate_content_payload())

        client = make_async_client(responder)
        try:
            result = await litellm.anthropic_messages(
                model="gemini/gemini-2.5-flash",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=32,
                api_key="placeholder-google-key",
                api_base="https://google-proxy.test/google",
                client=client,
                num_retries=0,
            )
            assert result["content"][0]["text"] == "ok"
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    assert str(captured[0].url) == "https://google-proxy.test/google/models/gemini-2.5-flash:generateContent"
    assert captured[0].headers.get("x-goog-api-key") == "placeholder-google-key"


def test_forced_openai_chat_completions_adapter_does_not_reach_transport_with_custom_async_handler():
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json={})

        client = make_async_client(responder)
        try:
            with pytest.raises(litellm.InternalServerError, match="api_key"):
                await litellm.anthropic_messages(
                    model="openai/gpt-4o-mini",
                    messages=[{"role": "user", "content": "hello"}],
                    max_tokens=32,
                    stop_sequences=["STOP"],
                    api_key="placeholder-openai-key",
                    api_base="https://openai-proxy.test/v1",
                    client=client,
                    num_retries=0,
                )
        finally:
            await client.close()

    run_async(scenario())

    assert captured == []


def test_public_vertex_embedding_path_drops_client_before_async_embedding_statically():
    source = textwrap.dedent(inspect.getsource(VertexEmbedding.embedding))
    tree = ast.parse(source)
    async_embedding_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "async_embedding"
    ]
    assert async_embedding_calls, "expected direct async_embedding call in pinned LiteLLM source"
    assert all("client" not in {kw.arg for kw in call.keywords} for call in async_embedding_calls)

    batch_source = textwrap.dedent(inspect.getsource(GoogleBatchEmbeddings.batch_embeddings))
    batch_tree = ast.parse(batch_source)
    batch_calls = [
        node
        for node in ast.walk(batch_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "async_batch_embeddings"
    ]
    assert batch_calls, "expected async_batch_embeddings call in pinned LiteLLM source"
    assert all("client" not in {kw.arg for kw in call.keywords} for call in batch_calls)


def test_vertex_rerank_uses_custom_client_but_hardcodes_global_location(monkeypatch):
    monkeypatch.setattr(
        VertexAIRerankConfig,
        "_ensure_access_token",
        lambda self, credentials, project_id, custom_llm_provider: ("token-placeholder", "project-test"),
    )
    captured: list[httpx.Request] = []

    async def scenario():
        def responder(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json={"records": [{"id": "0", "score": 0.9, "title": "a", "content": "alpha"}]})

        client = make_async_client(responder)
        try:
            result = await litellm.arerank(
                model="vertex_ai/semantic-ranker-512",
                query="q",
                documents=["alpha", "beta"],
                client=client,
            )
            assert result.results[0]["relevance_score"] == 0.9
        finally:
            await client.close()

    run_async(scenario())

    assert len(captured) == 1
    assert str(captured[0].url) == (
        "https://discoveryengine.googleapis.com/v1/projects/project-test/"
        "locations/global/rankingConfigs/default_ranking_config:rank"
    )
    assert captured[0].headers.get("authorization") == "Bearer token-placeholder"
