"""LiteLLM 1.111.1 behavior snapshot / upgrade guard.

These tests intentionally pin behavior we depend on. If an upgrade changes one,
the test should fail until the migration plan and snapshot are reviewed together.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
from importlib.metadata import version
from pathlib import Path

import httpx
import importlib

from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.vertex_ai.gemini_embeddings.batch_embed_content_handler import GoogleBatchEmbeddings
from litellm.llms.vertex_ai.vertex_embeddings.embedding_handler import VertexEmbedding
from litellm.responses.additional_tools import hoist_additional_tools
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
from litellm.rust_bridge.host.http_transport import sends_through_python

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = ROOT / "artifacts" / "wave0" / "litellm-behavior-snapshot.json"
SNAPSHOT = json.loads(SNAPSHOT_PATH.read_text())


def _module_path(module_name: str) -> Path:
    import importlib

    module = importlib.import_module(module_name)
    return Path(str(module.__file__))


def test_exact_litellm_pin_and_snapshot_version() -> None:
    assert version("litellm") == "1.111.1"
    assert SNAPSHOT["package"]["version"] == "1.111.1"
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert '"litellm==1.111.1"' in pyproject
    assert not re.search(r"litellm\s*(?:>=|~=|\*)", pyproject)


def test_snapshot_source_hashes_match_installed_litellm() -> None:
    for entry in SNAPSHOT["source_files"]:
        rel = entry["path"].removeprefix("litellm/")
        path = _module_path("litellm").parent / rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]


def test_additional_tools_hoist_and_drop_params_dedupe_are_pinned() -> None:
    input_items = [
        {
            "type": "additional_tools",
            "tools": [
                {"type": "function", "name": "a", "x": 1},
                {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "t", "v": 1}]},
            ],
        },
        {"type": "message", "content": "hi"},
        {
            "type": "additional_tools",
            "tools": [
                {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "u", "v": 2}]},
                {"type": "function", "name": "a", "x": 2},
            ],
        },
    ]
    existing = [{"type": "function", "name": "a", "x": 0}]

    without_dedupe = hoist_additional_tools(input_items, existing, drop_params=False)
    assert len(without_dedupe.input) == 1
    assert len(without_dedupe.tools) == 5
    assert len(without_dedupe.hoisted) == 4

    deduped = hoist_additional_tools(input_items, existing, drop_params=True)
    assert len(deduped.input) == 1
    assert len(deduped.tools) == 2
    assert deduped.tools[0]["name"] == "a"
    assert deduped.tools[0]["x"] == 2  # first position, newest definition
    namespace = deduped.tools[1]
    assert namespace["type"] == "namespace"
    assert [tool["name"] for tool in namespace["tools"]] == ["t", "u"]


def test_namespace_flattening_and_custom_tool_content_wrapper_are_pinned() -> None:
    config = LiteLLMCompletionResponsesConfig()
    function_messages = config._transform_responses_api_function_call_to_chat_completion_message(
        {
            "type": "function_call",
            "name": "spawn_agent",
            "namespace": "collaboration",
            "arguments": '{"a":1}',
            "call_id": "call_1",
        }
    )
    function_call = function_messages[0]["tool_calls"][0]["function"]
    assert function_call == {"name": "collaboration__spawn_agent", "arguments": '{"a":1}'}

    custom_messages = config._transform_responses_api_function_call_to_chat_completion_message(
        {
            "type": "custom_tool_call",
            "name": "apply_patch",
            "namespace": "collaboration",
            "input": "PATCH",
            "call_id": "call_2",
        }
    )
    custom_call = custom_messages[0]["tool_calls"][0]["function"]
    assert custom_call == {"name": "apply_patch", "arguments": '{"content": "PATCH"}'}

    deferred = config._transform_responses_api_function_call_to_chat_completion_message(
        {
            "type": "function_call",
            "name": "spawn_agent",
            "namespace": "spawn_agent",
            "arguments": "{}",
            "call_id": "call_3",
        }
    )
    assert deferred[0]["tool_calls"][0]["function"]["name"] == "spawn_agent"

    nested_tool = config._build_ns_chat_tool(
        "collaboration",
        "namespace description",
        {"type": "function", "name": "spawn_agent", "description": "tool description", "parameters": {}},
        True,
    )
    assert nested_tool is not None
    assert nested_tool["function"]["name"] == "collaboration__spawn_agent"


def test_anthropic_thinking_capability_matrix_is_registry_dependent() -> None:
    expected = SNAPSHOT["dynamic_measurements"]["anthropic_capability_matrix"]
    for model, row in expected.items():
        assert AnthropicModelInfo.is_adaptive_thinking_model(model, "anthropic") is row["adaptive"], model
        assert AnthropicModelInfo._is_always_on_thinking_model(model, "anthropic") is row["always_on"], model
        assert AnthropicModelInfo.thinks_by_default(model, "anthropic") is row["thinks_by_default"], model


def test_vertex_async_embedding_client_drop_is_pinned() -> None:
    embedding_source = inspect.getsource(VertexEmbedding.embedding)
    async_branch = embedding_source.split("if aembedding is True:", 1)[1].split("_auth_header", 1)[0]
    assert "client=client" not in async_branch
    assert inspect.signature(VertexEmbedding.embedding).parameters["client"] is not None

    batch_source = inspect.getsource(GoogleBatchEmbeddings.batch_embeddings)
    async_call = batch_source.split("if aembedding is True:", 1)[1].split("### TRANSFORMATION", 1)[0]
    assert "client=client" not in async_call


def test_vertex_rerank_global_hardcoding_is_pinned() -> None:
    import litellm.llms.vertex_ai.rerank.transformation as rerank_transformation

    source = inspect.getsource(rerank_transformation)
    assert "locations/global/rankingConfigs/default_ranking_config:rank" in source


def test_rust_bridge_python_fallback_matrix_is_pinned() -> None:
    handler = AsyncHTTPHandler()
    try:
        assert sends_through_python(handler, timeout=1) is True
        assert sends_through_python(None, timeout=0) is True
        assert sends_through_python(None, timeout=-1) is True
        assert sends_through_python(None, timeout=httpx.Timeout(1.0, connect=0.0)) is True
    finally:
        asyncio.run(handler.close())

    source = inspect.getsource(sends_through_python)
    assert "isinstance(client, AsyncHTTPHandler)" in source
    assert "unsupported_tls()" in source
    assert "rsa_key_exchange_and_chacha20_excluded()" in source
    assert "_non_positive_timeout(timeout)" in source


def test_responses_client_kwarg_and_streaming_semantics_source_are_pinned() -> None:
    responses_main = importlib.import_module("litellm.responses.main")
    streaming_iterator = importlib.import_module("litellm.responses.streaming_iterator")

    main_source = inspect.getsource(responses_main)
    assert main_source.count('client=kwargs.get("client")') >= 4

    stream_source = inspect.getsource(streaming_iterator)
    assert "asyncio.shield(task)" in stream_source
    assert "RESPONSE_COMPLETED" in stream_source
    assert "RESPONSE_INCOMPLETE" in stream_source
    assert "RESPONSE_FAILED" in stream_source
    assert "_estimate_usage_safely" in stream_source
    assert "_record_partial_usage_for_failure" in stream_source


def test_openai_responses_sanitization_surface_is_pinned() -> None:
    import litellm.llms.openai.responses.transformation as openai_responses_transformation

    source = inspect.getsource(openai_responses_transformation)
    assert "remove_cache_control_flag_from_input_and_tools" in source
    assert "_sanitized_tool_schemas_for_openai" in source
    assert "transform_extra_body" in source
    assert "cache_control" in source
