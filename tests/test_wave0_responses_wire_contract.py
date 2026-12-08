"""Wave 0 executable wire-contract check for native JetBrains Responses.

This intentionally uses mock transport only. The assertions tie the current
implementation to the checked-in golden corpus before LiteLLM ownership moves.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from openai_compatible_bridge.main import create_app
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient

ROOT = Path(__file__).resolve().parents[1]
CASE_PATH = ROOT / "artifacts" / "wave0" / "golden-corpus" / "cases" / "jetbrains-openai-responses-native-nonstream.json"


class _FakeProvider:
    async def close(self) -> None:
        pass


def test_jetbrains_native_responses_matches_golden_upstream_and_response_shape(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_CODEX_JETBRAINS", "1")
    golden = json.loads(CASE_PATH.read_text())
    captured: list[dict] = []
    captured_headers: list[dict] = []
    captured_urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode()))
        captured_headers.append(dict(request.headers))
        captured_urls.append(request.url)
        return httpx.Response(200, json=golden["upstream_response"]["body"])

    jb = JetBrainsChatClient(base_url="https://grazie.test", token="jb-token")
    jb.litellm_transport = httpx.MockTransport(handler)
    app = create_app(
        embedding_client_factory=_FakeProvider,
        chat_client_factory=_FakeProvider,
        rerank_client_factory=_FakeProvider,
        ollama_chat_client_factory=_FakeProvider,
        foundry_chat_client_factory=_FakeProvider,
        jetbrains_chat_client_factory=lambda: jb,
        cost_accounting_factory=lambda: None,
    )
    try:
        with TestClient(app) as client:
            response = client.post("/v1/responses", json=golden["public_request"])
            assert response.status_code == 200, response.text
            body = response.json()
    finally:
        asyncio.run(jb.close())

    assert len(captured) == 1
    assert captured[0] == golden["expected_upstream_request"]["body"]
    assert captured_urls[0].path == golden["expected_upstream_request"]["url_path"]
    headers = captured_headers[0]
    for name, expected in golden["expected_upstream_request"]["headers"].items():
        lower = name.lower()
        assert lower in headers
        if "<" not in expected:
            assert headers[lower] == expected
    assert headers["authorization"] == "Bearer jb-token"
    assert headers["grazie-agent"]

    assert body["id"] == golden["upstream_response"]["body"]["id"]
    assert body["usage"] == golden["upstream_response"]["body"]["usage"]
    assert body["output"][0]["namespace"] == "collaboration"
    assert body["output"][0]["name"] == "spawn_agent"
    assert body["output"][1]["type"] == "custom_tool_call"
    assert "content" not in body["output"][1]


def test_golden_streaming_case_has_byte_exact_contract_and_terminal_usage() -> None:
    path = ROOT / "artifacts" / "wave0" / "golden-corpus" / "cases" / "jetbrains-openai-responses-native-stream.json"
    case = json.loads(path.read_text())
    events = case["upstream_response"]["event_sequence"]
    assert case["upstream_response"]["wire_contract"].startswith("upstream SSE bytes pass through")
    assert events[0]["event"] == "response.created"
    assert events[-1]["event"] == "response.completed"
    terminal = events[-1]["data"]["response"]
    assert terminal["usage"] == {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16}
    assert case["cancellation_behavior"]["client_disconnect"]
