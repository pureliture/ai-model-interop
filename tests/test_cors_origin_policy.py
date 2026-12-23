from __future__ import annotations

from fastapi.testclient import TestClient

import openai_compatible_bridge.main as bridge_main


def _client(monkeypatch, cors_origins: str | None = None):
    if cors_origins is None:
        monkeypatch.delenv("BRIDGE_CORS_ALLOW_ORIGINS", raising=False)
    else:
        monkeypatch.setenv("BRIDGE_CORS_ALLOW_ORIGINS", cors_origins)
    monkeypatch.setattr(bridge_main, "BRIDGE_API_KEY", "test-key")
    monkeypatch.setattr(bridge_main, "BRIDGE_CONSUMER_KEYS", {})
    return TestClient(bridge_main.create_app(cost_accounting_factory=lambda: None))


def test_default_rejects_untrusted_preflight_without_cors_header(monkeypatch):
    with _client(monkeypatch) as client:
        response = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers
    assert response.json()["error"]["code"] == "origin_not_allowed"


def test_default_rejects_origin_on_health_but_allows_non_browser_request(monkeypatch):
    with _client(monkeypatch) as client:
        rejected = client.get("/healthz", headers={"Origin": "https://untrusted.example"})
        allowed = client.get("/healthz")

    assert rejected.status_code == 403
    assert rejected.json()["error"]["code"] == "origin_not_allowed"
    assert allowed.status_code == 200


def test_configured_origin_gets_cors_preflight_and_other_origin_is_rejected(monkeypatch):
    with _client(monkeypatch, "http://localhost:3000") as client:
        allowed = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        rejected = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert rejected.status_code == 403
    assert "access-control-allow-origin" not in rejected.headers


def test_configured_origin_allows_vertex_embedding_header_preflight(monkeypatch):
    with _client(monkeypatch, "http://localhost:3000") as client:
        response = client.options(
            "/v1/embeddings",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": (
                    "x-vertex-task-type, x-vertex-title, authorization, content-type"
                ),
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_unlisted_browser_sdk_header_is_rejected_until_explicitly_allowlisted(monkeypatch):
    with _client(monkeypatch, "http://localhost:3000") as client:
        response = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-stainless-os, authorization, content-type",
            },
        )

    assert response.status_code == 400
    assert "x-stainless-os" not in response.headers.get("access-control-allow-headers", "").lower()


def test_wildcard_origin_is_ignored(monkeypatch):
    with _client(monkeypatch, "*") as client:
        response = client.get("/healthz", headers={"Origin": "https://untrusted.example"})

    assert response.status_code == 403
    assert "access-control-allow-origin" not in response.headers
    assert response.json()["error"]["code"] == "origin_not_allowed"


def test_wrapper_credential_validation_uses_configured_keys_and_preserves_empty_fail_open(monkeypatch):
    monkeypatch.setattr(bridge_main, "BRIDGE_API_KEY", "test-key")
    monkeypatch.setattr(bridge_main, "BRIDGE_CONSUMER_KEYS", {})
    assert bridge_main._wrapper_credential_valid("test-key") is True
    assert bridge_main._wrapper_credential_valid("wrong-key") is False
    assert bridge_main._wrapper_credential_valid(None) is False

    monkeypatch.setattr(bridge_main, "BRIDGE_API_KEY", "")
    monkeypatch.setattr(bridge_main, "BRIDGE_CONSUMER_KEYS", {"consumer-test-key": "test-consumer"})
    assert bridge_main._wrapper_credential_valid("consumer-test-key") is True
    assert bridge_main._wrapper_credential_valid("wrong-key") is False

    monkeypatch.setattr(bridge_main, "BRIDGE_CONSUMER_KEYS", {})
    assert bridge_main._wrapper_credential_valid(None) is True


def test_consumer_key_attribution_compares_every_configured_key(monkeypatch):
    monkeypatch.setattr(
        bridge_main,
        "BRIDGE_CONSUMER_KEYS",
        {"first-consumer-key": "first-consumer", "second-consumer-key": "second-consumer"},
    )
    real_compare_digest = bridge_main.hmac.compare_digest
    calls = []

    def spy_compare_digest(left, right):
        calls.append((left, right))
        return real_compare_digest(left, right)

    monkeypatch.setattr(bridge_main.hmac, "compare_digest", spy_compare_digest)

    assert bridge_main._consumer_for_credential("first-consumer-key") == "first-consumer"
    assert len(calls) == 2
    assert bridge_main._consumer_for_credential("wrong-key") is None
    assert len(calls) == 4
