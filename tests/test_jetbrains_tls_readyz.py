from __future__ import annotations

import asyncio
import json
import os
import ssl
import sys
import types

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from openai_compatible_bridge import jetbrains_login, main
from openai_compatible_bridge.core import jetbrains_oauth_flow as oauth_flow
from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting
from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers import jetbrains_oauth
from openai_compatible_bridge.providers.jetbrains import JetBrainsChatClient
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthStore


def test_build_tls_verify_default_never_disables_verification(monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    result = build_tls_verify()
    assert result is not False
    assert result is True or isinstance(result, ssl.SSLContext)


def test_build_tls_verify_ssl_cert_file_returns_required_context(monkeypatch, tmp_path):
    certifi = pytest.importorskip("certifi")
    cert_path = certifi.where()
    monkeypatch.setenv("SSL_CERT_FILE", cert_path)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    result = build_tls_verify()
    assert isinstance(result, ssl.SSLContext)
    assert result.verify_mode == ssl.CERT_REQUIRED


def test_build_tls_verify_uses_truststore_when_available(monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    sentinel = object()
    fake = types.SimpleNamespace(SSLContext=lambda protocol: sentinel)
    monkeypatch.setitem(sys.modules, "truststore", fake)
    assert build_tls_verify() is sentinel


def _oauth_file(tmp_path):
    os.chmod(tmp_path, 0o700)
    path = tmp_path / "oauth.json"
    path.write_text(json.dumps({
        "token_url": "https://auth.example.test/token",
        "client_id": "client",
        "refresh_token": "old-refresh",
        "expires_at": 0,
    }))
    os.chmod(path, 0o600)
    return path


def test_oauth_store_passes_tls_verify_and_preserves_client_flags(tmp_path, monkeypatch):
    path = _oauth_file(tmp_path)
    sentinel = object()
    captured = {}
    monkeypatch.setattr(jetbrains_oauth, "build_tls_verify", lambda: sentinel)

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def post(self, *args, **kwargs):
            return httpx.Response(200, json={
                "access_token": "access",
                "refresh_token": "refresh",
                "expires_in": 3600,
            })

    monkeypatch.setattr(jetbrains_oauth.httpx, "Client", FakeClient)
    assert JetBrainsOAuthStore(str(path))._access_token() == "access"
    assert captured["verify"] is sentinel
    assert captured["trust_env"] is False
    assert captured["follow_redirects"] is False


def test_login_exchange_passes_tls_verify_and_preserves_client_flags(monkeypatch):
    sentinel = object()
    captured = {}
    monkeypatch.setattr(oauth_flow, "build_tls_verify", lambda: sentinel)

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def post(self, *args, **kwargs):
            return httpx.Response(200, json={
                "access_token": "access",
                "refresh_token": "refresh",
                "expires_in": 3600,
            })

    monkeypatch.setattr(oauth_flow.httpx, "Client", FakeClient)
    state = jetbrains_login.exchange_code("code", "verifier", 62345)
    assert state["access_token"] == "access"
    assert captured["verify"] is sentinel
    assert captured["trust_env"] is False
    assert captured["follow_redirects"] is False


def _ping_status(status_code: int | None):
    async def outer():
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "HEAD"
            assert request.url.path == "/"
            if status_code is None:
                raise httpx.ConnectError("connect failed", request=request)
            return httpx.Response(status_code)

        client = JetBrainsChatClient(base_url="https://grazie.test", token="token")
        await client.http.aclose()
        client.http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await client.ping()
        finally:
            await client.close()

    return asyncio.run(outer())


def test_jetbrains_ping_404_is_healthy_authenticated_reachability():
    status = _ping_status(404)
    assert status["healthy"] is True
    assert status["configured"] is True
    assert status["auth_ready"] is True
    assert status["reachable"] is True
    assert status["status_code"] == 404
    assert status["error"] is None
    assert status["latency_ms"] >= 0


def test_jetbrains_ping_401_marks_auth_not_ready():
    status = _ping_status(401)
    assert status["healthy"] is False
    assert status["configured"] is True
    assert status["auth_ready"] is False
    assert status["reachable"] is True
    assert status["status_code"] == 401
    assert status["error"] == "JetBrains upstream rejected authentication."


def test_jetbrains_ping_503_is_reachable_but_unhealthy():
    status = _ping_status(503)
    assert status["healthy"] is False
    assert status["configured"] is True
    assert status["auth_ready"] is True
    assert status["reachable"] is True
    assert status["status_code"] == 503
    assert status["error"] == "JetBrains upstream returned HTTP 503."


def test_jetbrains_ping_connect_error_is_unreachable():
    status = _ping_status(None)
    assert status["healthy"] is False
    assert status["configured"] is True
    assert status["auth_ready"] is True
    assert status["reachable"] is False
    assert status["status_code"] is None
    assert status["error"] == "JetBrains upstream connection error (ConnectError)."


class _PingClient:
    def __init__(self, healthy: bool) -> None:
        self.healthy = healthy
        self.calls = 0

    async def ping(self):
        self.calls += 1
        return {
            "healthy": self.healthy,
            "configured": True,
            "auth_ready": True,
            "reachable": True,
            "status_code": 404,
            "latency_ms": 1.0,
            "error": None if self.healthy else "unhealthy",
        }


def _readyz_app(jb_client):
    app = FastAPI()
    app.state.cost_accounting = DisabledCostAccounting()
    app.state.jetbrains_chat_client = jb_client
    app.add_api_route("/readyz", main.readyz, methods=["GET"])
    return app


def test_readyz_bare_does_not_ping_and_preserves_schema():
    jb = _PingClient(True)
    with TestClient(_readyz_app(jb)) as client:
        response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "cost_tracking": {"enabled": False, "backend": "disabled", "database_available": None, "healthy": True},
        "embeddings": None,
    }
    assert jb.calls == 0


def test_readyz_jetbrains_probe_invokes_ping_and_returns_probe_health():
    jb = _PingClient(True)
    with TestClient(_readyz_app(jb)) as client:
        response = client.get("/readyz?probe=jetbrains")
    assert response.status_code == 200
    body = response.json()
    assert body["jetbrains"]["healthy"] is True
    assert body["jetbrains"]["status_code"] == 404
    assert jb.calls == 1


def test_readyz_jetbrains_probe_unhealthy_returns_503():
    jb = _PingClient(False)
    with TestClient(_readyz_app(jb)) as client:
        response = client.get("/readyz?probe=jetbrains")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["cost_tracking"]["healthy"] is True
    assert body["jetbrains"]["healthy"] is False
    assert jb.calls == 1
