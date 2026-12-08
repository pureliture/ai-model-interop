"""JetBrains OAuth PKCE와 Grazie probe의 UI-independent primitives."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError

AUTH_URL = "https://junie.jetbrains.com/cli-auth"
TOKEN_URL = "https://oauth.account.jetbrains.com/oauth2/token"
CLIENT_ID = "junie-cli"
SCOPE = "offline_access openid jb-authn-service"
PORTS = range(62345, 62365)
DEFAULT_GRAZIE_BASE_URL = "https://ingrazzio-cloud-prod.labs.jb.gg"
EXPECTED_JWT_AUDIENCES = {CLIENT_ID, "jb-authn-service"}
GRAZIE_AGENT_HEADER = '{"name":"junie:cli","version":" "}'


def make_pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def authorization_url(port: int, challenge: str, state: str) -> str:
    return AUTH_URL + "?" + urlencode({
        "client_id": CLIENT_ID, "scope": SCOPE, "state": state,
        "code_challenge": challenge, "redirect_uri": f"http://localhost:{port}",
    })


def callback_server(state: str) -> HTTPServer:
    class LoopbackServer(HTTPServer):
        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(5)
            return connection, address

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            params = parse_qs(parsed.query, keep_blank_values=True)
            states = params.get("state", [])
            codes = params.get("code", [])
            errors = params.get("error", [])
            if (parsed.path != "/" or len(states) != 1
                    or not hmac.compare_digest(states[0], state)
                    or not ((len(codes) == 1 and codes[0] and not errors)
                            or (len(errors) == 1 and errors[0] and not codes))):
                self.send_error(400)
                return
            self.server.oauth_result = (codes[0] if codes else None, bool(errors))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write("인증 응답을 받았습니다. 이 창을 닫고 로그인 진행 상태를 확인하세요.".encode())

    for port in PORTS:
        try:
            server = LoopbackServer(("127.0.0.1", port), Handler)
            server.oauth_result = None
            return server
        except OSError:
            continue
    raise JetBrainsOAuthError("OAuth callback 포트를 열 수 없습니다.")


def exchange_code(code: str, verifier: str, port: int) -> dict:
    started = time.time()
    try:
        with httpx.Client(timeout=30, follow_redirects=False, trust_env=False, verify=build_tls_verify()) as client:
            response = client.post(TOKEN_URL, data={
                "grant_type": "authorization_code", "code": code, "code_verifier": verifier,
                "client_id": CLIENT_ID, "redirect_uri": f"http://localhost:{port}",
            }, headers={"Accept": "application/json"})
        if response.status_code != 200:
            raise ValueError
        data = response.json()
        access, refresh, lifetime = data["access_token"], data["refresh_token"], data["expires_in"]
        if (not isinstance(access, str) or not access or not isinstance(refresh, str) or not refresh
                or isinstance(lifetime, bool) or not isinstance(lifetime, (int, float))
                or not math.isfinite(lifetime) or lifetime <= 0 or started + lifetime <= time.time()
                or str(data.get("token_type", "Bearer")).lower() != "bearer"):
            raise ValueError
        return {"token_url": TOKEN_URL, "client_id": CLIENT_ID, "access_token": access,
                "refresh_token": refresh, "expires_at": started + lifetime, "refresh_in_progress": False}
    except Exception:
        raise JetBrainsOAuthError("OAuth 코드 교환에 실패했습니다. 새 로그인이 필요합니다.") from None


def _decode_jwt_payload(token: str) -> dict:
    parts = token.split(".")
    if len(parts) != 3 or not parts[0] or not parts[1] or not parts[2]:
        raise JetBrainsOAuthError("OAuth access token이 예상된 JWT 형식이 아닙니다.")
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        raw = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
        payload = json.loads(raw)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        raise JetBrainsOAuthError("OAuth access token의 JWT payload를 해석할 수 없습니다.") from None
    if not isinstance(payload, dict):
        raise JetBrainsOAuthError("OAuth access token의 JWT payload가 올바르지 않습니다.")
    return payload


def validate_access_token(access_token: str, *, now: float | None = None) -> dict:
    """TLS로 받은 JWT의 exp/aud/iss claim을 검증한다. 서명은 별도로 검증하지 않는다."""
    payload = _decode_jwt_payload(access_token)
    expiry = payload.get("exp")
    if (isinstance(expiry, bool) or not isinstance(expiry, (int, float))
            or not math.isfinite(expiry)):
        raise JetBrainsOAuthError("OAuth JWT에 유효한 exp claim이 없습니다.")
    current = time.time() if now is None else now
    if expiry <= current:
        raise JetBrainsOAuthError("OAuth JWT가 이미 만료되었습니다.")

    issuer = payload.get("iss")
    try:
        issuer_parts = urlsplit(issuer) if isinstance(issuer, str) else None
    except ValueError:
        issuer_parts = None
    if (issuer_parts is None or issuer_parts.scheme != "https"
            or issuer_parts.netloc.lower() != "oauth.account.jetbrains.com"
            or issuer_parts.path not in ("", "/") or issuer_parts.query or issuer_parts.fragment):
        raise JetBrainsOAuthError("OAuth JWT issuer가 JetBrains OAuth issuer와 일치하지 않습니다.")

    raw_audience = payload.get("aud")
    if isinstance(raw_audience, str):
        audiences = {raw_audience}
    elif (isinstance(raw_audience, list)
          and all(isinstance(item, str) for item in raw_audience)):
        audiences = set(raw_audience)
    else:
        audiences = set()
    if not audiences or audiences.isdisjoint(EXPECTED_JWT_AUDIENCES):
        raise JetBrainsOAuthError("OAuth JWT audience가 이 CLI의 grant와 일치하지 않습니다.")

    return {"exp": float(expiry), "iss": issuer, "aud": sorted(audiences)}


def probe_grazie_access(access_token: str, *, timeout: float = 5.0, base_url: str | None = None) -> dict:
    """Grazie 도달성과 인증 수용 여부를 토큰 값 노출 없이 확인한다."""
    configured_base = (
        base_url if base_url is not None else os.getenv("JETBRAINS_AI_BASE_URL", DEFAULT_GRAZIE_BASE_URL)
    ).strip().rstrip("/")
    unreachable = {
        "healthy": False,
        "reachable": False,
        "status_code": None,
        "latency_ms": 0.0,
    }
    if not configured_base:
        return {
            **unreachable,
            "configured": False,
            "auth_ready": False,
            "error": "JETBRAINS_AI_BASE_URL is not configured.",
        }

    headers = {
        "Content-Type": "application/json",
        "Grazie-Agent": (os.getenv("JETBRAINS_GRAZIE_AGENT") or GRAZIE_AGENT_HEADER).strip() or GRAZIE_AGENT_HEADER,
        "X-LLM-Model": "openai",
        "X-Keep-Path": "true",
        "X-Accept-EAP-License": "false",
    }
    auth_mode = (os.getenv("JETBRAINS_AI_AUTH_MODE") or "bearer").strip().lower()
    if auth_mode in {"bearer", "authorization", ""}:
        headers["Authorization"] = f"Bearer {access_token}"
    elif auth_mode in {"jwt", "grazie-jwt", "grazie_authenticate_jwt", "personal"}:
        headers["Grazie-Authenticate-JWT"] = access_token
    else:
        return {
            **unreachable,
            "configured": False,
            "auth_ready": False,
            "error": "Unsupported JETBRAINS_AI_AUTH_MODE.",
        }

    started = time.monotonic()
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False, verify=build_tls_verify()) as client:
            response = client.head(f"{configured_base}/", headers=headers)
    except httpx.TimeoutException:
        return {
            **unreachable,
            "configured": True,
            "auth_ready": True,
            "error": "JetBrains upstream ping timed out.",
        }
    except httpx.RequestError as exc:
        return {
            **unreachable,
            "configured": True,
            "auth_ready": True,
            "error": f"JetBrains upstream connection error ({type(exc).__name__}).",
        }

    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
    result = {
        "configured": True,
        "reachable": True,
        "status_code": response.status_code,
        "latency_ms": latency_ms,
    }
    if response.status_code in (401, 403):
        return {
            **result,
            "healthy": False,
            "auth_ready": False,
            "error": "JetBrains upstream rejected authentication.",
        }
    if response.status_code >= 500:
        return {
            **result,
            "healthy": False,
            "auth_ready": True,
            "error": f"JetBrains upstream returned HTTP {response.status_code}.",
        }
    return {
        **result,
        "healthy": True,
        "auth_ready": True,
        "error": None,
    }
