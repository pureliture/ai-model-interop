"""Junie OAuth PKCE 별도 로그인. 사용자가 명시적으로 실행할 때만 네트워크를 사용한다."""

from __future__ import annotations

import argparse
import base64
import binascii
import fcntl
import hashlib
import hmac
import json
import math
import os
import secrets
import stat
import sys
import time
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from openai_compatible_bridge.core.tls import build_tls_verify
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError, JetBrainsOAuthStore

AUTH_URL = "https://junie.jetbrains.com/cli-auth"
TOKEN_URL = "https://oauth.account.jetbrains.com/oauth2/token"
CLIENT_ID = "junie-cli"
SCOPE = "offline_access openid jb-authn-service"
PORTS = range(62345, 62365)
DEFAULT_GRAZIE_BASE_URL = "https://ingrazzio-cloud-prod.labs.jb.gg"
EXPECTED_JWT_AUDIENCES = {CLIENT_ID, "jb-authn-service"}
GRAZIE_AGENT_HEADER = '{"name":"junie:cli","version":" "}'


@dataclass(frozen=True)
class LoginOutcome:
    """토큰 값을 포함하지 않는 로그인 결과 요약."""

    path: str
    expires_at: float
    backup_path: str | None = None
    probe_status: dict | None = None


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
            self.wfile.write("인증 응답을 받았습니다. 이 창을 닫고 터미널을 확인하세요.".encode())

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


def _backup_path_for(path: Path) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for counter in range(100):
        suffix = f".backup-{stamp}" if counter == 0 else f".backup-{stamp}-{counter}"
        candidate = path.with_name(path.name + suffix)
        if not os.path.lexists(candidate):
            return candidate
    raise JetBrainsOAuthError("기존 OAuth 파일의 백업 경로를 만들 수 없습니다.")


def _move_existing_to_backup(path: Path) -> Path:
    try:
        info = path.lstat()
    except OSError:
        raise JetBrainsOAuthError("기존 OAuth 파일을 백업하기 위해 확인할 수 없습니다.") from None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
        raise JetBrainsOAuthError("기존 OAuth 파일을 안전하게 백업할 수 없습니다.")
    backup = _backup_path_for(path)
    try:
        os.chmod(path, 0o600)
        os.replace(path, backup)
        dirfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    except OSError:
        raise JetBrainsOAuthError("기존 OAuth 파일을 0600 백업으로 옮기지 못했습니다.") from None
    return backup


def login(
    path: str,
    *,
    wait_seconds: float = 300,
    replace: bool = False,
    open_browser: bool = False,
    probe: bool = False,
) -> LoginOutcome:
    if isinstance(wait_seconds, bool) or not math.isfinite(wait_seconds) or wait_seconds <= 0:
        raise JetBrainsOAuthError("OAuth 승인 대기 시간은 양수여야 합니다.")
    store = JetBrainsOAuthStore(path)
    backup_path = None
    try:
        store._private_stat(store.path.parent, directory=True)
        lock_path = store.path.with_name(store.path.name + ".lock")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            store._private_stat(lock_path, directory=False)
            fcntl.flock(fd, fcntl.LOCK_EX)
            if os.path.lexists(store.path):
                if not replace:
                    raise JetBrainsOAuthError("대상 파일이 이미 있습니다. 기존 파일을 백업 후 교체하거나 새 전용 경로를 지정하세요.")
                backup_path = _move_existing_to_backup(store.path)
            verifier, challenge = make_pkce()
            state = secrets.token_urlsafe(32)
            server = callback_server(state)
            try:
                port = server.server_address[1]
                url = authorization_url(port, challenge, state)
                print("브라우저에서 다음 주소를 열어 직접 승인하세요:", flush=True)
                print(url, flush=True)
                if open_browser:
                    try:
                        opened = bool(webbrowser.open(url, new=1))
                    except Exception:
                        opened = False
                    if opened:
                        print("브라우저를 열었습니다. 승인이 끝나면 터미널로 돌아오세요.", flush=True)
                    else:
                        print("브라우저를 자동으로 열지 못했습니다. 위 URL을 직접 여세요.", flush=True)
                deadline = time.monotonic() + wait_seconds
                while server.oauth_result is None:
                    server.timeout = max(0, deadline - time.monotonic())
                    if not server.timeout:
                        raise JetBrainsOAuthError("OAuth 승인 대기 시간이 초과됐습니다.")
                    server.handle_request()
                code, failed = server.oauth_result
                if failed:
                    raise JetBrainsOAuthError("OAuth 승인이 거부됐습니다.")
                token_state = exchange_code(code, verifier, port)
                claims = validate_access_token(token_state["access_token"])
                token_state["expires_at"] = min(float(token_state["expires_at"]), float(claims["exp"]))
                store._write(token_state)
                probe_status = probe_grazie_access(token_state["access_token"]) if probe else None
                return LoginOutcome(
                    path=str(store.path),
                    expires_at=float(token_state["expires_at"]),
                    backup_path=str(backup_path) if backup_path is not None else None,
                    probe_status=probe_status,
                )
            finally:
                server.server_close()
        finally:
            os.close(fd)
    except JetBrainsOAuthError as exc:
        if backup_path is not None:
            raise JetBrainsOAuthError(f"{exc} 기존 파일 백업: {backup_path}") from None
        raise
    except Exception:
        raise JetBrainsOAuthError("OAuth 로그인 또는 저장소 접근에 실패했습니다.") from None


def main() -> int:
    parser = argparse.ArgumentParser(description="JetBrains OAuth의 별도 grant를 발급받습니다.")
    parser.add_argument("--output", required=True, help="전용 0700 디렉터리 안의 아직 존재하지 않는 파일 경로")
    args = parser.parse_args()
    try:
        login(args.output)
    except JetBrainsOAuthError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("별도 OAuth 자격 증명을 저장했습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
