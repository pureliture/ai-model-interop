from __future__ import annotations

import base64
import json
import os
import stat
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import httpx
import pytest

from openai_compatible_bridge import auth_cli
from openai_compatible_bridge.core import jetbrains_oauth_flow as oauth_flow
from openai_compatible_bridge.core.jetbrains_auth import JetBrainsAuthService
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError

ROOT = Path(__file__).resolve().parents[1]
TEST_ISSUER = "https://oauth.account.jetbrains.com/"


def _b64_json(payload: dict) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def make_jwt(
    *,
    exp: float | None = None,
    aud: str | list[str] = "junie-cli",
    iss: str = TEST_ISSUER,
) -> str:
    expiry = time.time() + 3600 if exp is None else exp
    header = _b64_json({"alg": "none", "typ": "JWT"})
    payload = _b64_json({"exp": expiry, "aud": aud, "iss": iss})
    return f"{header}.{payload}.synthetic-signature"


class FakeCallbackServer:
    server_address = ("127.0.0.1", 62345)

    def __init__(self) -> None:
        self.oauth_result = None
        self.closed = False

    def handle_request(self) -> None:
        self.oauth_result = ("synthetic-code", False)

    def server_close(self) -> None:
        self.closed = True


def install_oauth_flow(monkeypatch: pytest.MonkeyPatch, *, access_token: str | None = None) -> tuple[str, list[str]]:
    token = access_token or make_jwt()
    exchange_state = {
        "token_url": oauth_flow.TOKEN_URL,
        "client_id": "junie-cli",
        "access_token": token,
        "refresh_token": "synthetic-refresh",
        "expires_at": time.time() + 3600,
        "refresh_in_progress": False,
    }
    monkeypatch.setattr(oauth_flow, "callback_server", lambda state: FakeCallbackServer())
    monkeypatch.setattr(oauth_flow, "exchange_code", lambda *args: dict(exchange_state))
    opened: list[str] = []

    def fake_open(url: str, new: int = 0) -> bool:
        opened.append(url)
        return False

    monkeypatch.setattr(auth_cli.webbrowser, "open", fake_open)
    return token, opened


def write_oauth_file(path: Path, state: dict) -> None:
    os.chmod(path.parent, 0o700)
    path.write_text(json.dumps(state), encoding="utf-8")
    os.chmod(path, 0o600)


def test_python_m_entrypoint_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "openai_compatible_bridge", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "usage: interop" in result.stdout
    assert "auth" in result.stdout


def test_interop_console_script_is_packaged_and_docker_skips_source_build() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["interop"] == "openai_compatible_bridge.auth_cli:main"
    assert pyproject["tool"]["uv"]["package"] is True
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["include"] == ["openai_compatible_bridge*"]
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv sync --frozen --no-dev --no-editable --no-install-project" in dockerfile


def test_legacy_jetbrains_login_module_help_remains_available() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "openai_compatible_bridge.jetbrains_login", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "--output" in result.stdout


def test_scripts_interop_wrapper_is_executable() -> None:
    wrapper = ROOT / "scripts" / "interop"
    assert wrapper.is_file()
    assert os.access(wrapper, os.X_OK)
    assert "python -m openai_compatible_bridge" in wrapper.read_text(encoding="utf-8")


def test_auth_login_creates_private_parent_and_prints_next_steps(tmp_path, monkeypatch, capsys) -> None:
    token, opened = install_oauth_flow(monkeypatch)
    output = tmp_path / "private" / "jetbrains-oauth.json"

    rc = auth_cli.main(["auth", "login", "--output", str(output), "--timeout", "5"])

    assert rc == 0
    assert stat.S_IMODE(output.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    lock = output.with_name(output.name + ".lock")
    assert stat.S_IMODE(lock.stat().st_mode) == 0o600
    state = json.loads(output.read_text(encoding="utf-8"))
    assert state["refresh_token"] == "synthetic-refresh"
    assert opened, "browser open should be attempted by default"
    captured = capsys.readouterr()
    assert "export JETBRAINS_AI_OAUTH_FILE=" in captured.out
    assert "auth status" in captured.out
    assert "GET /readyz?probe=jetbrains" in captured.out
    assert token not in captured.out + captured.err
    assert "synthetic-refresh" not in captured.out + captured.err


def test_core_login_is_ui_independent_and_reports_url_through_callback(tmp_path, monkeypatch, capsys) -> None:
    token, opened = install_oauth_flow(monkeypatch)
    output = tmp_path / "private" / "jetbrains-oauth.json"
    authorization_urls: list[str] = []

    outcome = JetBrainsAuthService().login(
        str(output),
        wait_seconds=5,
        authorization_url_handler=authorization_urls.append,
    )

    assert outcome.path == str(output)
    assert len(authorization_urls) == 1
    assert oauth_flow.AUTH_URL in authorization_urls[0]
    assert opened == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert token not in repr(outcome)


def test_core_status_returns_structured_metadata_without_token_values(tmp_path) -> None:
    token = make_jwt()
    output = tmp_path / "jetbrains-oauth.json"
    write_oauth_file(output, {
        "access_token": token,
        "refresh_token": "synthetic-refresh",
        "expires_at": time.time() + 3600,
        "refresh_in_progress": False,
    })

    status = JetBrainsAuthService().status(str(output))

    assert status.usable is True
    assert status.mode == 0o600
    assert status.parent_mode == 0o700
    assert status.owner_uid == os.geteuid()
    assert status.secure_permissions is True
    assert status.refresh_token_present is True
    assert status.access_token_present is True
    assert token not in repr(status)
    assert "synthetic-refresh" not in repr(status)


def test_core_logout_returns_structured_result_without_printing(tmp_path, capsys) -> None:
    output = tmp_path / "jetbrains-oauth.json"
    lock = tmp_path / "jetbrains-oauth.json.lock"
    write_oauth_file(output, {"refresh_token": "synthetic-refresh"})
    lock.write_text("", encoding="utf-8")
    os.chmod(lock, 0o600)

    outcome = JetBrainsAuthService().logout(str(output))

    assert outcome.path == str(output)
    assert outcome.lock_path == str(lock)
    assert outcome.removed_paths == (str(output), str(lock))
    assert outcome.backups_preserved is True
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_auth_login_no_browser_does_not_open_browser(tmp_path, monkeypatch, capsys) -> None:
    token, opened = install_oauth_flow(monkeypatch)
    output = tmp_path / "private" / "jetbrains-oauth.json"

    rc = auth_cli.main(["auth", "login", "--output", str(output), "--no-browser"])

    assert rc == 0
    assert opened == []
    captured = capsys.readouterr()
    assert oauth_flow.AUTH_URL in captured.out
    assert token not in captured.out + captured.err


def test_auth_login_uses_default_home_path_when_output_is_omitted(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    token, _opened = install_oauth_flow(monkeypatch)

    rc = auth_cli.main(["auth", "login", "--no-browser"])

    output = tmp_path / ".local" / "share" / "ai-model-interop" / "jetbrains-oauth.json"
    assert rc == 0
    assert output.exists()
    assert stat.S_IMODE(output.parent.stat().st_mode) == 0o700
    captured = capsys.readouterr()
    assert f"export JETBRAINS_AI_OAUTH_FILE={output}" in captured.out
    assert token not in captured.out + captured.err


def test_auth_login_rejects_invalid_jwt_without_writing_file(tmp_path, monkeypatch, capsys) -> None:
    token = make_jwt(aud="unrelated-service")
    install_oauth_flow(monkeypatch, access_token=token)
    output = tmp_path / "private" / "jetbrains-oauth.json"

    rc = auth_cli.main(["auth", "login", "--output", str(output), "--no-browser"])

    assert rc == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert "audience" in captured.err
    assert token not in captured.out + captured.err
    assert "synthetic-refresh" not in captured.out + captured.err


def test_auth_login_rejects_existing_file_without_replace(tmp_path, capsys) -> None:
    output = tmp_path / "jetbrains-oauth.json"
    write_oauth_file(output, {"refresh_token": "existing-synthetic-refresh"})

    rc = auth_cli.main(["auth", "login", "--output", str(output), "--no-browser"])

    assert rc == 1
    assert json.loads(output.read_text(encoding="utf-8"))["refresh_token"] == "existing-synthetic-refresh"
    captured = capsys.readouterr()
    assert "이미 있습니다" in captured.err
    assert "existing-synthetic-refresh" not in captured.out + captured.err


def test_auth_login_replace_moves_existing_file_to_0600_backup(tmp_path, monkeypatch, capsys) -> None:
    token, _opened = install_oauth_flow(monkeypatch)
    output = tmp_path / "jetbrains-oauth.json"
    write_oauth_file(output, {"refresh_token": "old-synthetic-refresh"})

    rc = auth_cli.main(["auth", "login", "--output", str(output), "--replace", "--no-browser"])

    assert rc == 0
    backups = list(tmp_path.glob("jetbrains-oauth.json.backup-*"))
    assert len(backups) == 1
    backup = backups[0]
    assert stat.S_IMODE(backup.stat().st_mode) == 0o600
    assert json.loads(backup.read_text(encoding="utf-8"))["refresh_token"] == "old-synthetic-refresh"
    assert json.loads(output.read_text(encoding="utf-8"))["refresh_token"] == "synthetic-refresh"
    captured = capsys.readouterr()
    assert f"기존 파일 백업: {backup}" in captured.out
    assert token not in captured.out + captured.err
    assert "synthetic-refresh" not in captured.out + captured.err
    assert "old-synthetic-refresh" not in captured.out + captured.err


def test_auth_login_replace_failure_reports_backup_path_without_tokens(tmp_path, monkeypatch, capsys) -> None:
    install_oauth_flow(monkeypatch)
    output = tmp_path / "jetbrains-oauth.json"
    write_oauth_file(output, {"refresh_token": "old-synthetic-refresh"})

    def failing_exchange(*args):
        raise JetBrainsOAuthError("synthetic exchange failure")

    monkeypatch.setattr(oauth_flow, "exchange_code", failing_exchange)
    rc = auth_cli.main(["auth", "login", "--output", str(output), "--replace", "--no-browser"])

    assert rc == 1
    backups = list(tmp_path.glob("jetbrains-oauth.json.backup-*"))
    assert len(backups) == 1
    captured = capsys.readouterr()
    assert str(backups[0]) in captured.err
    assert "old-synthetic-refresh" not in captured.out + captured.err


def test_auth_login_probe_reports_success_without_token(tmp_path, monkeypatch, capsys) -> None:
    token, _opened = install_oauth_flow(monkeypatch)
    output = tmp_path / "private" / "jetbrains-oauth.json"
    probed: list[str] = []

    def fake_probe(access_token: str) -> dict:
        probed.append(access_token)
        return {
            "healthy": True,
            "auth_ready": True,
            "reachable": True,
            "status_code": 404,
            "latency_ms": 1.0,
            "error": None,
        }

    monkeypatch.setattr(oauth_flow, "probe_grazie_access", fake_probe)
    rc = auth_cli.main(["auth", "login", "--output", str(output), "--probe", "--no-browser"])

    assert rc == 0
    assert probed == [token]
    captured = capsys.readouterr()
    assert "Grazie probe:" in captured.out
    assert "healthy: yes" in captured.out
    assert token not in captured.out + captured.err


def test_auth_login_probe_unhealthy_returns_two_but_keeps_file(tmp_path, monkeypatch, capsys) -> None:
    token, _opened = install_oauth_flow(monkeypatch)
    output = tmp_path / "private" / "jetbrains-oauth.json"
    monkeypatch.setattr(oauth_flow, "probe_grazie_access", lambda access_token: {
        "healthy": False,
        "auth_ready": False,
        "reachable": True,
        "status_code": 401,
        "latency_ms": 1.0,
        "error": "JetBrains upstream rejected authentication.",
    })

    rc = auth_cli.main(["auth", "login", "--output", str(output), "--probe", "--no-browser"])

    assert rc == 2
    assert output.exists()
    captured = capsys.readouterr()
    assert "healthy: no" in captured.out
    assert "status_code: 401" in captured.out
    assert token not in captured.out + captured.err


def test_auth_status_prints_metadata_without_tokens(tmp_path, capsys) -> None:
    token = make_jwt()
    output = tmp_path / "jetbrains-oauth.json"
    write_oauth_file(output, {
        "access_token": token,
        "refresh_token": "synthetic-refresh",
        "expires_at": time.time() + 3600,
        "refresh_in_progress": False,
    })

    rc = auth_cli.main(["auth", "status", "--output", str(output)])

    assert rc == 0
    captured = capsys.readouterr()
    assert f"path: {output}" in captured.out
    assert "exists: yes" in captured.out
    assert "mode: 0600" in captured.out
    assert "owner:" in captured.out
    assert "expires_at:" in captured.out
    assert "refresh_token: present" in captured.out
    assert "refresh_in_progress: no" in captured.out
    assert "expired: no" in captured.out
    assert token not in captured.out + captured.err
    assert "synthetic-refresh" not in captured.out + captured.err


def test_auth_status_reports_refresh_in_progress_and_missing_file(tmp_path, capsys) -> None:
    output = tmp_path / "jetbrains-oauth.json"
    write_oauth_file(output, {
        "access_token": make_jwt(),
        "refresh_token": "synthetic-refresh",
        "expires_at": 0,
        "refresh_in_progress": True,
    })

    rc = auth_cli.main(["auth", "status", "--output", str(output)])

    assert rc == 0
    captured = capsys.readouterr()
    assert "refresh_in_progress: yes" in captured.out
    assert "expired: yes" in captured.out

    rc = auth_cli.main(["auth", "status", "--output", str(tmp_path / "missing.json")])
    assert rc == 1
    captured = capsys.readouterr()
    assert "exists: no" in captured.out


def test_auth_status_marks_insecure_parent_unusable(tmp_path, capsys) -> None:
    output = tmp_path / "jetbrains-oauth.json"
    write_oauth_file(output, {
        "access_token": make_jwt(),
        "refresh_token": "synthetic-refresh",
        "expires_at": time.time() + 3600,
        "refresh_in_progress": False,
    })
    os.chmod(tmp_path, 0o755)

    rc = auth_cli.main(["auth", "status", "--output", str(output)])

    assert rc == 1
    captured = capsys.readouterr()
    assert "parent_mode: 0755" in captured.out
    assert "secure_permissions: no" in captured.out
    assert "synthetic-refresh" not in captured.out + captured.err


def test_auth_logout_removes_oauth_file_and_lock_without_tokens(tmp_path, capsys) -> None:
    output = tmp_path / "jetbrains-oauth.json"
    lock = tmp_path / "jetbrains-oauth.json.lock"
    backup = tmp_path / "jetbrains-oauth.json.backup-test"
    write_oauth_file(output, {"refresh_token": "synthetic-refresh"})
    lock.write_text("", encoding="utf-8")
    os.chmod(lock, 0o600)
    backup.write_text("backup-placeholder", encoding="utf-8")
    os.chmod(backup, 0o600)

    rc = auth_cli.main(["auth", "logout", "--output", str(output), "--yes"])

    assert rc == 0
    assert not output.exists()
    assert not lock.exists()
    assert backup.exists()
    captured = capsys.readouterr()
    assert "로컬 OAuth 파일을 제거했습니다" in captured.out
    assert "백업 파일은 유지됩니다" in captured.out
    assert "synthetic-refresh" not in captured.out + captured.err


def test_validate_access_token_accepts_valid_exp_aud_iss() -> None:
    expiry = time.time() + 3600
    token = make_jwt(exp=expiry, aud=["unrelated", "junie-cli"])
    claims = oauth_flow.validate_access_token(token, now=time.time())
    assert claims["exp"] == pytest.approx(expiry)
    assert claims["iss"] == TEST_ISSUER
    assert "junie-cli" in claims["aud"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"exp": 1},
        {"iss": "https://evil.example/"},
        {"aud": "unrelated"},
        {"aud": []},
    ],
)
def test_validate_access_token_rejects_bad_exp_aud_iss(overrides) -> None:
    token = make_jwt(**overrides)
    with pytest.raises(JetBrainsOAuthError) as error:
        oauth_flow.validate_access_token(token, now=time.time())
    assert token not in str(error.value)


def test_validate_access_token_rejects_non_jwt_without_echoing_token() -> None:
    token = "synthetic-access"
    with pytest.raises(JetBrainsOAuthError) as error:
        oauth_flow.validate_access_token(token)
    assert token not in str(error.value)


def test_probe_grazie_access_404_is_healthy(monkeypatch) -> None:
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def head(self, url, *, headers):
            captured["url"] = url
            captured["headers"] = headers
            return httpx.Response(404)

    monkeypatch.setattr(oauth_flow.httpx, "Client", FakeClient)
    result = oauth_flow.probe_grazie_access("synthetic-access", base_url="https://grazie.test")

    assert result["healthy"] is True
    assert result["auth_ready"] is True
    assert result["status_code"] == 404
    assert captured["url"] == "https://grazie.test/"
    assert captured["headers"]["Authorization"] == "Bearer synthetic-access"
    assert captured["trust_env"] is False
    assert captured["follow_redirects"] is False


def test_probe_grazie_access_401_marks_auth_not_ready(monkeypatch) -> None:
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def head(self, *args, **kwargs):
            return httpx.Response(401)

    monkeypatch.setattr(oauth_flow.httpx, "Client", FakeClient)
    result = oauth_flow.probe_grazie_access("synthetic-access", base_url="https://grazie.test")
    assert result["healthy"] is False
    assert result["auth_ready"] is False
    assert result["status_code"] == 401
    assert "synthetic-access" not in str(result)
