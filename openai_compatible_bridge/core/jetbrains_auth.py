"""UI-independent JetBrains OAuth grant service.

이 모듈은 토큰 값을 출력하거나 브라우저를 여는 방법을 결정하지 않는다.
CLI, 로컬 web setup page, wizard 같은 진입점이 동일한 발급/상태/로그아웃
동작을 재사용할 수 있도록 structured result만 반환한다.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import secrets
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from openai_compatible_bridge.core import jetbrains_oauth_flow as oauth_flow
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError, JetBrainsOAuthStore

AuthorizationUrlHandler = Callable[[str], None]


@dataclass(frozen=True)
class LoginOutcome:
    """토큰 값을 포함하지 않는 로그인 결과 요약."""

    path: str
    expires_at: float
    backup_path: str | None = None
    probe_status: dict | None = None


@dataclass(frozen=True)
class AuthFileStatus:
    """토큰 값을 포함하지 않는 OAuth 파일 상태."""

    path: str
    exists: bool
    usable: bool
    regular_file: bool | None = None
    mode: int | None = None
    owner_uid: int | None = None
    hardlink_count: int | None = None
    parent_mode: int | None = None
    parent_owner_uid: int | None = None
    parent_secure: bool = False
    secure_permissions: bool = False
    expires_at: float | None = None
    expired: bool | None = None
    refresh_token_present: bool = False
    access_token_present: bool = False
    refresh_in_progress: bool | None = None
    error: str | None = None


@dataclass(frozen=True)
class LogoutOutcome:
    """로컬 OAuth 파일 제거 결과."""

    path: str
    lock_path: str
    removed_paths: tuple[str, ...]
    backups_preserved: bool = True


def normalize_auth_path(raw_path: str | os.PathLike[str]) -> Path:
    """사용자 입력 경로를 `~` 확장과 절대 경로화까지 정규화한다."""
    return Path(os.path.abspath(os.path.expanduser(os.fspath(raw_path))))


def _ensure_private_parent(path: Path) -> None:
    parent = path.parent
    try:
        if parent.exists():
            return
        parent.mkdir(parents=True, mode=0o700)
        os.chmod(parent, 0o700)
    except OSError:
        raise JetBrainsOAuthError("OAuth 저장소 디렉터리를 0700으로 만들 수 없습니다.") from None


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


class JetBrainsAuthService:
    """JetBrains OAuth grant의 발급·상태 조회·로컬 제거를 제공한다.

    `authorization_url_handler`는 UI 계층이 승인 URL을 표시하거나 브라우저를
    여는 데 사용하는 hook이다. handler를 생략하면 이 서비스는 어떤 UI side
    effect도 발생시키지 않는다. refresh token 갱신 저장소는 기존
    `JetBrainsOAuthStore`가 담당하며, 이 클래스는 그 파일 형식과 보안 불변식을
    공유한다.
    """

    def __init__(self, flow=oauth_flow) -> None:
        self._flow = flow

    def login(
        self,
        path: str | os.PathLike[str],
        *,
        wait_seconds: float = 300,
        replace: bool = False,
        probe: bool = False,
        authorization_url_handler: AuthorizationUrlHandler | None = None,
    ) -> LoginOutcome:
        """사용자 승인으로 새 grant를 발급하고 토큰 값 없는 결과를 반환한다."""
        if isinstance(wait_seconds, bool) or not math.isfinite(wait_seconds) or wait_seconds <= 0:
            raise JetBrainsOAuthError("OAuth 승인 대기 시간은 양수여야 합니다.")
        output = normalize_auth_path(path)
        _ensure_private_parent(output)
        store = JetBrainsOAuthStore(str(output))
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
                verifier, challenge = self._flow.make_pkce()
                state = secrets.token_urlsafe(32)
                server = self._flow.callback_server(state)
                try:
                    port = server.server_address[1]
                    url = self._flow.authorization_url(port, challenge, state)
                    if authorization_url_handler is not None:
                        authorization_url_handler(url)
                    deadline = time.monotonic() + wait_seconds
                    while server.oauth_result is None:
                        server.timeout = max(0, deadline - time.monotonic())
                        if not server.timeout:
                            raise JetBrainsOAuthError("OAuth 승인 대기 시간이 초과됐습니다.")
                        server.handle_request()
                    code, failed = server.oauth_result
                    if failed:
                        raise JetBrainsOAuthError("OAuth 승인이 거부됐습니다.")
                    token_state = self._flow.exchange_code(code, verifier, port)
                    claims = self._flow.validate_access_token(token_state["access_token"])
                    token_state["expires_at"] = min(float(token_state["expires_at"]), float(claims["exp"]))
                    store._write(token_state)
                    probe_status = self._flow.probe_grazie_access(token_state["access_token"]) if probe else None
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

    def status(self, path: str | os.PathLike[str]) -> AuthFileStatus:
        """토큰 값을 결과에 포함하지 않고 OAuth 파일의 metadata와 presence만 반환한다."""
        output = normalize_auth_path(path)
        base = {
            "path": str(output),
            "exists": False,
            "usable": False,
        }
        try:
            details = output.lstat()
        except FileNotFoundError:
            return AuthFileStatus(**base)
        except OSError:
            return AuthFileStatus(**base, error="stat-failed")

        mode = stat.S_IMODE(details.st_mode)
        regular = stat.S_ISREG(details.st_mode)
        parent_secure = False
        parent_mode = None
        parent_owner_uid = None
        try:
            parent_details = output.parent.lstat()
            parent_mode = stat.S_IMODE(parent_details.st_mode)
            parent_owner_uid = parent_details.st_uid
            parent_secure = (
                stat.S_ISDIR(parent_details.st_mode)
                and parent_details.st_uid == os.geteuid()
                and not (parent_mode & 0o077)
            )
        except OSError:
            pass

        secure = (
            regular and details.st_uid == os.geteuid() and not (mode & 0o077)
            and details.st_nlink == 1 and parent_secure
        )
        base.update({
            "exists": True,
            "regular_file": regular,
            "mode": mode,
            "owner_uid": details.st_uid,
            "hardlink_count": details.st_nlink,
            "parent_mode": parent_mode,
            "parent_owner_uid": parent_owner_uid,
            "parent_secure": parent_secure,
            "secure_permissions": secure,
        })
        if not regular:
            return AuthFileStatus(**base, error="not-a-regular-file")

        try:
            with output.open(encoding="utf-8") as stream:
                state = json.load(stream)
        except (OSError, ValueError):
            return AuthFileStatus(**base, error="invalid-json")
        if not isinstance(state, dict):
            return AuthFileStatus(**base, error="invalid-json")

        expires_at = None
        expired = None
        expiry = state.get("expires_at")
        if not isinstance(expiry, bool) and isinstance(expiry, (int, float)) and math.isfinite(expiry):
            expires_at = float(expiry)
            expired = expires_at <= time.time()

        refresh_token = state.get("refresh_token")
        access_token = state.get("access_token")
        refresh_in_progress = state.get("refresh_in_progress")
        base["usable"] = secure
        return AuthFileStatus(
            **base,
            expires_at=expires_at,
            expired=expired,
            refresh_token_present=isinstance(refresh_token, str) and bool(refresh_token),
            access_token_present=isinstance(access_token, str) and bool(access_token),
            refresh_in_progress=refresh_in_progress if isinstance(refresh_in_progress, bool) else None,
        )

    def logout(self, path: str | os.PathLike[str]) -> LogoutOutcome:
        """로컬 OAuth 파일과 옆의 lock만 제거하고 백업 파일은 유지한다."""
        output = normalize_auth_path(path)
        lock_path = output.with_name(output.name + ".lock")
        removed = []
        for target in (output, lock_path):
            try:
                details = target.lstat()
            except FileNotFoundError:
                continue
            except OSError:
                raise JetBrainsOAuthError(f"OAuth 파일을 확인할 수 없습니다: {target}") from None
            if stat.S_ISDIR(details.st_mode):
                raise JetBrainsOAuthError(f"디렉터리는 제거하지 않습니다: {target}")
            try:
                os.unlink(target)
            except OSError:
                raise JetBrainsOAuthError(f"OAuth 파일을 제거할 수 없습니다: {target}") from None
            removed.append(str(target))
        return LogoutOutcome(
            path=str(output),
            lock_path=str(lock_path),
            removed_paths=tuple(removed),
        )
