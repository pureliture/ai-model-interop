"""브리지 운영자용 인증 CLI."""

from __future__ import annotations

import argparse
import json
import math
import os
import pwd
import shlex
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from openai_compatible_bridge import jetbrains_login
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError

DEFAULT_OAUTH_OUTPUT = "~/.local/share/ai-model-interop/jetbrains-oauth.json"


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("seconds must be a number") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("seconds must be positive")
    return seconds


def _output_path(raw: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(raw)))


def _ensure_private_parent(path: Path) -> None:
    parent = path.parent
    try:
        if parent.exists():
            return
        parent.mkdir(parents=True, mode=0o700)
        os.chmod(parent, 0o700)
    except OSError:
        raise JetBrainsOAuthError("OAuth 저장소 디렉터리를 0700으로 만들 수 없습니다.") from None


def _yes_no_unknown(value: bool | None) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _format_epoch(epoch: float) -> str:
    rendered = datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return f"{rendered} ({epoch:.0f})"


def _owner_name(uid: int) -> str:
    try:
        return f"{pwd.getpwuid(uid).pw_name} ({uid})"
    except KeyError:
        return str(uid)


def inspect_auth_file(path: Path) -> tuple[dict, bool]:
    """토큰 값 없이 OAuth 파일 상태를 읽는다. 두 번째 값은 파일 형식과 권한의 기본 유효성이다."""
    info = {"path": str(path), "exists": False}
    try:
        details = path.lstat()
    except FileNotFoundError:
        return info, False
    except OSError:
        info["error"] = "stat-failed"
        return info, False

    mode = stat.S_IMODE(details.st_mode)
    regular = stat.S_ISREG(details.st_mode)
    info.update({
        "exists": True,
        "regular_file": regular,
        "mode": f"0{mode:03o}",
        "owner": _owner_name(details.st_uid),
        "owner_uid": details.st_uid,
        "hardlink_count": details.st_nlink,
    })
    parent_secure = False
    try:
        parent_details = path.parent.lstat()
        parent_mode = stat.S_IMODE(parent_details.st_mode)
        parent_secure = (
            stat.S_ISDIR(parent_details.st_mode)
            and parent_details.st_uid == os.geteuid()
            and not (parent_mode & 0o077)
        )
        info["parent_mode"] = f"0{parent_mode:03o}"
        info["parent_owner"] = _owner_name(parent_details.st_uid)
    except OSError:
        info["parent_mode"] = "unknown"
        info["parent_owner"] = "unknown"
    info["parent_secure"] = parent_secure

    secure = (
        regular and details.st_uid == os.geteuid() and not (mode & 0o077)
        and details.st_nlink == 1 and parent_secure
    )
    info["secure_permissions"] = secure
    if not regular:
        info["error"] = "not-a-regular-file"
        return info, False

    try:
        with path.open(encoding="utf-8") as stream:
            state = json.load(stream)
    except (OSError, ValueError):
        info["error"] = "invalid-json"
        return info, False
    if not isinstance(state, dict):
        info["error"] = "invalid-json"
        return info, False

    expiry = state.get("expires_at")
    if isinstance(expiry, bool) or not isinstance(expiry, (int, float)) or not math.isfinite(expiry):
        info["expires_at"] = None
        info["expired"] = None
    else:
        expires_at = float(expiry)
        info["expires_at"] = expires_at
        info["expired"] = expires_at <= time.time()

    refresh_token = state.get("refresh_token")
    access_token = state.get("access_token")
    refresh_in_progress = state.get("refresh_in_progress")
    info["refresh_token_present"] = isinstance(refresh_token, str) and bool(refresh_token)
    info["access_token_present"] = isinstance(access_token, str) and bool(access_token)
    info["refresh_in_progress"] = refresh_in_progress if isinstance(refresh_in_progress, bool) else None
    return info, secure


def print_auth_status(info: dict) -> None:
    print(f"path: {info['path']}")
    print(f"exists: {'yes' if info.get('exists') else 'no'}")
    if not info.get("exists"):
        return
    print(f"regular_file: {_yes_no_unknown(info.get('regular_file'))}")
    print(f"mode: {info.get('mode', 'unknown')}")
    print(f"owner: {info.get('owner', 'unknown')}")
    print(f"parent_mode: {info.get('parent_mode', 'unknown')}")
    print(f"parent_owner: {info.get('parent_owner', 'unknown')}")
    print(f"secure_permissions: {_yes_no_unknown(info.get('secure_permissions'))}")
    expires_at = info.get("expires_at")
    if expires_at is None:
        print("expires_at: missing-or-invalid")
    else:
        print(f"expires_at: {_format_epoch(expires_at)}")
    print(f"refresh_token: {'present' if info.get('refresh_token_present') else 'absent'}")
    print(f"access_token: {'present' if info.get('access_token_present') else 'absent'}")
    print(f"refresh_in_progress: {_yes_no_unknown(info.get('refresh_in_progress'))}")
    print(f"expired: {_yes_no_unknown(info.get('expired'))}")
    if info.get("error"):
        print(f"error: {info['error']}")


def _cmd_login(args: argparse.Namespace) -> int:
    output = _output_path(args.output)
    try:
        _ensure_private_parent(output)
        outcome = jetbrains_login.login(
            str(output),
            wait_seconds=args.timeout,
            replace=args.replace,
            open_browser=not args.no_browser,
            probe=args.probe,
        )
    except JetBrainsOAuthError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("별도 OAuth 자격 증명을 저장했습니다.")
    print(f"파일: {outcome.path}")
    if outcome.backup_path:
        print(f"기존 파일 백업: {outcome.backup_path}")
    print("다음 환경변수를 브리지 실행 환경에 설정하세요:")
    print(f"export JETBRAINS_AI_OAUTH_FILE={shlex.quote(outcome.path)}")
    print("적용 후 브리지를 재시작하세요. 상태 확인:")
    print(f"uv run python -m openai_compatible_bridge auth status --output {shlex.quote(outcome.path)}")
    print("서비스 검증: GET /readyz?probe=jetbrains")

    if outcome.probe_status is None:
        return 0
    probe = outcome.probe_status
    print("Grazie probe:")
    print(f"  healthy: {_yes_no_unknown(probe.get('healthy'))}")
    print(f"  auth_ready: {_yes_no_unknown(probe.get('auth_ready'))}")
    print(f"  reachable: {_yes_no_unknown(probe.get('reachable'))}")
    status_code = probe.get("status_code")
    print(f"  status_code: {status_code if status_code is not None else 'unknown'}")
    if probe.get("error"):
        print(f"  error: {probe['error']}")
    return 0 if probe.get("healthy") else 2


def _cmd_status(args: argparse.Namespace) -> int:
    output = _output_path(args.output)
    info, usable = inspect_auth_file(output)
    print_auth_status(info)
    return 0 if usable else 1


def _cmd_logout(args: argparse.Namespace) -> int:
    output = _output_path(args.output)
    lock_path = output.with_name(output.name + ".lock")
    removed = []
    for target in (output, lock_path):
        try:
            details = target.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            print(f"OAuth 파일을 확인할 수 없습니다: {target}", file=sys.stderr)
            return 1
        if stat.S_ISDIR(details.st_mode):
            print(f"디렉터리는 제거하지 않습니다: {target}", file=sys.stderr)
            return 1
        try:
            os.unlink(target)
        except OSError:
            print(f"OAuth 파일을 제거할 수 없습니다: {target}", file=sys.stderr)
            return 1
        removed.append(target)

    if removed:
        print("로컬 OAuth 파일을 제거했습니다.")
        for target in removed:
            print(f"removed: {target}")
    else:
        print("제거할 로컬 OAuth 파일이 없습니다.")
    print("백업 파일은 유지됩니다.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openai-compatible-bridge",
        description="AI Model Interop bridge 운영 명령.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    auth = commands.add_parser("auth", help="JetBrains OAuth grant 관리")
    auth_commands = auth.add_subparsers(dest="auth_command", required=True)

    login = auth_commands.add_parser("login", help="새 JetBrains OAuth grant 발급")
    login.add_argument("--output", default=DEFAULT_OAUTH_OUTPUT, help=f"OAuth 파일 경로 (기본값: {DEFAULT_OAUTH_OUTPUT})")
    login.add_argument("--replace", action="store_true", help="기존 OAuth 파일을 0600 백업으로 옮긴 뒤 교체")
    login.add_argument("--no-browser", action="store_true", help="브라우저 자동 열기를 끄고 URL만 출력")
    login.add_argument("--timeout", type=_positive_seconds, default=300, help="브라우저 승인 대기 시간(초, 기본값: 300)")
    login.add_argument("--probe", action="store_true", help="저장 후 Grazie 도달성과 인증 수용 여부 확인")
    login.set_defaults(func=_cmd_login)

    status = auth_commands.add_parser("status", help="OAuth 파일 상태 확인")
    status.add_argument("--output", default=DEFAULT_OAUTH_OUTPUT, help=f"OAuth 파일 경로 (기본값: {DEFAULT_OAUTH_OUTPUT})")
    status.set_defaults(func=_cmd_status)

    logout = auth_commands.add_parser("logout", help="로컬 OAuth 파일과 lock 제거")
    logout.add_argument("--output", default=DEFAULT_OAUTH_OUTPUT, help=f"OAuth 파일 경로 (기본값: {DEFAULT_OAUTH_OUTPUT})")
    logout.add_argument("--yes", action="store_true", required=True, help="로컬 파일 제거를 확인")
    logout.set_defaults(func=_cmd_logout)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
