"""`interop` CLI의 thin argparse adapter.

인증 파일의 보안 불변식과 OAuth 발급 orchestration은
`core.jetbrains_auth.JetBrainsAuthService`가 담당한다. 이 모듈은 사용자 입력,
터미널 출력, 브라우저 열기만 담당하므로 이후 local web setup page나 wizard가
같은 서비스를 재사용할 수 있다.
"""

from __future__ import annotations

import argparse
import math
import pwd
import shlex
import sys
import webbrowser
from datetime import datetime, timezone

from openai_compatible_bridge.core.jetbrains_auth import AuthFileStatus, JetBrainsAuthService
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


def _yes_no_unknown(value: bool | None) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _format_epoch(epoch: float) -> str:
    rendered = datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return f"{rendered} ({epoch:.0f})"


def _format_mode(mode: int | None) -> str:
    if mode is None:
        return "unknown"
    return f"0{mode:03o}"


def _owner_name(uid: int | None) -> str:
    if uid is None:
        return "unknown"
    try:
        return f"{pwd.getpwuid(uid).pw_name} ({uid})"
    except KeyError:
        return str(uid)


def print_auth_status(status: AuthFileStatus) -> None:
    print(f"path: {status.path}")
    print(f"exists: {'yes' if status.exists else 'no'}")
    if not status.exists:
        return
    print(f"regular_file: {_yes_no_unknown(status.regular_file)}")
    print(f"mode: {_format_mode(status.mode)}")
    print(f"owner: {_owner_name(status.owner_uid)}")
    print(f"parent_mode: {_format_mode(status.parent_mode)}")
    print(f"parent_owner: {_owner_name(status.parent_owner_uid)}")
    print(f"secure_permissions: {_yes_no_unknown(status.secure_permissions)}")
    if status.expires_at is None:
        print("expires_at: missing-or-invalid")
    else:
        print(f"expires_at: {_format_epoch(status.expires_at)}")
    print(f"refresh_token: {'present' if status.refresh_token_present else 'absent'}")
    print(f"access_token: {'present' if status.access_token_present else 'absent'}")
    print(f"refresh_in_progress: {_yes_no_unknown(status.refresh_in_progress)}")
    print(f"expired: {_yes_no_unknown(status.expired)}")
    if status.error:
        print(f"error: {status.error}")


def _terminal_authorization_url_handler(*, open_browser: bool):
    def handle(url: str) -> None:
        print("브라우저에서 다음 주소를 열어 직접 승인하세요:", flush=True)
        print(url, flush=True)
        if not open_browser:
            return
        try:
            opened = bool(webbrowser.open(url, new=1))
        except Exception:
            opened = False
        if opened:
            print("브라우저를 열었습니다. 승인이 끝나면 터미널로 돌아오세요.", flush=True)
        else:
            print("브라우저를 자동으로 열지 못했습니다. 위 URL을 직접 여세요.", flush=True)

    return handle


def _cmd_login(args: argparse.Namespace) -> int:
    service = JetBrainsAuthService()
    try:
        outcome = service.login(
            args.output,
            wait_seconds=args.timeout,
            replace=args.replace,
            probe=args.probe,
            authorization_url_handler=_terminal_authorization_url_handler(open_browser=not args.no_browser),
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
    print(f"interop auth status --output {shlex.quote(outcome.path)}")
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
    status = JetBrainsAuthService().status(args.output)
    print_auth_status(status)
    return 0 if status.usable else 1


def _cmd_logout(args: argparse.Namespace) -> int:
    try:
        outcome = JetBrainsAuthService().logout(args.output)
    except JetBrainsOAuthError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if outcome.removed_paths:
        print("로컬 OAuth 파일을 제거했습니다.")
        for target in outcome.removed_paths:
            print(f"removed: {target}")
    else:
        print("제거할 로컬 OAuth 파일이 없습니다.")
    print("백업 파일은 유지됩니다.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interop",
        description="AI Model Interop 운영 명령.",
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
