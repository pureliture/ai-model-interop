"""레거시 `python -m ...jetbrains_login` 진입점과 호환성 façade.

실제 OAuth primitive는 `core.jetbrains_oauth_flow`, 발급 orchestration은
`core.jetbrains_auth.JetBrainsAuthService`에 있다. 이 모듈은 기존 명령과
내부 import 경로만 유지한다.
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from typing import TYPE_CHECKING

from openai_compatible_bridge.core.jetbrains_oauth_flow import (
    AUTH_URL,
    CLIENT_ID,
    DEFAULT_GRAZIE_BASE_URL,
    EXPECTED_JWT_AUDIENCES,
    GRAZIE_AGENT_HEADER,
    PORTS,
    SCOPE,
    TOKEN_URL,
    authorization_url,
    callback_server,
    exchange_code,
    make_pkce,
    probe_grazie_access,
    validate_access_token,
)
from openai_compatible_bridge.providers.jetbrains_oauth import JetBrainsOAuthError

if TYPE_CHECKING:
    from openai_compatible_bridge.core.jetbrains_auth import LoginOutcome


def _display_authorization_url(url: str, *, open_browser: bool) -> None:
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


def login(
    path: str,
    *,
    wait_seconds: float = 300,
    replace: bool = False,
    open_browser: bool = False,
    probe: bool = False,
) -> "LoginOutcome":
    """기존 import/호출 경로를 유지하는 호환성 wrapper."""
    from openai_compatible_bridge.core.jetbrains_auth import JetBrainsAuthService

    return JetBrainsAuthService(flow=sys.modules[__name__]).login(
        path,
        wait_seconds=wait_seconds,
        replace=replace,
        probe=probe,
        authorization_url_handler=lambda url: _display_authorization_url(url, open_browser=open_browser),
    )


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
