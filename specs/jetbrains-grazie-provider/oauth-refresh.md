# JetBrains OAuth 갱신

`JETBRAINS_AI_TOKEN`이 있으면 기존 정적 토큰을 사용한다. 비어 있고 `JETBRAINS_AI_OAUTH_FILE`이 지정된 경우에만 해당 파일에서 OAuth 자격 증명을 읽는다. 생성자에 `token`을 명시하면 그 값이 우선하며 빈 문자열도 OAuth를 비활성화한다.

## 독립 자격 증명 준비

별도 로그인 커맨드는 제3자 참고 구현 [junie-api](https://github.com/fabienfleureau/junie-api/tree/c56c86a406ac0d6003458d2979ae81d3e73eeac5/src)의 `auth.ts`, `services/jetbrains/device-auth.ts`, `services/jetbrains/poll-token.ts`, `lib/api-config.ts`에 나온 `junie-cli` 공개 client의 PKCE 흐름을 재현한다. 이는 JetBrains의 공식 지원 문서가 아니며 endpoint 또는 동작이 변경될 수 있다. 별도 인증을 통해 새 grant를 요청하며 Junie CLI 저장소 또는 기존 refresh token을 읽거나 공유하지 않는다.

한 환경에서 별도 grant 발급·갱신과 Grazie 모델 호출이 성공했고 직후 기존 Junie 로그인으로 모델을 호출했다. 이는 JetBrains의 모든 계정이나 향후 동작을 보장하지 않는다. 기존 세션이 유지되어야 한다면 이 비공식 흐름의 위험과 JetBrains 정책을 확인한다.

## 정규화된 Auth CLI

최종 명령은 `interop auth ...`다. 발급/상태/로그아웃의 파일 보안 불변식과 OAuth orchestration은 `openai_compatible_bridge.core.jetbrains_auth.JetBrainsAuthService`에 있고, PKCE·JWT·Grazie probe primitive는 `openai_compatible_bridge.core.jetbrains_oauth_flow`에 있다. `interop` CLI는 argparse, 터미널 출력, 브라우저 열기만 담당하는 thin adapter다. 이후 local web setup page나 wizard를 붙여도 같은 service를 재사용해야 하며, 이번 범위에는 web UI를 구현하지 않는다.

저장소 루트에서 개발 환경을 설치하면 `[project.scripts]`가 `.venv/bin/interop`를 만든다. 현재 shell에서는 다음처럼 PATH에 추가해 바로 사용할 수 있다.

```sh
uv sync --frozen
export PATH="$PWD/.venv/bin:$PATH"
interop auth login --probe
```

계속 사용하려면 shell profile에 같은 PATH를 추가하거나 `.venv/bin/interop`을 이미 PATH에 포함된 사용자 bin 디렉터리에 연결한다. checkout에서 직접 실행하는 fallback으로는 `./scripts/interop ...`를 쓸 수 있다. 이 wrapper는 `uv run python -m openai_compatible_bridge ...`를 호출한다.

packaging은 `[project.scripts] interop = "openai_compatible_bridge.auth_cli:main"`과 `[tool.uv] package = true`를 사용한다. setuptools package discovery는 `openai_compatible_bridge*`로 제한해 tests/specs/contracts를 wheel에서 제외한다. Docker runtime image는 dependency layer에서 `--no-install-project`를 사용하므로 source copy 전의 기존 설치 순서와 캐시 구조를 유지하고, runtime은 이전처럼 `/app`에 복사한 source를 사용한다.

`python -m openai_compatible_bridge ...` 호환성도 유지한다. 설치형 또는 wrapper 없이 checkout 안에서 같은 argparse adapter를 실행할 수 있다는 뜻이며, 새 문서의 명령 예시는 모두 설치된 `interop` 기준이다.

`auth login`의 기본 출력 경로는 `~/.local/share/ai-model-interop/jetbrains-oauth.json`이다. 동작은 다음과 같다.

- 부모 디렉터리가 없으면 `0700`으로 생성한다. 이미 있는 부모 디렉터리는 권한을 변경하지 않으며, 실행 사용자 소유가 아니거나 group/other 권한이 있으면 저장소 검증이 거부한다.
- OAuth 파일은 atomic 교체로 `0600` 파일에 저장한다.
- 기존 파일이 있으면 `--replace` 없이 거부한다. `--replace`를 주면 기존 파일을 읽지 않고 같은 디렉터리의 `jetbrains-oauth.json.backup-<UTC시각>` 형태 `0600` 파일로 옮긴 뒤 새 grant를 발급한다. 백업에도 refresh token이 들어 있을 수 있으므로 새 grant 동작을 확인한 후 운영자가 명시적으로 정리해야 한다.
- 브라우저 자동 열기를 기본으로 시도하고, 항상 승인 URL도 출력한다. headless 환경에서는 `--no-browser`로 자동 열기를 끈다.
- `--timeout SECONDS`는 브라우저 승인 대기 시간을 바꾼다. 기본값은 300초다.
- 코드 교환 후 access token이 JWT 형식인지 확인하고 `exp`, `aud`, `iss` claim을 검증한다. 서명은 로컬에서 별도 검증하지 않는다. 토큰은 redirect/proxy 없이 TLS로 받은 응답에서만 온다.
- `--probe`는 파일 저장 후 Grazie `HEAD /`로 upstream 도달성과 인증 수용 여부를 확인한다. 404를 포함한 2xx/3xx/4xx(401/403 제외) 응답은 healthy로 해석하고, 401/403은 `auth_ready=false`, 5xx나 연결 실패는 unhealthy로 해석한다. probe가 unhealthy면 종료 코드 2를 반환하지만 발급된 파일은 유지한다.
- access token, refresh token, authorization code를 출력하지 않는다. 에러 메시지에도 upstream 응답 본문이나 토큰 값을 넣지 않는다.

다른 경로를 쓰려면 모든 auth 명령에 같은 `--output`을 지정한다.

```sh
interop auth login --output /private/directory/oauth.json --replace --probe
interop auth status --output /private/directory/oauth.json
interop auth logout --output /private/directory/oauth.json --yes
```

`auth status`는 경로, 존재 여부, 정규 파일 여부, 파일과 부모 디렉터리의 mode/owner, `expires_at`, access/refresh token 존재 여부, `refresh_in_progress`, access token 만료 여부를 출력한다. 토큰 값은 출력하지 않는다. `auth logout --yes`는 로컬 OAuth 파일과 옆의 `.lock` 파일만 제거하며 백업 파일은 유지한다.

기존 `python -m openai_compatible_bridge.jetbrains_login --output ...` 호출도 호환성 유지용으로 계속 동작한다. 새 온보딩과 재발급에는 부모 디렉터리 생성, 기본 경로, `--replace`, `--probe`, 상태/로그아웃 명령이 있는 `interop auth ...`를 사용한다.

## 새 사용자 런북

### 1. 사전 조건

- 지원되는 macOS/Linux 사용자 계정과 `uv`가 있어야 한다.
- 저장소를 checkout하고 `uv sync --frozen`으로 의존성과 `.venv/bin/interop`를 만들 수 있어야 한다. 현재 shell에서는 저장소 루트에서 `export PATH="$PWD/.venv/bin:$PATH"`를 실행해 `interop`를 PATH에 둔다.
- 사용자가 자기 JetBrains Account로 승인할 수 있어야 한다. 다른 사람의 refresh token이나 Junie CLI 저장소를 복사하지 않는다.
- `junie.jetbrains.com`, `oauth.account.jetbrains.com`, `ingrazzio-cloud-prod.labs.jb.gg`에 HTTPS로 접근할 수 있어야 한다.
- 회사 MITM CA가 필요하면 `SSL_CERT_FILE` 또는 `SSL_CERT_DIR`를 먼저 설정한다. TLS 검증을 끄는 방법은 사용하지 않는다.

### 2. 로그인

로컬 브라우저가 있는 PC에서는 저장소 루트에서 다음을 실행한다.

```sh
interop auth login --probe
```

브라우저가 열리지 않거나 열 수 없는 환경이면 `--no-browser`를 추가한다. 출력된 URL을 사용자가 직접 열어 승인한다. CLI는 loopback callback이 열린 포트를 URL의 `redirect_uri`에 포함해 출력한다.

성공하면 다음 사항을 확인한다.

- 파일 경로는 기본적으로 `~/.local/share/ai-model-interop/jetbrains-oauth.json`이다.
- `export JETBRAINS_AI_OAUTH_FILE=...` 예시가 출력된다.
- `--probe`를 붙였다면 `healthy: yes`를 확인한다. probe만 실패하고 종료 코드 2가 나오면 파일은 남아 있으므로 네트워크/TLS 설정을 고친 뒤 `interop auth status`와 서비스 readiness로 다시 확인한다.

### 3. 서비스 환경변수 설정과 재시작

브리지를 실행하는 서비스 환경에 다음을 설정한다.

```sh
export JETBRAINS_AI_OAUTH_FILE="$HOME/.local/share/ai-model-interop/jetbrains-oauth.json"
```

shell에만 export하면 이미 실행 중인 서비스에는 적용되지 않는다. launchd plist, systemd unit, container/compose secret mount 등 실제 서비스를 시작하는 환경에 값을 넣고 운영 중인 supervisor로 재시작한다. 경로가 서비스 사용자의 home인지 확인하고, 다른 사용자로 실행되는 서비스에는 파일을 복사하지 말고 그 사용자 계정에서 별도 grant를 발급하는 것이 원칙이다.

Compose는 파일 하나만 bind mount하지 않는다. atomic 교체가 가능하도록 OAuth 파일이 있는 전용 writable 디렉터리를 컨테이너에 mount하고 컨테이너 내부 경로를 `JETBRAINS_AI_OAUTH_FILE`에 지정한다.

### 4. 검증

로컬 파일 상태를 확인한다.

```sh
interop auth status
```

다음을 본다.

- `mode: 0600`과 현재 사용자 owner
- `refresh_token: present`
- `refresh_in_progress: no`
- `expired`는 access token의 현재 시각 기준 만료 여부일 뿐이며, refresh token이 있으면 브리지가 만료 전에 자동 갱신한다.

브리지가 `127.0.0.1:8000`에서 실행 중이면 upstream probe까지 확인한다.

```sh
curl -sS 'http://127.0.0.1:8000/readyz?probe=jetbrains'
```

`jetbrains.healthy`와 `jetbrains.auth_ready`가 true인지 확인한다. 실제 서비스 주소가 다르면 URL을 바꾼다.

### 5. 재로그인과 `refresh_in_progress` 복구

갱신 실패, HTTP 401 `provider_auth_error`, 또는 `auth status`의 `refresh_in_progress: yes`는 자동 재시도하지 않는다. 새 grant로 교체한다.

```sh
interop auth login --replace --probe
```

custom 경로를 쓰는 경우 같은 `--output`을 명시한다. 명령은 기존 파일을 `0600` 백업으로 옮긴 뒤 새 파일을 쓴다. 브리지는 요청 시점에 파일을 다시 읽지만, 서비스 환경이나 운영 절차상 일관성을 위해 재시작 후 `/readyz?probe=jetbrains`로 확인한다. 복구 후 백업 파일에는 민감한 refresh token이 남아 있을 수 있으므로 필요 없는 백업은 운영자가 명시적으로 안전하게 제거한다.

## headless 새 PC: SSH 포트포워딩

CLI의 OAuth callback은 브라우저에서 직접 열 수 있도록 원격 PC의 `127.0.0.1`에만 바인드된다. 등록된 redirect URI는 `http://localhost:<port>`이고 포트는 `62345`부터 `62364`까지 중 첫 번째 사용 가능한 값이다. headless 원격 PC에서는 다음 순서를 사용한다.

1. 원격 PC에서 로그인을 시작한다.

   ```sh
   interop auth login --no-browser --probe
   ```

2. 출력된 승인 URL에서 `redirect_uri`의 포트를 확인한다. 예를 들어 `http://localhost:62345`이면 포트는 `62345`다.
3. 브라우저가 있는 로컬 PC의 다른 터미널에서 같은 포트를 원격 PC의 loopback으로 포워딩한다.

   ```sh
   ssh -N -L 62345:127.0.0.1:62345 user@remote-host
   ```

4. SSH 포워딩을 유지한 채 로컬 브라우저에서 원격 CLI가 출력한 전체 승인 URL을 열고 승인한다.
5. 원격 CLI가 성공 메시지를 출력하면 SSH 포워딩을 종료한다.

로컬 포트 번호를 바꾸면 안 된다. redirect URI에 등록된 포트와 callback 포트가 정확히 같아야 하므로, 예를 들어 로컬에서 `162345`를 쓰는 방식은 동작하지 않는다. 원격 CLI가 선택한 번호와 같은 로컬 포트가 비어 있어야 한다. 보통 첫 번째 포트는 `62345`이므로 그 번호가 로컬에서 사용 중이면 충돌하는 로컬 프로세스를 멈춰야 한다. CLI에는 callback 포트를 직접 고르는 옵션이 없으므로 양쪽에서 같은 번호를 비울 수 없으면 이 방식은 사용할 수 없다. SSH 포워딩을 만들 수 없는 headless 환경도 지원하지 않는다. refresh token을 다른 곳에서 복사해 오는 방법으로 우회하지 않는다.

## 파일 형식과 갱신 의미

생성한 파일 경로를 `JETBRAINS_AI_OAUTH_FILE`로 지정한다. 별도로 발급받은 호환 OAuth grant도 아래 형식으로 공급할 수 있다.

파일은 동일 사용자 소유 `0600`이어야 한다. 아래는 형식 예시이며 실제 자격 증명을 저장소, 환경변수, 로그 또는 명령행 인자에 넣지 않는다.

```json
{
  "token_url": "https://oauth.example.invalid/token",
  "client_id": "independent-client-id",
  "client_secret": "optional-client-secret",
  "refresh_token": "independently-issued-refresh-token",
  "access_token": "optional-current-access-token",
  "expires_at": 0
}
```

`expires_at`은 Unix epoch 초이며 없거나 유효하지 않으면 갱신한다. `client_secret`과 초기 `access_token`은 선택 사항이다. `client_secret`을 포함하면 form body에 전송한다. 서버 응답은 Bearer `access_token`, 양수 숫자 `expires_in`, 선택적 교체 `refresh_token`을 포함해야 한다. 만료 60초 전에 갱신하며, refresh 성공 시 이전 refresh token은 서버가 교체 토큰을 반환한 경우에만 교체된다. TLS HTTPS endpoint만 허용하고 리디렉션과 환경 proxy를 사용하지 않는다.

파일 경로를 `JETBRAINS_AI_OAUTH_FILE`에 지정한다. Compose에서는 별도 전용 writable 디렉터리를 컨테이너에 mount하고, 그 내부의 컨테이너 경로를 지정해야 한다. 파일 자체만 bind mount하면 atomic 교체가 불가능하다. 기존 compose는 이 비밀 디렉터리를 자동으로 mount하지 않는다.

## 동시성 및 장애

하나의 신뢰할 수 있는 로컬 파일시스템에서 동일 파일과 `.lock` 파일을 공유하는 프로세스끼리 `flock`으로 직렬화하고 잠금 안에서 파일을 다시 읽는다. 서로 다른 파일, 별도 호스트, `flock` 의미가 보장되지 않는 네트워크 파일시스템이나 독립 복제본 간 단일 작성자는 보장하지 않는다. 같은 grant를 그런 방식으로 배포하지 말고 하나의 갱신 소유자만 운영한다.

회전 응답 유실이나 프로세스 중단으로 이전 refresh token이 이미 무효화되었을 가능성을 막기 위해, 네트워크 요청 전에 `refresh_in_progress`를 디스크에 기록한다. 요청 실패, 응답 오류, 저장 실패 또는 중단 후 이 표시가 남으면 자동 재시도하지 않고 실패한다. 운영자는 독립 grant를 다시 발급하여 파일을 안전하게 교체해야 한다. 성공 응답을 받은 뒤 디스크에 안전하게 저장하기 전에 장애가 발생하면 새 토큰을 복구하지 못할 수 있다. 401 응답으로 요청을 자동 재전송하지 않는다.
