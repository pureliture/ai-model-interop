# Wave 0 Verification

생성 시각: 2026-12-08T08:05Z (로컬 실행 기준)

## 실행 결과

| command | result | notes |
|---|---:|---|
| `uv run --frozen pytest tests/test_wave0_*.py -q` | **31 passed** | Wave 0 artifact/contract/behavior guard 전체 |
| `uv run --frozen pytest tests/test_litellm_responses.py tests/test_tool_bindings.py tests/test_responses_namespaces.py tests/test_responses_ingress.py tests/test_anthropic_ingress.py tests/test_responses_namespace_route.py tests/test_stream_usage.py -q` | **85 passed** | 기존 Responses/tool/namespace/streaming 관련 스위트 |
| `uv run --frozen pytest tests/ -q --ignore=tests/test_async_cost.py --ignore=tests/test_cost_postgres_api.py --ignore=tests/test_cost_schema.py --ignore=tests/test_postgres_cost_repository.py --ignore=tests/test_remote_postgres_fixture.py` | **1167 passed** | PostgreSQL fixture 필요 모듈을 제외한 전체 스위트 |
| `uv run --frozen pytest tests/ -q` | 1192 passed, 68 errors | 68 errors는 모두 `ATLAS_TEST_PG_DSN` 부재로 fixture setup에서 발생. 코드 failure가 아니며 DSN은 출력/기록하지 않음 |

## 범위

- mock/fixture 기반 unit test만 실행했다.
- 실제 Grazie/Foundry/Vertex/Ollama upstream 호출은 실행하지 않았다.
- `astra` 검증은 실행하지 않았다.
- 운영 서비스, plist, OAuth, `~/.codex/config.toml`은 변경하지 않았다.

## Warning

- `starlette.testclient`의 `anyio.abc.BlockingPortal` deprecation warning 1종과 LiteLLM 내부 pydantic `ReadOnly` TypedDict warning들이 있다. 기존 테스트에서도 동일하게 발생하며 Wave 0 failure 원인은 아니다.
