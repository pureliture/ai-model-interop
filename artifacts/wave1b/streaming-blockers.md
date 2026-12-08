# Wave 1B streaming blocker evidence

생성 시각: 2026-12-08 (로컬 mock/unit 검증)

범위: LiteLLM 1.111.1 기준 Spike A streaming/custom model registration, native Responses streaming observer, Spike B Google proxy auth hook. 실제 Grazie/Foundry/Vertex/Ollama upstream은 호출하지 않았다. `jetbrains:gpt-6-astra`도 검증하지 않았다. 모든 자격증명은 placeholder다.

## Dependency 결정

**결정: `orjson`과 `backoff`를 runtime dependency로 추가한다.**

- pin: `orjson>=3.13.0,<4`, `backoff>=2.2.1,<3`; lock은 `orjson==3.13.0`, `backoff==2.2.1`에 고정됐다.
- LiteLLM 1.111.1의 native Anthropic streaming import chain은 `streaming_iterator.py`가 proxy pass-through logging을 import하고, 그 경로가 `orjson`을 요구한다. `orjson`만 있으면 다음 proxy import chain에서 `backoff`가 필요하다. 두 패키지를 추가한 환경에서는 mock transport까지 도달하고 SSE bytes를 반환했다.
- `litellm[proxy]` 전체는 prisma/scheduler/sso 등 불필요한 운영 표면을 추가하므로 채택하지 않았다.
- lazy fallback은 streaming parser/cancellation/usage 책임을 bridge가 다시 소유하게 만들어 LiteLLM data-plane 이관 목표와 충돌한다. 단, authoritative downstream bytes와 cost usage는 계속 bridge-owned raw response observer가 담당한다.
- Python 호환성: 같은 locked version을 Python 3.12.13/3.13.13 isolated target에 설치해 `import orjson, backoff`를 확인했다. 현재 project interpreter는 3.14.9이며 orjson metadata도 3.12/3.13/3.14를 지원한다.
- `uv lock && uv sync --frozen` 완료.

## 판정 요약

| 항목 | 판정 | evidence |
|---|---|---|
| Spike A native Anthropic Messages streaming dependency | **PASS** | `tests/test_wave1b_spike_a_anthropic_streaming.py::test_optional_dependency_closure_allows_public_streaming_route_to_reach_transport` — public `litellm.anthropic_messages(stream=True)`가 mock transport에 도달하고 `message_start`/`message_delta` SSE bytes를 읽는다. |
| Spike A streaming usage | **PASS** | 같은 파일의 byte-exact streaming 테스트 — downstream bytes는 upstream과 동일하고 `message_start.usage.input_tokens=11` + `message_delta.usage.output_tokens=7`에서 `NormalizedUsage(prompt=11, completion=7, total=18)`가 정확히 1회 기록된다. |
| Spike A streaming cancellation | **PASS** | terminal 전 취소 시 usage는 `[None]`으로 기록되고 upstream byte stream은 close된다. |
| custom model / adaptive thinking | **PASS** | 등록 전 `thinking`/`output_config` drop을 재확인하고, `ensure_anthropic_adaptive_model_registered` 후 같은 custom model명이 두 필드와 upstream real model명을 유지한다. registration은 idempotent하다. |
| native Responses streaming | **PASS** | `tests/test_wave1b_native_responses_streaming.py` — model-cost entry를 제거해도 streaming route가 self-register하고 `/v1/responses`로 전송된다. `_ObservedStreamingResponse` spy가 실제 경로에서 생성되며 bytes가 byte-exact하고 terminal usage `3/2/5`가 1회 기록된다. terminal 전 cancellation은 `[None]` + upstream close다. |
| Spike B Google auth hook | **PASS** | `tests/test_wave1b_spike_b_google_auth.py` — bearer와 jwt mode 모두 `x-goog-api-key` 제거, `Authorization: Bearer ...` 또는 `Grazie-Authenticate-JWT` 주입, `X-Free-Google-Api: true` 주입, ADC 미호출, `/models/{model}:generateContent` URL을 확인한다. hook 주입은 `extra_headers`가 아니라 `MeteredLiteLLMHTTPHandler` request hook이 담당한다. |

## 적용한 production 변경

- `core/litellm_http.py`: `MeteredLiteLLMHTTPHandler`에 `inject_headers`를 추가했다. request hook이 stale auth header를 제거한 뒤 provider auth material을 최종 wire header로 주입한다.
- `core/litellm_registry.py`: upstream 실제 모델명 key에 capability metadata를 idempotent하게 보강하는 `ensure_capability_registered`를 추가했다. 기존 cost-map row는 유지하고 capability만 merge한다.
- `litellm_anthropic.py`: JetBrains Anthropic native registration, Bearer/JWT Grazie auth hook, adaptive-thinking capability registration, non-stream/stream 실행 primitive를 추가했다. streaming은 LiteLLM stream object가 아니라 handler가 보관한 raw `httpx.Response`를 observer로 읽는다.
- `litellm_google.py`: JetBrains Google generateContent registration/auth hook/execution primitive를 추가했다. explicit `api_key`로 ADC를 피하고 최종 wire auth는 bridge request hook이 주입한다.
- `litellm_responses.py`: native Responses non-stream도 model registration을 ensure하고, auth header 최종 주입을 harness hook으로 이동했다.
- `providers/jetbrains.py`: OAuth/static token 해석을 `effective_jetbrains_token`으로 공용화했다.

## 테스트 결과

| command | result |
|---|---:|
| `uv run --frozen pytest -q tests/test_wave1b_spike_a_anthropic_streaming.py tests/test_wave1b_native_responses_streaming.py` | **7 passed** |
| `uv run --frozen pytest -q tests/test_wave1b_spike_b_google_auth.py tests/test_wave0_spike_b_google_proxy.py` | **4 passed** |
| `uv run --frozen pytest -q tests/test_wave0_spike_a_anthropic_messages.py tests/test_wave0_spike_b_google_proxy.py tests/test_wave0_spike_c_client_matrix.py tests/test_wave0_spike_d_streaming_cancellation.py` | **20 passed** |
| CI-equivalent offline suite: `uv run --frozen pytest -q --ignore=tests/test_remote_postgres_fixture.py --ignore=tests/test_cost_schema.py --ignore=tests/test_postgres_cost_repository.py --ignore=tests/test_async_cost.py --ignore=tests/test_cost_postgres_api.py` | **1227 passed, 123 warnings** |

경고는 기존 LiteLLM/Pydantic schema warning과 Starlette deprecation warning이다. streaming dependency를 추가한 뒤 LiteLLM proxy pass-through module이 import되면서 일부 LiteLLM TypedDict warning이 추가로 노출되지만 failure는 없다.

## Wave 0 test 변경 메모

Wave 0 artifact 파일은 수정하지 않았다. 다만 dependency 선언으로 blocker가 해소됐으므로 `tests/test_wave0_spike_a_anthropic_messages.py`의 streaming test는 더 이상 `ModuleNotFoundError`를 기대하지 않고 mock transport 도달과 SSE event 수신을 검증하도록 갱신했다. 이는 계약 약화가 아니라 해소된 blocker를 regression으로 고정한 변경이다.

## 남은 blocker / Wave 1 권장 범위

- embedding async `client=` propagation gap과 forced OpenAI chat-completions adapter gap은 여전히 Wave 1 범위 밖이다.
- namespaced `tool_choice`/collision-safe alias parity와 custom tool `input`/`content` parity는 Wave 3 gate로 남는다.
- Vertex rerank는 `locations/global` hardcoded 제약이 남아 있다.
- 이번 변경은 blocker 해소와 reusable primitive까지다. `/v1/messages` public ingress에 `LITELLM_NATIVE_MESSAGES` flag를 연결하고 JetBrains/Foundry 실제 routing/state/error 계약을 통합하는 작업은 Wave 1 본편에서 진행해야 한다.
- Foundry Google/Anthropic registration은 아직 추가하지 않았다. Wave 1에서 Foundry auth material과 URL derivation을 같은 registry 계약으로 확장해야 한다.
