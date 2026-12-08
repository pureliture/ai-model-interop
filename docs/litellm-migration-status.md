# LiteLLM Migration Status

기준일: 2026-12-09

기준 코드: `origin/main` `01484c4` 및 `chore/litellm-wave5-cleanup` 정리 범위

## 1. 현재 판정

Wave 5는 **wholesale legacy flush가 아니라 safe finalization**이다. 이번 정리 범위에서는 production legacy 코드를 삭제하지 않는다. 삭제하지 않는 이유는 다음과 같다.

1. migration flag의 현재 기본값은 모두 off/empty이고, Wave 3 fallback은 아직 active product path다.
2. 새 LiteLLM 구현이 legacy request builder, parser, streaming helper, transform, metering 경계를 직접 재사용한다.
3. Foundry는 mock-only/not production-verified이며 cross-protocol LiteLLM 경로가 없다.
4. embeddings/rerank, tool binding, conversation state, auth/TLS, discovery, cost Decision C, Ollama repair는 LiteLLM이 대체하지 않는 제품 계약이다.

따라서 현재 안전한 Wave 5 삭제 slice는 없다. 이 문서는 runtime canary evidence가 아니라 현재 코드와 운영 설정의 status contract다.

## 2. Runtime flag matrix

truthy 값은 `1`, `true`, `yes`, `on`이다. boolean flag는 그 외 값을 false로 해석한다.

| Flag | 기본값 | 범위와 의미 | rollback |
|---|---|---|---|
| `LITELLM_NATIVE_RESPONSES` | false | JetBrains `openai_responses` 모델의 `POST /v1/responses`를 LiteLLM native passthrough로 보낸다. 이 변수가 설정되어 있으면 그 값이 우선하고, unset일 때만 legacy alias `LITELLM_CODEX_JETBRAINS`를 fallback으로 읽는다. | `false`로 설정하거나 변수와 legacy alias를 모두 제거한 뒤 재시작하면 legacy flattening 경로로 돌아간다. |
| `LITELLM_CODEX_JETBRAINS` | false | `LITELLM_NATIVE_RESPONSES`의 legacy 호환 alias. 새 변수가 unset인 경우에만 평가된다. 새 배포에서는 `LITELLM_NATIVE_RESPONSES`를 우선 사용한다. | 새 변수와 함께 제거하거나 `false`로 두면 off다. |
| `LITELLM_NATIVE_MESSAGES` | false | JetBrains `anthropic_messages` 모델의 `POST /v1/messages`를 LiteLLM native passthrough로 보낸다. | `false` 후 재시작하면 legacy Anthropic ingress 변환 경로로 돌아간다. |
| `LITELLM_CHAT_PROVIDERS` | empty | `/v1/chat/completions`의 provider별 LiteLLM opt-in CSV. `openai_compat`은 `openai_compatible`로 정규화된다. `all`은 `openai_compatible,ollama,vertex,jetbrains`만 확장한다. Foundry는 `all`에 포함되지 않으며, `all` 없이 CSV에 `foundry`를 명시한 경우만 켜진다. | empty 또는 `off`/`false`/`0`/`no`로 두면 모든 provider가 legacy chat transport를 사용한다. |
| `LITELLM_BRIDGE_RESPONSES` | false | native가 아닌 `POST /v1/responses`를 Wave 3 cross-protocol LiteLLM bridge로 보낸다. parity가 입증되지 않은 route는 `None`을 반환하고 legacy fallback으로 계속 진행한다. | `false` 후 재시작하면 모든 Responses cross-protocol 요청이 legacy 경로를 사용한다. |
| `LITELLM_BRIDGE_MESSAGES` | false | native가 아닌 `POST /v1/messages`를 Wave 3 cross-protocol LiteLLM bridge로 보낸다. parity가 입증되지 않은 route는 legacy fallback으로 계속 진행한다. | `false` 후 재시작하면 모든 Messages cross-protocol 요청이 legacy 경로를 사용한다. |

### `.env` / Compose precedence 주의

`.env.example`은 현재 제품 기본값을 드러내기 위해 `LITELLM_NATIVE_RESPONSES=false`를 명시한다. 이 파일을 그대로 복사한 `.env`에서는 새 변수가 설정된 상태이므로 legacy alias fallback이 아니라 `false`가 우선한다. legacy alias만 사용하려면 실제 `.env`에서 `LITELLM_NATIVE_RESPONSES` 줄을 제거하거나 주석 처리해야 한다.

`docker-compose.yml`은 nested default로 같은 precedence를 전달한다.

```yaml
LITELLM_NATIVE_RESPONSES: ${LITELLM_NATIVE_RESPONSES-${LITELLM_CODEX_JETBRAINS:-false}}
```

즉 Compose는 `LITELLM_NATIVE_RESPONSES`가 unset일 때만 `LITELLM_CODEX_JETBRAINS` 값을 사용하고, 둘 다 unset이면 현재 제품 기본값인 false를 유지한다. 이 설정은 기능을 자동으로 켜지 않는다. nested default는 Compose v2 interpolation을 사용하므로 Docker Compose v2.18+ 사용을 전제로 한다.

## 3. Provider별 상태

| Provider / endpoint | LiteLLM 상태 | legacy/custom 상태 |
|---|---|---|
| `openai_compatible` `/v1/chat/completions` | `LITELLM_CHAT_PROVIDERS`에 `openai_compatible` 또는 `openai_compat`이 있으면 native wrapper 사용 | legacy transport는 fallback으로 유지. SSRF-safe base URL resolver, secret/header policy는 KEEP다. |
| `openai_compatible` `/v1/responses`, `/v1/messages` | Wave 3 bridge가 지원하는 route는 해당 bridge flag로 사용 가능 | bridge off 또는 unsupported route는 legacy fallback을 사용한다. |
| `ollama` `/v1/chat/completions` | `LITELLM_CHAT_PROVIDERS=ollama` opt-in 시 native wrapper 사용 | structured-output repair, think/reasoning mapping, fail-closed postprocessor는 custom KEEP다. |
| `ollama` `/v1/responses`, `/v1/messages` | `response_format`과 reasoning이 없는 일부 route만 Wave 3 대상 | structured output/reasoning route는 의도적으로 fallback한다. repair orchestration은 KEEP다. |
| `vertex` `/v1/chat/completions` | `LITELLM_CHAT_PROVIDERS=vertex` opt-in 시 native wrapper 사용. generateContent와 openapiChatCompletions adapter가 있다 | registry, ADC/token, schema sanitizer, wire policy helper는 custom KEEP다. |
| `vertex` `/v1/responses`, `/v1/messages` | openapiChatCompletions는 non-stream만, generateContent는 streaming+tools가 아닌 경우만 Wave 3 대상 | streaming tool parity와 openapi streaming은 미해결이므로 fallback한다. |
| `vertex` `/v1/embeddings` | LiteLLM critical path 없음 | queue/backpressure/retry/batching/TLS/client ownership 때문에 custom KEEP다. |
| `vertex` `/v1/rerank` | global-only conditional 후보일 뿐 현재 flush 대상이 아니다 | non-global location과 `X-Goog-User-Project` 계약 때문에 custom KEEP다. |
| `jetbrains` `POST /v1/responses` | `openai_responses` protocol만 `LITELLM_NATIVE_RESPONSES`로 native passthrough 가능 | 다른 protocol과 cross-protocol route는 legacy 또는 Wave 3 범위다. xAI/openai cross-protocol은 blocker가 남아 있다. |
| `jetbrains` `POST /v1/messages` | `anthropic_messages` protocol만 `LITELLM_NATIVE_MESSAGES`로 native passthrough 가능 | 다른 protocol은 legacy 또는 Wave 3 범위다. auth/JWT/OAuth/TLS는 KEEP다. |
| `jetbrains` `/v1/chat/completions` | `LITELLM_CHAT_PROVIDERS=jetbrains` opt-in 시 native wrapper 사용 | request builder와 auth/policy helper는 legacy/thin adapter와 결합돼 있어 wholesale 삭제가 불가능하다. |
| `foundry` `/v1/chat/completions` | 구현은 있지만 mock-only/not production-verified다. `all`에는 포함되지 않고 `all` 없이 `LITELLM_CHAT_PROVIDERS=foundry`를 명시한 경우만 opt-in된다 | live 검증 부재와 Wave 3 cross-protocol 부재로 legacy transport를 KEEP한다. 새 LiteLLM 구현도 legacy `FoundryChatClient`, `ProtocolStream`, transform/usage/error helper를 재사용한다. |
| `foundry` `/v1/responses`, `/v1/messages` | Wave 3 cross-protocol LiteLLM transport 없음 | legacy만 사용한다. 삭제 금지다. |

## 4. KEEP 경계

다음은 Wave 5에서 삭제하지 않는다.

| KEEP 대상 | 이유 |
|---|---|
| `openai_compatible_bridge/providers/foundry.py` | mock-only/not production-verified이며 live evidence가 없다. 최신 LiteLLM Foundry 구현도 legacy client/helper를 재사용한다. |
| `openai_compatible_bridge/core/protocol_stream.py` | Foundry/JetBrains streaming과 LiteLLM normalizer가 `_reasoning_item` 등을 재사용한다. |
| `openai_compatible_bridge/core/transforms.py` | Foundry/JetBrains legacy transform과 LiteLLM normalizer가 공유한다. |
| `openai_compatible_bridge/responses_ingress.py` | Responses input parser, tool restore, namespace/custom tool contract은 Wave 3 thin custom boundary다. output serializer 일부만 장기 conditional 후보다. |
| `openai_compatible_bridge/anthropic_ingress.py` | Anthropic input validation/error/SSE/tool contract은 KEEP다. output serializer 일부만 장기 conditional 후보다. |
| `openai_compatible_bridge/core/tool_bindings.py` | collision-safe inverse binding, `additional_tools`, custom tool 복원은 thin custom parity 계약이다. |
| Wave 3 fallback route | unsupported route를 legacy로 돌리는 것은 현재 제품 동작이다. fallback을 제거하면 behavior change이므로 flush가 아니다. |
| Vertex embeddings/rerank custom stack | embeddings는 LiteLLM 1.111.1 client propagation 문제, rerank는 global-only 제약과 non-global demand 때문에 custom 유지다. |
| `core/conversation_state.py` | `previous_response_id`, `item_reference`, Gemini `thoughtSignature`, native call id replay에 필요하다. 인메모리 한계는 문서화 대상이지 삭제 대상이 아니다. |
| cost Decision C | JetBrains는 enterprise credit 계약으로 `subscription`/`nonbillable` bypass다. metered provider만 forecast/budget gate를 통과한다. ledger/admin API는 optional observability로 별도 제품 결정이 필요하다. |
| Junie discovery/model metadata | `/v1/models`, ACP capability, image/reasoning metadata 광고에 필요하다. |
| auth/OAuth/TLS/Junie login | LiteLLM이 운영 인증 경계나 회사 MITM CA 정책을 대체하지 않는다. |
| Ollama structured-output repair/postprocessor | LiteLLM 이관 대상이 아니라는 Wave 2 설계 결정이다. |

## 5. Canary와 future flush gate

현재 PR은 canary를 수행하지 않고 canary 조건만 고정한다. 향후 어떤 flag라도 default-on 또는 legacy 삭제로 승격하려면 최소한 다음 gate가 필요하다.

1. clean-env offline suite 통과:
   ```bash
   env -u LITELLM_NATIVE_RESPONSES -u LITELLM_NATIVE_MESSAGES -u LITELLM_CODEX_JETBRAINS -u LITELLM_CHAT_PROVIDERS -u LITELLM_BRIDGE_RESPONSES -u LITELLM_BRIDGE_MESSAGES uv run --frozen pytest -q --ignore=tests/test_remote_postgres_fixture.py --ignore=tests/test_cost_schema.py --ignore=tests/test_postgres_cost_repository.py --ignore=tests/test_async_cost.py --ignore=tests/test_cost_postgres_api.py
   ```
2. ambient canary env가 있는 shell에서도 같은 suite가 통과해야 한다. `tests/conftest.py`의 autouse isolation이 6개 migration flag를 test마다 snapshot/clear/restore한다.
3. 대상 endpoint/provider의 golden wire contract과 streaming event sequence가 legacy와 동일해야 한다.
4. cost/usage가 중복 기록되거나 누락되지 않아야 한다. JetBrains bypass는 의도된 동작이지만 metered provider가 우회되면 stop condition이다.
5. legacy fallback 진입이 예상된 unsupported route인지 분류돼야 한다. supported route의 fallback은 canary 실패다.
6. rollback 계획이 flag-off rollback인지 image/commit rollback인지 명시돼야 한다. legacy 코드를 삭제한 future flush 이후에는 flag-off rollback이 불가능하다.

## 6. Rollback 절차

현재 코드에서는 legacy가 삭제되지 않았으므로 routing rollback은 flag rollback이다.

1. `LITELLM_NATIVE_RESPONSES=false`, `LITELLM_NATIVE_MESSAGES=false`로 되돌린다.
2. `LITELLM_CHAT_PROVIDERS`를 empty 또는 `off`로 되돌린다. Foundry를 명시했다면 해당 토큰을 제거한다.
3. `LITELLM_BRIDGE_RESPONSES=false`, `LITELLM_BRIDGE_MESSAGES=false`로 되돌린다.
4. bridge process/container를 재시작한다.
5. cost/usage anomaly, streaming loss, unexpected fallback, upstream error shape 회귀가 있으면 canary를 중단하고 마지막 양호한 flag 조합으로 되돌린다.

주의: `.env`에 `LITELLM_NATIVE_RESPONSES`가 남아 있으면 legacy alias보다 우선한다. legacy alias로 rollback 상태를 재현하려면 새 변수를 제거/주석 처리하고 `LITELLM_CODEX_JETBRAINS`만 설정해야 한다.

Future flush에서 legacy를 실제로 삭제했다면 위 flag rollback은 유효하지 않다. 그 경우 rollback은 이전 image/commit으로 배포를 되돌리는 방식만 가능하며, 이는 flush 승인 시 별도로 동의해야 한다.

## 7. Wave 5 완료 조건

이번 safe finalization의 완료 조건은 다음이다.

- `.env.example`, `contracts/bridge-env-contract.json`, `docker-compose.yml`, `README.md`가 6개 migration flag와 Foundry opt-in 정책을 같은 의미로 설명한다.
- `tests/conftest.py`가 6개 migration flag를 각 테스트 전 snapshot/clear하고 후 restore한다.
- clean-env 및 ambient canary env에서 full offline suite가 통과한다.
- production legacy 파일과 planner가 지정한 dead-code 후보를 삭제하지 않는다.
- 실제 upstream 호출, `astra` 검증, 운영 서비스/plist/OAuth/`~/.codex/config.toml` 변경을 수행하지 않는다.

Wave 5 완료는 “legacy가 제거됐다”는 뜻이 아니다. **현재 제약에서 안전한 finalization은 ownership과 rollback 경계를 명확히 하고 테스트 오염을 제거하는 것**이다.
