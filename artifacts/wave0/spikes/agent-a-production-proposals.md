# Agent A용 production 변경 제안 — PR #85 통합 후 갱신

이 문서는 제안서다. 본 branch에서는 production code를 수정하지 않았다. PR #85 merge 이후 초기 spike 제안 중 일부는 이미 production에 반영됐으므로, 아래에서 **반영됨 / 부분 반영 / 미해결**을 구분한다.

## 상태 요약

| 제안 영역 | 상태 | 현재 판단 |
|---|---|---|
| provider-neutral LiteLLM HTTP harness | **부분 반영** | `core/litellm_http.py`의 `MeteredLiteLLMHTTPHandler`, `strip_headers`, `before_metered_attempt`, `_ObservedStreamingResponse`가 main에 있다. 현재는 JetBrains OpenAI Responses registration 중심이다. |
| central model/provider registry | **부분 반영** | `core/litellm_registry.py`와 JetBrains OpenAI Responses registration이 있다. Anthropic native, Google proxy, embedding/rerank 등 나머지 provider는 확장 필요하다. |
| JetBrains cost subscription 기본값 | **반영됨** | `core/cost_policy.py`의 product default가 main에 있다. 추가 제안 불필요. |
| Anthropic adaptive thinking registration | **미해결** | LiteLLM 미등록 커스텀 모델명은 여전히 `thinking`/`output_config`를 유실한다. |
| Anthropic streaming dependency/route | **미해결** | LiteLLM 1.111.1 base env에서는 streaming이 `orjson`/`backoff` optional chain에 막힌다. |
| embedding client propagation | **미해결** | LiteLLM pinned source의 async embedding 호출들은 여전히 `client`를 버린다. |
| forced OpenAI chat-completions adapter | **미해결** | bare `AsyncHTTPHandler`로 transport에 도달하지 못한다. Wave 3 이전 범위에 넣지 않아야 한다. |
| tool/namespace parity | **미해결** | LiteLLM machinery는 있으나 namespaced `tool_choice`와 legacy collision-safe alias parity가 실패다. |
| Vertex rerank global-only | **미해결/계약 명시 필요** | custom client는 통하지만 URL은 `locations/global` hardcoded다. |

## 1. Provider-specific auth hook — 부분 반영, multi-provider 확장 필요

PR #85는 공용 harness를 추가했다.

- `strip_headers(headers, names)`가 `authorization`, `x-api-key`, `x-goog-api-key`를 case-insensitive로 제거한다.
- `MeteredLiteLLMHTTPHandler`가 request hook에서 provider별 strip과 cost admission을 수행한다.
- JetBrains OpenAI Responses auth hook은 Bearer 여부에 따라 stale auth header를 제거한다.

남은 production 작업:

1. 이 harness를 Anthropic native와 Google proxy registration에도 재사용한다.
2. provider별 required injected headers를 registry의 `LiteLLMAuthMaterial` 계약으로 명시한다.
   - Anthropic/JetBrains: outbound `x-api-key` 제거 후 Bearer JWT
   - Google proxy: outbound `x-goog-api-key` 제거 후 Bearer JWT + `X-Free-Google-Api`
3. secret는 로그/예외에 출력하지 않는다.

## 2. Anthropic adaptive thinking registration — 여전히 필요

Spike A evidence는 그대로다.

- 등록된 Claude 4.7/5 계열 이름은 adaptive thinking과 `output_config.effort`가 보존됐다.
- 미등록 `anthropic/claude-jetbrains-custom-sonnet`는 두 필드가 모두 drop됐다.

제안:

- Anthropic native registration을 `LiteLLMEndpointRegistry`에 추가할 때 upstream real model name과 bridge dispatch model을 분리한다.
- registration metadata에 `supports_adaptive_thinking`을 명시한다.
- JetBrains가 노출하는 임의 public model명을 그대로 LiteLLM 모델명으로 사용하지 않는다.

## 3. Anthropic streaming dependency/route — hard blocker 유지

현재도 LiteLLM streaming route는 base dependency만으로 실패한다.

- 첫 failure: `ModuleNotFoundError: orjson`
- `orjson`을 shim하면 다음으로 `backoff` 부재가 드러남

제안은 둘 중 하나를 명시적으로 결정하는 것이다.

1. 최소 dependency closure를 감사해 `orjson`, `backoff` 등 필요한 것만 추가한다. `litellm[proxy]` 전체 추가는 비권장.
2. LiteLLM streaming iterator import chain에 의존하지 않고, PR #85의 `_ObservedStreamingResponse`가 raw `httpx.Response`를 읽는 구조를 유지한다.

어떤 경우든 `message_start`/`message_delta` usage, missing usage, malformed event, disconnect/cancellation golden test가 필요하다.

## 4. Central registry — 반영됐지만 확장 필요

PR #85의 registry는 이미 다음을 제공한다.

- bridge-local `bridge-*` dispatch model namespace
- `supported_endpoints`, `native_streaming`, `supports_adaptive_thinking` metadata
- idempotent model registration/reload recovery
- provider별 auth/client/error/cost policy attachment

남은 작업은 JetBrains OpenAI Responses 외 provider를 이 계약으로 확장하는 것이다. Wave 1에서는 direct native route만 등록하고, cross-protocol adapter는 Wave 3 gate 전까지 등록하지 않는 편이 안전하다.

## 5. Embedding client propagation — LiteLLM upstream gap 유지

Pinned LiteLLM source 기준:

- `VertexEmbedding.embedding(... aembedding=True)`은 `self.async_embedding(...)`에 `client`를 넘기지 않는다.
- `GoogleBatchEmbeddings.batch_embeddings(... aembedding=True)`은 `self.async_batch_embeddings(...)`에 `client`를 넘기지 않는다.

제안:

- production monkeypatch는 사용하지 않는다.
- 단기에는 provider-specific direct async implementation/internal method에서 `client`를 명시하거나, LiteLLM upstream patch 후 pin bump로 흡수한다.

## 6. Forced OpenAI chat-completions adapter — Wave 1에서 제외 유지

Spike C evidence상 custom `AsyncHTTPHandler`가 transport까지 도달하지 못하고 `api_key` 관련 `InternalServerError`가 발생했다. 별도 조사에서는 OpenAI-compatible streaming call shape도 bare handler와 맞지 않았다.

제안:

- Wave 1 direct native 범위에 포함하지 않는다.
- Wave 3에서 OpenAI client-compatible wrapper 또는 thin direct HTTP adapter로 별도 설계한다.

## 7. Cost Decision C — 반영 완료

PR #85에서 `jetbrains=subscription` product default가 구현됐다. 본 branch의 `tests/test_wave0_cost_decision_c.py`는 이제 missing/empty/malformed/invalid billing JSON에서 JetBrains bypass를 검증한다.

이 항목은 추가 production 변경이 필요하지 않다. regression만 유지하면 된다.

## 8. Tool/namespace parity — 여전히 Wave 3 blocker

LiteLLM은 많은 machinery를 제공하지만 현재 브리지 parity는 아니다.

- LiteLLM upstream 노출명: raw `{namespace}__{tool}`
- 현재 브리지: collision-safe hashed `stable_exposed_name`
- LiteLLM namespaced `tool_choice`: flattened upstream name으로 변환되지 않음

제안:

1. logical `(kind, namespace, name)` → collision-safe exposed name을 만든다.
2. tools와 `tool_choice`를 같은 exposed name으로 변환한다.
3. response/streaming item을 reverse map으로 원래 namespace/name으로 복원한다.
4. custom tool `content` ↔ Responses `input` mapping을 유지한다.
5. collision, same bare name across namespaces, default/non-default namespace, conversation state를 golden fixture로 고정한다.

이 gate를 통과하기 전에는 legacy thin tool binding을 삭제하지 않는다.

## 9. Vertex rerank — 계약 명시 필요

- custom client/Bearer 전파는 확인됐다.
- 그러나 URL은 `locations/global` hardcoded다.
- token/project resolution도 필요하다.

global-only가 제품 계약이면 문서와 테스트에 명시한다. regional rerank가 필요하면 upstream patch 또는 thin direct implementation이 필요하다.
