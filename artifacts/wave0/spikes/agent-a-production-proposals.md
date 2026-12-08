# Agent A용 production 변경 제안 — Wave 0 spike 결과

이 문서는 제안서다. 이번 worktree에서 production code는 수정하지 않았다.

## 1. Provider-specific LiteLLM HTTP client/auth hook 도입

### 근거

- Anthropic native messages는 `use_bearer_for_custom_base=True`를 무시하고 `x-api-key`를 유지한다.
- Gemini는 기본적으로 `x-goog-api-key`를 보낸다.
- mock evidence에서는 custom `AsyncHTTPHandler` request hook으로 두 헤더를 안전하게 재작성할 수 있었다.

### 제안

`openai_compatible_bridge/core/litellm_clients.py`(신규) 또는 동등한 모듈에 provider-specific hook factory를 둔다.

필수 invariant:

- Anthropic/JetBrains messages:
  - outbound `x-api-key` 제거
  - `Authorization: Bearer <jwt>` 주입
  - 기존 JWT/secret는 로그/예외에 출력하지 않음
- Google proxy:
  - outbound `x-goog-api-key` 제거
  - `Authorization: Bearer <jwt>` 주입
  - `X-Free-Google-Api` 제품 정책 값 주입
- hook은 transport 생성이나 retry ownership을 가져가지 않는다.

테스트는 이번 Wave 0 mock harness를 golden wire-contract test로 승격할 수 있다.

## 2. Anthropic custom model registration/dispatch alias

### 근거

미등록 모델명 `anthropic/claude-jetbrains-custom-sonnet`는 `thinking`/`output_config`가 wire에서 제거됐다. 등록된 Claude 4.7/5 계열 이름은 adaptive thinking이 보존됐다.

### 제안

JetBrains upstream model명을 LiteLLM에 그대로 노출하지 말고, bridge-owned dispatch model을 중앙 registry에 등록한다.

최소 metadata 요구사항:

- provider/mode
- adaptive thinking capability
- native streaming capability(해당 route인 경우)
- supported endpoints
- upstream real model name 매핑

등록은 process-global mutable state이므로 idempotent하고 provider/model 충돌이 없는 이름 규칙이어야 한다.

## 3. Anthropic native streaming dependency/route 결정

### 근거

`litellm.anthropic_messages(..., stream=True)`는 mock transport 도달 전 `ModuleNotFoundError: orjson`으로 실패한다. 조사 중 `orjson` shim 다음에는 `backoff` 부재도 드러났다. 이는 streaming usage 수집의 hard blocker다.

### 제안

둘 중 하나를 명시적으로 결정한다.

1. dependency route:
   - `orjson`, `backoff` 및 나머지 import closure를 감사해 필요 최소 dependency만 추가한다.
   - `litellm[proxy]` 전체를 무조건 추가하는 것은 권장하지 않는다. 공격면/의존성이 크다.
2. architectural route:
   - LiteLLM streaming iterator/proxy pass-through import chain을 사용하지 않고, raw `httpx.Response`를 bridge-owned observer가 직접 읽는다.
   - non-stream처럼 Rust/native route의 transport hook만 사용하되 byte stream ownership은 bridge가 유지한다.

어떤 route든 golden test는 `message_start` + `message_delta` usage, disconnect, missing usage, malformed event를 포함해야 한다.

## 4. Native Responses registration을 중앙 provider registry로 이동

### 근거

`openai_like` native responses streaming은 등록되지 않은 상태에서 `LiteLLMUnknownProvider`다. `supports_native_streaming=True`와 `supported_endpoints=["/v1/responses"]`를 등록하면 custom client propagation과 `stream:true` wire 전송이 확인됐다.

### 제안

현재 `_ensure_native_streaming_model_registration()` 류의 지역 등록을 multi-provider registry로 승격한다. registry는 다음을 소유한다.

- dispatch model 이름
- provider endpoint capability
- native vs bridge mode
- streaming byte ownership 정책
- auth hook factory 연결

## 5. Embedding client propagation 우회 또는 upstream patch

### 근거

Pinned LiteLLM source에서:

- `VertexEmbedding.embedding(... aembedding=True)`은 `self.async_embedding(...)` 호출에 `client`를 전달하지 않는다.
- `GoogleBatchEmbeddings.batch_embeddings(... aembedding=True)`은 `self.async_batch_embeddings(...)` 호출에 `client`를 전달하지 않는다.

이는 TLS/proxy/auth/cost-aware custom handler를 embeddings에서 사용할 수 없게 만든다.

### 제안

단기 production 대응은 둘 중 하나다.

1. public `litellm.aembedding` 대신 provider-specific direct async implementation/internal method을 호출해 `client`를 명시적으로 전달한다.
2. LiteLLM upstream patch를 만들고 pin bump로 흡수한다. patch는 단순히 `client=client` forwarding이어야 한다.

monkeypatch는 production에 사용하지 않는다.

## 6. OpenAI chat-completions adapter는 Wave 3 범위에서 분리

### 근거

Anthropic messages를 OpenAI chat-completions로 강제한 경우 custom `AsyncHTTPHandler`가 transport까지 도달하지 못하고 `api_key` 관련 `InternalServerError`가 발생했다. 별도 조사에서는 OpenAI-compatible streaming path가 bare handler에 맞지 않는 call shape도 드러났다.

### 제안

- Wave 1 direct native 범위에 이 adapter를 포함하지 않는다.
- Wave 3 cross-protocol parity 작업에서 OpenAI client-compatible wrapper 또는 thin direct HTTP adapter를 별도 설계한다.
- parity gate 없이 LiteLLM adapter로 교체하지 않는다.

## 7. Cost Decision C의 JetBrains 기본 classification

### 근거

cost tracking 활성화 + JetBrains billing env 누락 시 현재는 `CostConfigError`다. 이는 503로 표면화될 수 있다. 계획 v2 요구와 다르다.

### 제안

`core/async_cost.py` billing composition에 제품 기본값을 추가한다. 의미론 예시:

```python
billing = {"jetbrains": "subscription", **_billing_config(source)}
```

operator override 허용 여부는 제품 결정이 필요하다. 어느 쪽이든 다음 regression test를 고정한다.

- env에 JetBrains가 없어도 `before_attempt("jetbrains") is None`
- metered provider만 reservation
- unknown은 fail-closed
- disabled default는 변화 없음

## 8. Tool/namespace parity adapter는 LiteLLM raw flattening을 그대로 채택하지 않음

### 근거

LiteLLM은 대부분의 machinery를 갖고 있지만 다음 차이가 있다.

- upstream 노출명: raw `{namespace}__{tool}`
- 현재 브리지: collision-safe hashed `stable_exposed_name`
- namespaced `tool_choice`: LiteLLM이 flattened name으로 변환하지 않음

### 제안

Wave 3에서 필요하면 LiteLLM 위에 thin parity adapter를 둔다. adapter 책임:

1. logical `(kind, namespace, name)` → collision-safe exposed name 생성
2. request tools와 `tool_choice`를 같은 exposed name으로 일관 변환
3. response/streaming item을 reverse map으로 원래 namespace/name에 복원
4. custom tool arguments `content` ↔ Responses `input` 변환 유지
5. collision, same bare name across namespaces, default namespace 케이스를 golden fixture로 고정

LiteLLM의 built-in restore map만으로는 현재 브리지 계약을 유지할 수 없다.

## 9. Vertex rerank는 global-only constraint를 제품 contract에 명시

### 근거

custom client와 Bearer는 전파되지만 URL은 `locations/global`로 hardcoded됐다. 또한 token/project resolution이 필요하다.

### 제안

- rerank가 global-only라면 문서/설정/테스트에 명시한다.
- regional rerank가 필요하면 LiteLLM upstream patch 또는 thin direct implementation이 필요하다.
- ADC 대신 JetBrains/Foundry auth를 쓰려면 별도 credential adapter가 필요하다.
