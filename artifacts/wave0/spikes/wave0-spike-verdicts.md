# Wave 0 Spike A~E verdicts — LiteLLM 1.111.1

실행 환경: `uv run --frozen pytest tests/test_wave0_*.py -q`, mock transport only. 실제 Grazie/Foundry/Vertex/Ollama/astra 호출 없음. 비밀 값은 모두 placeholder다.

현재 테스트 결과: 통합된 `tests/test_wave0_*.py` 기준 **82 passed**, CI-equivalent offline suite 기준 **1218 passed**다. 경고는 LiteLLM/Pydantic 스키마 경고이며 spike 판정을 바꾸지 않는다.

이 문서는 PR #85(code harness/registry)와 PR #86(evidence baseline)을 main에 merge한 뒤에도 LiteLLM 1.111.1 자체의 spike 판정이 유지되는지 확인한 결과다. PR #85는 공용 harness/registry와 Cost C product default를 구현했지만, 아래 LiteLLM intrinsic gap들은 그대로다.

## 한 줄 판정

| Spike | 판정 | 핵심 이유 |
|---|---|---|
| A. Direct Anthropic Messages passthrough | **FAIL** | non-stream/auth/adaptive thinking은 조건부로 가능하지만, streaming public/native Python 경로가 base dependency만으로 `orjson` import에 실패한다. 미등록 커스텀 모델명은 adaptive thinking 필드를 유실한다. |
| B. Foundry/JetBrains Google proxy | **PASS (조건부)** | custom URL `:generateContent`와 custom client 전파는 확인됐다. 명시적 `api_key` 경로에서는 ADC가 호출되지 않았다. 단 기본은 `x-goog-api-key`를 그대로 보내므로 proxy용 request hook이 필수다. |
| C. `client=` propagation matrix | **FAIL** | native responses, responses→chat(Anthropic), Anthropic native, Anthropic→Gemini adapter, rerank는 전파된다. 그러나 embedding async 경로는 client를 버리고, OpenAI chat-completions adapter는 custom `AsyncHTTPHandler`로 transport까지 도달하지 못한다. |
| D. Streaming cancellation/usage | **PASS (현재 브리지 observer 기준)** | `_ObservedStreamingResponse`가 byte passthrough, terminal usage 1회 기록, missing usage 미합성, disconnect/cancellation 시 no-usage 기록과 upstream close를 만족한다. LiteLLM이 반환하는 parsed stream 자체는 byte-preserving passthrough가 아니다. |
| E. Tool/namespace/custom tool parity | **FAIL** | flatten/restore, `additional_tools` hoist, custom `content`→`input`, canonical streaming tool event sequence는 상당 부분 동작한다. 그러나 namespace `tool_choice`가 upstream flattened name으로 변환되지 않고, LiteLLM의 raw `{namespace}__{tool}` 노출명은 현재 브리지의 collision-safe hashed alias와 다르다. Wave 3 gate를 통과하지 못한다. |

---

## Spike A — Direct Anthropic Messages passthrough

### PASS로 확인된 부분

`tests/test_wave0_spike_a_anthropic_messages.py`

1. `test_nonstream_messages_custom_client_can_rewrite_auth_and_preserves_adaptive_thinking`
   - custom `AsyncHTTPHandler`가 실제 transport까지 사용됐다.
   - URL: `{api_base}/v1/messages`.
   - request hook에서 `x-api-key`를 제거하고 `Authorization: Bearer test-jwt`를 주입할 수 있었다.
   - `thinking={"type":"adaptive"}`와 `output_config={"effort":"xhigh"}`가 wire body에 보존됐다.
   - non-stream response의 `usage.input_tokens`/`usage.output_tokens`가 파싱됐다.

2. `test_builtin_bearer_flag_is_not_honored_on_native_messages_route`
   - `use_bearer_for_custom_base=True`를 전달해도 native messages route는 여전히 `x-api-key`를 보내고 `Authorization`을 만들지 않았다.
   - 따라서 Bearer/JWT 전환은 LiteLLM flag에 의존할 수 없고 bridge-owned client hook이 필요하다.

### FAIL/blocker

1. `test_streaming_messages_public_route_fails_before_transport_without_optional_proxy_dependencies`
   - streaming `litellm.anthropic_messages(..., stream=True)`는 mock transport에 도달하기 전 `ModuleNotFoundError: No module named 'orjson'`로 실패한다.
   - 조사 중 `orjson`을 임시 shim하면 다음 import chain에서 `backoff` 부재도 드러났다. 따라서 단일 dependency 추가로 해결된다고 단정할 수 없다.
   - 이 상태에서는 `message_start`/`message_delta` 기반 streaming usage 수집을 검증할 수 없다.

2. `test_unregistered_custom_model_name_drops_adaptive_thinking_fields`
   - 등록되지 않은 `anthropic/claude-jetbrains-custom-sonnet` 이름은 `thinking`과 `output_config`가 wire body에서 모두 제거됐다.
   - JetBrains/프록시 커스텀 모델명을 그대로 쓰면 adaptive thinking이 유실된다. dispatch alias 또는 model registration이 필수다.

### 결론

Direct Anthropic non-stream은 hook과 model registration을 전제로 이관 가능성이 있다. 그러나 streaming이 현재 dependency set에서 동작하지 않으므로 Spike A 전체는 **FAIL**이다.

---

## Spike B — Foundry/JetBrains Google proxy

`tests/test_wave0_spike_b_google_proxy.py`

### PASS

1. `test_gemini_custom_base_uses_generate_content_and_request_hook_rewrites_proxy_auth`
   - URL: `https://google-proxy.test/google/models/gemini-2.5-flash:generateContent`.
   - custom client가 사용됐다.
   - request hook에서 `x-goog-api-key`를 제거하고 `Authorization: Bearer test-jwt`, `X-Free-Google-Api: true`를 주입할 수 있었다.
   - `google.auth.default`를 호출하면 실패하도록 monkeypatch했음에도 명시적 `api_key` 경로는 통과했다. 즉 이 경로에서는 ADC lookup이 필요하지 않았다.

2. `test_gemini_default_auth_shape_leaks_google_api_key_header_without_rewrite`
   - hook이 없으면 `x-goog-api-key: placeholder-google-key`가 그대로 전송된다.
   - 이는 예상된 LiteLLM 기본 wire shape지만 JetBrains/Foundry proxy에는 맞지 않으므로 production hook이 필요하다.

### 결론

요구된 proxy auth는 custom client hook으로 만들 수 있다. 다만 LiteLLM 기본값 그대로는 안 되므로 **PASS(조건부)**다.

---

## Spike C — `client=` propagation matrix

`tests/test_wave0_spike_c_client_matrix.py`

| Route | Evidence | 판정 | 비고 |
|---|---|---|---|
| native Responses non-stream | `test_native_responses_nonstream_uses_custom_client_headers_and_base` | PASS | `/v1/responses`, Bearer, extra header, extra_body overlay 확인 |
| native Responses streaming | `test_native_responses_stream_registered_route_uses_custom_client_and_sends_stream_flag` | PASS | `register_model(... supports_native_streaming=True ...)` 필요. 반환 stream은 parsed event며 byte passthrough는 bridge가 raw response를 읽어야 함 |
| Responses→chat bridge → Anthropic native | `test_responses_to_chat_bridge_against_anthropic_native_uses_custom_client` | PASS | `/v1/messages` 도달, `x-api-key` 전송 |
| Anthropic native messages | `test_anthropic_native_messages_uses_custom_client` | PASS | custom client transport 도달 |
| Anthropic→chat adapter → Gemini | `test_anthropic_to_chat_adapter_against_gemini_uses_custom_client` | PASS | `:generateContent` 도달, response가 Anthropic message dict로 변환됨 |
| Anthropic→forced OpenAI chat-completions adapter | `test_forced_openai_chat_completions_adapter_does_not_reach_transport_with_custom_async_handler` | FAIL | custom `AsyncHTTPHandler`로 transport 도달 전 `api_key` 관련 `InternalServerError` |
| Vertex/Gemini embedding async paths | `test_public_vertex_embedding_path_drops_client_before_async_embedding_statically` | FAIL | pinned source에서 `self.async_embedding(...)`과 `self.async_batch_embeddings(...)` 모두 `client` keyword를 전달하지 않음 |
| Vertex rerank | `test_vertex_rerank_uses_custom_client_but_hardcodes_global_location` | PASS (제한) | custom client/Bearer 사용. 그러나 URL은 `locations/global` hardcoded이고 credentials/token resolution 필요 |

### 결론

Section 1.5 matrix 전체가 충족되지 않는다. 특히 embedding은 명확한 LiteLLM upstream propagation gap이다. OpenAI chat-completions adapter도 custom `AsyncHTTPHandler` 계약과 맞지 않는다. Spike C는 **FAIL**이다.

---

## Spike D — Streaming cancellation/usage

`tests/test_wave0_spike_d_streaming_cancellation.py`

### PASS

1. `test_full_stream_passes_bytes_unchanged_extracts_terminal_and_records_usage_once`
   - downstream bytes가 upstream bytes와 정확히 같다.
   - `response.completed` terminal response가 추출된다.
   - usage는 정확히 1회만 기록된다.

2. `test_client_disconnect_marks_stream_failed_records_no_usage_and_closes_upstream`
   - client disconnect/early generator close 시 failed로 간주한다.
   - usage는 `None`으로 1회 기록된다.
   - upstream stream은 close된다.

3. `test_consumer_cancellation_records_no_usage_and_closes_upstream`
   - consumer task cancellation도 no-usage 기록과 upstream close를 유발한다.

4. `test_missing_terminal_usage_is_not_synthesized`
   - terminal event는 있어도 usage가 없으면 `None`을 기록한다. usage를 합성하지 않는다.

5. `test_incomplete_terminal_usage_is_retained_when_valid`
   - 유효한 `response.incomplete` terminal usage는 보존한다.

6. `test_malformed_terminal_json_discards_usage_observation_but_not_wire_bytes`
   - malformed terminal JSON은 wire byte passthrough를 막지 않지만 usage observation은 폐기한다.

### 설계상 주의

LiteLLM native Responses registered stream은 caller에게 parsed event object를 반환한다. byte-preserving proxy는 LiteLLM 반환 stream을 그대로 쓰는 대신, PR #85의 `openai_compatible_bridge.core.litellm_http`처럼 custom handler가 보관한 raw `httpx.Response`를 공용 `_ObservedStreamingResponse`로 읽어야 한다.

### 결론

현재 main의 shared bridge-owned observer 책임 분리는 요구사항을 만족한다. Spike D는 **PASS**다.

---

## Spike E — Tool/namespace/custom tool parity

`tests/test_wave0_spike_e_tool_parity.py`

### 동작 확인

1. `test_additional_tools_are_hoisted_and_namespace_tools_are_flattened_for_chat`
   - `additional_tools` input item이 제거되고 top-level tools로 hoist된다.
   - namespace child는 `collaboration__spawn_agent`로 flatten된다.
   - custom `apply_patch`는 `content` string parameter를 가진 function tool로 변환된다.
   - 그러나 이 이름은 현재 브리지의 `stable_exposed_name()` hashed alias와 다르다.

2. `test_response_items_restore_namespace_and_custom_apply_patch_content_to_input`
   - response `function_call`은 `name="spawn_agent"`, `namespace="collaboration"`으로 복원된다.
   - custom tool은 `type="custom_tool_call"`이 되고 wrapped `{"content": ...}`가 `input` raw patch text로 복원된다.

3. `test_same_bare_name_across_namespaces_restores_by_qualified_upstream_name`
   - 같은 bare name이 여러 namespace에 있어도 upstream qualified name이면 원래 namespace로 복원된다.

4. `test_streaming_bridge_restores_namespace_and_emits_canonical_tool_event_sequence`
   - Anthropic-backed streaming bridge에서 다음 canonical sequence를 확인했다.
     1. `response.created`
     2. `response.in_progress`
     3. `response.output_item.added`
     4. `response.function_call_arguments.delta`
     5. `response.function_call_arguments.delta`
     6. `response.function_call_arguments.done`
     7. `response.output_item.done`
     8. `response.completed`
   - streaming item도 `name="spawn_agent"`, `namespace="collaboration"`으로 복원됐다.

### Wave 3 gate failure

1. `test_tool_choice_namespace_is_not_flattened_to_the_upstream_tool_name_pinned_gap`
   - tool declaration은 `collaboration__spawn_agent`로 flatten되는데 `tool_choice`는 여전히 `{"function":{"name":"spawn_agent"}}`다.
   - upstream은 이 tool_choice를 선언된 tool과 매칭하지 못할 수 있다. 이는 Wave 3 gate의 `tool_choice` namespace 조건 실패다.

2. legacy parity 미충족
   - 현재 브리지는 logical namespace/name을 별도 추적하고 collision-safe hashed exposed name을 만든다.
   - LiteLLM은 raw `{namespace}__{tool}`를 모델에 노출한다. 모델이 보는 이름과 description hint가 달라진다.
   - legacy/LiteLLM serialized upstream request byte/schema 비교 golden corpus는 아직 없다.
   - collision, ambiguous/default namespace, `previous_response_id`, `item_reference`, Gemini `thoughtSignature` conversation parity는 이번 spike에서 완료하지 않았다.

### 결론

LiteLLM machinery는 생각보다 많이 존재하지만 제품 parity가 아니라 LiteLLM-native semantics다. Wave 3 entry gate를 통과하지 못하므로 Spike E는 **FAIL**이다.
