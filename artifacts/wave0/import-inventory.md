# Wave 0 Import Inventory

기준 커밋: `cca0109d74a5386bb857da65a2633f1667af4676` / branch `docs/litellm-wave0-inventory-golden`
생성 시각: `2026-12-08T08:05:39.924209Z`

## 범위와 한계

- production `openai_compatible_bridge/**/*.py`와 test `tests/**/*.py`는 AST direct import를 조사했다.
- docs/contract는 `README.md`, `specs/**`, `contracts/**`, `examples/**`, `.github/**`, env/Docker 파일의 textual reference를 조사했다.
- `.venv`, `artifacts`, cache는 제외했다. `importlib.reload`는 vertex/ollama registry test용이며 hidden dynamic target import는 발견하지 못했다.
- 현재 작업 branch 기준 top-level `tests/test_*.py`는 **70개**, recursive `tests/**/*.py`는 **73개**다. base commit `cca0109d`의 baseline은 **62개/65개**였고, Wave 0는 test-only 추가만 한다.

## 핵심 수치

- total inventory rows: **367**
- production rows: **108**, test rows: **211**, docs rows: **48**, contract rows: **0**
- flush blocker rows: **186**

| module | rows | LOC | owner wave | disposition |
|---|---:|---:|---|---|
| `openai_compatible_bridge.responses_ingress` | 27 | 1415 | Wave 3/5 | LiteLLM Responses/native bridge로 대체. parity 실패 시 thin validator/tool binding 잔여 가능. |
| `openai_compatible_bridge.anthropic_ingress` | 22 | 563 | Wave 1/3/5 | direct Anthropic native는 LiteLLM 대체. validation/error/tool-support residue는 thin shell로 이동. |
| `openai_compatible_bridge.core.tool_bindings` | 12 | 557 | Wave 3/5 | tool/namespace parity 통과 시 삭제. 실패 시 thin custom tool binding으로 축소 유지. |
| `openai_compatible_bridge.core.protocol_stream` | 3 | 1117 | Wave 2/5 | provider transport/streaming은 LiteLLM으로 대체. error detail/redaction만 harness로 이동. |
| `openai_compatible_bridge.core.transforms` | 61 | 654 | Wave 2/5 | serialization은 LiteLLM으로 대체. xAI clamp/error unwrap/reasoning effort policy만 adapter로 이동. |
| `openai_compatible_bridge.core.metered_http` | 9 | 284 | Wave 0/5 | usage observer/stream usage는 shared harness로 이동. legacy HTTP client는 축소. |
| `openai_compatible_bridge.providers.jetbrains` | 36 | 908 | Wave 1/2/5 | auth/header/validation/ping만 남기고 protocol HTTP/body 생성은 삭제. |
| `openai_compatible_bridge.providers.foundry` | 29 | 225 | Wave 2/5 | 5개 transport target resolver/quirk/error parser만 남기고 transport는 삭제. |
| `openai_compatible_bridge.providers.openai_compatible` | 9 | 323 | Wave 2/5 | SSRF-safe resolver/secret/header policy만 유지. |
| `openai_compatible_bridge.providers.ollama` | 40 | 490 | Wave 2/5 | think/repair/fail-closed postprocessor만 유지. |
| `openai_compatible_bridge.providers.vertex` | 111 | 1508 | Wave 2/4/5 | ADC/registry/schema sanitizer/embedding custom/rerank location policy 중심으로 축소. |
| `openai_compatible_bridge.litellm_responses` | 8 | 746 | Wave 0/1 | provider-neutral harness/execution modules로 분해할 transitional 파일. |

## Disposition 분포

| disposition | rows |
|---|---:|
| `decompose_transitional_module` | 4 |
| `delete_after_parity` | 25 |
| `delete_with_legacy_module` | 24 |
| `docs_update_or_mark_superseded` | 48 |
| `extract_to_litellm_harness` | 3 |
| `keep_custom_contract` | 13 |
| `move_to_provider_policy` | 3 |
| `move_to_shared_error_module` | 13 |
| `move_to_thin_provider_adapter` | 13 |
| `move_to_thin_shell` | 8 |
| `replace_or_move_symbol_by_symbol` | 2 |
| `replace_with_litellm` | 25 |
| `review_keep_as_adapter_contract` | 126 |
| `rewrite_as_wire_contract` | 60 |

## 즉시 해소가 필요한 production seed

| importer | legacy reference | disposition | replacement |
|---|---|---|---|
| `openai_compatible_bridge/litellm_responses.py:25` | `openai_compatible_bridge.core.metered_http._StreamUsage` | `extract_to_litellm_harness` | core/litellm_http.py streaming/usage observer + tests/test_wave0_streaming_cancellation.py |
| `openai_compatible_bridge/litellm_responses.py:25` | `openai_compatible_bridge.core.metered_http._observe_usage` | `extract_to_litellm_harness` | core/litellm_http.py streaming/usage observer + tests/test_wave0_streaming_cancellation.py |
| `openai_compatible_bridge/litellm_responses.py:28` | `openai_compatible_bridge.core.transforms.STANDARD_REASONING_EFFORTS` | `move_to_provider_policy` | provider-neutral reasoning policy constants in harness/registry |
| `openai_compatible_bridge/litellm_responses.py:29` | `openai_compatible_bridge.providers.jetbrains.HTTP_TIMEOUT_SECONDS` | `move_to_thin_provider_adapter` | JetBrains auth/header adapter + shared timeout config |
| `openai_compatible_bridge/litellm_responses.py:29` | `openai_compatible_bridge.providers.jetbrains._grazie_headers` | `move_to_thin_provider_adapter` | JetBrains auth/header adapter + shared timeout config |
| `openai_compatible_bridge/litellm_responses.py:33` | `openai_compatible_bridge.providers.vertex.VertexAPIError` | `move_to_shared_error_module` | core/litellm_errors.py 또는 provider-neutral BridgeAPIError |
| `openai_compatible_bridge/litellm_responses.py:34` | `openai_compatible_bridge.responses_ingress.ResponsesBadRequest` | `move_to_thin_shell` | core/responses_validation.py 또는 harness-local request parser + tests/test_wave0_responses_wire_contract.py |
| `openai_compatible_bridge/litellm_responses.py:34` | `openai_compatible_bridge.responses_ingress._parse_responses_format` | `move_to_thin_shell` | core/responses_validation.py 또는 harness-local request parser + tests/test_wave0_responses_wire_contract.py |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.AnthropicBadRequest` | `move_to_thin_shell` | thin ingress validator + golden wire-contract tests |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.AnthropicStreamState` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.DEFAULT_CONTEXT_LENGTH` | `move_to_thin_shell` | thin ingress validator + golden wire-contract tests |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.PROVIDER_TOOL_SUPPORT` | `move_to_thin_shell` | thin ingress validator + golden wire-contract tests |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.anthropic_error_response` | `replace_or_move_symbol_by_symbol` | Wave 1/3 ownership matrix |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.map_status_to_anthropic_error_type` | `replace_or_move_symbol_by_symbol` | Wave 1/3 ownership matrix |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.new_anthropic_message_id` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.openai_result_to_anthropic` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.parse_anthropic_chat_params` | `move_to_thin_shell` | thin ingress validator + golden wire-contract tests |
| `openai_compatible_bridge/main.py:34` | `openai_compatible_bridge.anthropic_ingress.sse_event` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:46` | `openai_compatible_bridge.responses_ingress.ResponsesBadRequest` | `move_to_thin_shell` | thin ingress validator + golden wire-contract tests |
| `openai_compatible_bridge/main.py:46` | `openai_compatible_bridge.responses_ingress.ResponsesStreamState` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:46` | `openai_compatible_bridge.responses_ingress.build_assistant_history_message` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:46` | `openai_compatible_bridge.responses_ingress.new_response_id` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:46` | `openai_compatible_bridge.responses_ingress.openai_result_to_responses` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:46` | `openai_compatible_bridge.responses_ingress.parse_responses_chat_params` | `move_to_thin_shell` | thin ingress validator + golden wire-contract tests |
| `openai_compatible_bridge/main.py:46` | `openai_compatible_bridge.responses_ingress.responses_sse_event` | `replace_with_litellm` | LiteLLM native/bridge response serialization + streaming observer |
| `openai_compatible_bridge/main.py:71` | `openai_compatible_bridge.providers.jetbrains.infer_jetbrains_protocol` | `move_to_thin_provider_adapter` | JetBrains validation/protocol policy adapter + wire-contract tests |
| `openai_compatible_bridge/main.py:71` | `openai_compatible_bridge.providers.jetbrains.validate_jetbrains_messages` | `move_to_thin_provider_adapter` | JetBrains validation/protocol policy adapter + wire-contract tests |
| `openai_compatible_bridge/main.py:71` | `openai_compatible_bridge.providers.jetbrains.validate_jetbrains_parameters` | `move_to_thin_provider_adapter` | JetBrains validation/protocol policy adapter + wire-contract tests |
| `openai_compatible_bridge/main.py:84` | `openai_compatible_bridge.providers.vertex.VertexAPIError` | `move_to_shared_error_module` | core/litellm_errors.py 또는 provider-neutral BridgeAPIError |
| `openai_compatible_bridge/main.py:622` | `openai_compatible_bridge.core.metered_http.MeteredHTTPClient` | `extract_to_litellm_harness` | core/litellm_http.py MeteredLiteLLMHTTPHandler |
| `openai_compatible_bridge/main.py:2431` | `openai_compatible_bridge.litellm_responses.iter_native_responses_sse` | `decompose_transitional_module` | core/litellm_registry.py + provider-neutral execution harness |
| `openai_compatible_bridge/main.py:2431` | `openai_compatible_bridge.litellm_responses.native_forecast_usage` | `decompose_transitional_module` | core/litellm_registry.py + provider-neutral execution harness |
| `openai_compatible_bridge/main.py:2431` | `openai_compatible_bridge.litellm_responses.prepare_native_responses_request` | `decompose_transitional_module` | core/litellm_registry.py + provider-neutral execution harness |
| `openai_compatible_bridge/main.py:2431` | `openai_compatible_bridge.litellm_responses.run_native_responses` | `decompose_transitional_module` | core/litellm_registry.py + provider-neutral execution harness |

## 테스트 재분류

### 삭제 후보와 1:1 parity mapping

| 삭제 후보 | replacement | 최소 coverage |
|---|---|---|
| `tests/test_anthropic_ingress.py` | `tests/test_wave0_anthropic_messages_wire_contract.py` | Anthropic schema, images, tool support, upstream serialization, error shape, usage, streaming/cancellation |
| `tests/test_responses_ingress.py` | `tests/test_wave0_responses_wire_contract.py` | input normalization, response format, reasoning, image drops/rejects, previous_response_id, response serialization, SSE sequence |
| `tests/test_responses_namespaces.py` | `tests/test_wave0_responses_namespace_wire.py` | historical namespace batch, ambiguous/unknown/invalid item, default/non-default merge, same bare name across namespaces |
| `tests/test_tool_bindings.py` | `tests/test_wave0_tool_contract.py` | additional_tools hoist, namespace flatten/restore, collision, tool_choice, custom input/content, streaming reassembly |

### 유지가 아니라 리팩터링이 필요한 테스트

| test | reason |
|---|---|
| `tests/test_adversarial_m5.py` | error contract parity로 전환; _openai_error_from_payload/_unwrap_optional direct import 제거 |
| `tests/test_foundry_openai_responses.py` | provider policy 또는 wire contract으로 전환; _clamp_xai_reasoning_effort direct import 제거 |
| `tests/test_jetbrains_chat.py` | provider wire golden contract으로 전환; transform internals direct import 제거 |
| `tests/test_jetbrains_images.py` | image golden contract으로 전환; anthropic/transform internals direct import 제거 |
| `tests/test_jetbrains_reasoning.py` | serialized upstream reasoning/tool schema golden contract으로 전환 |
| `tests/test_metered_http.py` | shared harness/observer contract test로 전환; _observe_usage/_StreamUsage direct import 제거 |
| `tests/test_pr72_data_integrity.py` | wire-contract/adversarial test로 전환; responses ingress internals와 _grazie_headers direct import 제거 |
| `tests/test_responses_namespace_route.py` | route/wire contract으로 전환; parse_responses_chat_params direct import 제거 |

## Acceptance gaps / gates에 포함할 항목

- **JETBRAINS_AI_IMAGE_MODELS**: main.py uses the variable for image-capable model metadata and README documents it, but contracts/bridge-env-contract.json and .env.example do not define it. required gate: `image/security + model metadata parity + env contract acceptance`; owner: Agent A / operations contract.
- **JetBrains cost classification default**: Cost Decision C requires subscription/nonbillable bypass, but the env contract only types COST_PROVIDER_BILLING_JSON as JSON and does not encode a product default. required gate: `metered-only enforcement; JetBrains bypass; unknown metered fail-closed`; owner: Agent A / cost contract.
- **streaming cancellation/resource cleanup matrix**: existing tests cover usage and byte passthrough, but client disconnect/upstream cancel/terminal missing/client close are not one consolidated acceptance matrix. required gate: `streaming resilience gate`; owner: Wave 0 spike D / Agent A harness.
- **error contract parity matrix**: provider-specific tests exist, but upstream status/type/code/param and pre-stream vs mid-stream SSE errors are not consolidated across endpoints. required gate: `golden wire-contract gate`; owner: Wave 0 corpus follow-up / Agent A error mapper.

## Machine-readable artifact

- `artifacts/wave0/import-inventory.json` — full rows, methodology, target module metadata, parity mapping, acceptance gaps
- `artifacts/wave0/import-inventory.csv` — flat row export for spreadsheet/diff review

CSV/JSON의 각 row는 계획 v2 Section 4.1의 열(`legacy module`, `exported/used symbol`, `importer file:line`, `importer kind`, `disposition`, `replacement artifact`, `owner wave`, `flush blocker`)을 포함한다.
