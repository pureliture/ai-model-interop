# Wave 3 tool/namespace/custom-tool parity verdict — LiteLLM 1.111.1

실행 범위는 mock transport와 golden fixture로 제한했다. 실제 Grazie/Foundry/Vertex/Ollama/astra 호출은 없으며, 인증 값은 모두 placeholder다.

## 판정

**PARTIAL — tool/namespace/custom-tool parity 자체는 PASS 수준까지 구현됐지만, strict Wave 3 gate는 product 승인이 필요한 thin custom 경계를 전제로 한다.**

이번 브랜치의 adapter는 Wave 0 Spike E에서 실패한 두 축을 해결한다.

1. namespace `tool_choice`는 upstream에 보내기 전에 request-local `ToolBindingSet`의 collision-safe exposed name으로 재작성된다.
2. LiteLLM의 raw `{namespace}__{tool}` flattening은 사용하지 않는다. 대신 bridge의 stable hashed alias를 미리 평탄화해 opaque top-level function tool로 전달하고, 응답에서는 exact inverse binding으로 `(namespace, name)`을 복원한다.

그러나 legacy와 byte/schema 수준으로 정확히 같은 chat request를 유지하려면 최종 `messages`/tool/scalar 계약을 bridge가 다시 확정해야 한다. LiteLLM 1.111.1의 message normalization은 legacy와 다르다. 예를 들어 text block 결합, empty user content 유지, assistant `content:null`, reasoning replay 표현이 다르다. 따라서 이 adapter는 tool binding만 thin custom으로 두는 최소 축소안보다 조금 넓은 경계를 필요로 한다. 이 경계를 product가 승인하면 Wave 3 진입 근거는 충분하고, LiteLLM이 최종 message serialization까지 소유해야 한다는 strict 해석이면 아직 BLOCK이다.

## Entry gate별 결과

| Gate | 결과 | Evidence / 비고 |
|---|---|---|
| 1. function/custom/additional_tools/namespace/tool_choice golden fixture | PASS | `artifacts/wave3/tool-parity/golden-cases.json`: valid 6건 + invalid 3건 |
| 2. legacy vs LiteLLM serialized upstream request 비교 | PASS(조건부) | OpenAI-compatible mock wire 6/6 일치. 허용 정규화는 schema상 no-op인 `stream:false` 생략, tool-calling assistant의 nullable `content` 생략뿐이다. |
| 3. custom tool `input`/`content` 양방향 매핑 | PASS | 요청 선언은 legacy `input` schema를 유지하고, 응답 inverse는 `input`과 LiteLLM식 `content`를 모두 raw freeform `input`으로 복원한다. |
| 4. response item namespace/name 복원 | PASS | non-stream function/custom 및 same bare name 2개 namespace 복원. `tools`/`tool_choice` echo도 public 원본으로 복원한다. |
| 5. collision/ambiguous/same bare/default namespace | PASS | exposed-name collision, ambiguous bare choice, 동일 logical name의 function/custom 선언을 invalid golden으로 고정했다. |
| 6. streaming event sequence parity | PASS | canonical `output_item.added → arguments/input delta → done → output_item.done → completed`. custom은 `custom_tool_call_input.*`로 변환된다. |
| 7. previous_response_id/item_reference/Gemini thoughtSignature | PASS(조건부) | state expansion은 legacy와 exact하다. Gemini signed call은 public id를 정제하고 private sidecar에 signature/native part를 보관해 두 번째 요청 wire에서 signature와 native id가 replay되는 것을 mock으로 확인했다. |

## 확정된 thin custom 경계

Wave 3 adapter가 소유해야 하는 정확한 경계는 다음이다.

1. **Request-local tool binding 계산**: top-level `tools`와 static `additional_tools`를 `core/tool_bindings.ToolBindingSet`으로 합치고, duplicate/conflict/ambiguity 오류 의미론을 legacy 그대로 판정한다.
2. **Pre-flattening**: namespace declaration을 LiteLLM에 그대로 넘기지 않고, stable hashed exposed name을 가진 Responses-shaped flat function tool로 변환한다. `additional_tools` input item은 중복 hoist를 막기 위해 LiteLLM input에서 제거한다.
3. **tool_choice rewrite**: logical `(kind, namespace, name)`을 exact inverse 가능한 exposed name으로만 재작성한다. bare name이 여러 namespace에서 ambiguous면 legacy와 같은 400을 유지한다.
4. **최종 chat contract 확정**: LiteLLM transform 결과를 참고하더라도 최종 `messages`, `tools`, `tool_choice`, scalar params는 `parse_responses_chat_params`가 만든 legacy 계약으로 덮어쓴다. 이 단계가 empty message, text-block 결합, reasoning replay, replayed custom call wrapping을 지키는 핵심 경계다.
5. **Conversation state**: `previous_response_id`와 `item_reference`는 LiteLLM session handler가 아니라 bridge `ConversationStateCache`가 확장한다. Gemini용으로는 legacy `extra_content.google.thought_signature`/`_google_part`를 LiteLLM `provider_specific_fields.thought_signature`로 transport-only 변환한다.
6. **Response restore**: upstream exposed name을 request-local inverse binding으로만 복원한다. custom call은 `custom_tool_call`/`input`로 변환하고, `content` spelling도 inverse 입력으로 허용한다. response echo `tools`/`tool_choice`는 내부 alias가 아니라 public 원본이다.
7. **Streaming re-sequencing**: LiteLLM tool item/argument 이벤트는 item별로 buffer했다가 terminal 직전에 legacy 순서로 방출한다. non-tool lifecycle/text 이벤트는 즉시 통과시킨다.
8. **Gemini response sidecar**: LiteLLM이 tool-call id에 embed한 signature는 public Responses id에서 제거한다. signature/native part는 `_wave3_tool_conversation_state` private sidecar로 보관하며, Wave 3 본편은 이를 `ConversationStateCache`에 저장해야 한다.

LiteLLM이 계속 소유하는 부분은 provider transport/auth client hook 진입점, provider별 wire encoding, chat-completion response/stream decoding, usage/model response 기본 구조다.

## 남은 제약

- production `/v1/responses` route에는 아직 연결하지 않았다. 이번 작업은 gate용 adapter와 evidence다.
- Gemini/Anthropic 등 provider-specific raw wire는 LiteLLM provider encoding 규칙을 따른다. 예를 들어 LiteLLM Gemini wire는 legacy가 쓰는 camelCase 대신 snake_case part key를 사용할 수 있다. tool-call semantic(signature/native id/name/args)은 검증했지만 provider raw byte parity는 승인 범위 밖이다.
- reasoning replay는 최종 legacy chat contract로 보존하지만 LiteLLM의 `reasoning_content`/`thinking_blocks` 표현에 위임하지 않는다.
- OpenAI SDK serialization 차이 두 개(`stream:false` 생략, tool-calling assistant `content:null` 생략)는 schema상 no-op로 정규화했다. product가 byte-for-byte 동일성을 요구하면 이 항목은 승인 예외가 필요하다.

## 검증

- targeted: `uv run --frozen pytest -q tests/test_wave3_tool_parity.py` → **33 passed**
- CI-equivalent offline suite(현재 `origin/main` fast-forward 기준): **1291 passed, 124 warnings**
- fixture: valid 6건, invalid 3건, 모두 mock transport만 사용
