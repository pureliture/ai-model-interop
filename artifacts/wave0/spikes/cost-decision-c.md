# Wave 0 Cost Decision C evidence

실행: `uv run --frozen pytest tests/test_wave0_cost_decision_c.py -q` (전체 Wave 0 실행에서는 29 passed 중 4개).

## Decision C 고정 결과

| 조건 | Evidence | 현재 동작 | 판정 |
|---|---|---|---|
| `COST_TRACKING_ENABLED` 기본값은 false | `test_cost_tracking_disabled_is_default_and_native_path_bypasses_jetbrains_without_503` | 빈 env에서 `DisabledCostAccounting`이 생성되고 readiness는 healthy다. `_before_attempt()`는 `None`을 반환해 JetBrains native path를 차단하지 않는다. | PASS |
| JetBrains `subscription` bypass | `test_subscription_and_nonbillable_bypass_while_metered_requires_reservation` | `{"jetbrains":"subscription"}`이면 `before_attempt("jetbrains") is None` | PASS(설정된 경우) |
| `nonbillable` bypass | 같은 테스트 | `{"ollama":"nonbillable"}`이면 `before_attempt("ollama") is None` | PASS |
| metered-only enforcement | 같은 테스트 | `{"vertex":"metered"}`이고 valid pricing/ledger가 있으면 reservation context 안에서만 `CostReservation`을 반환한다. | PASS |
| unknown metered fail-closed | `test_unknown_provider_classification_fails_closed` | billing map에 없는 provider는 `CostConfigError`로 차단된다. | PASS |
| JetBrains 설정 누락으로 503이 나지 않는 제품 기본값 | `test_current_code_has_no_product_default_jetbrains_subscription_classification` | cost tracking을 켰는데 `COST_PROVIDER_BILLING_JSON`에 JetBrains가 없으면 `before_attempt("jetbrains")`가 `CostConfigError`를 던진다. route에서는 503 계열로 표면화될 수 있다. | **FAIL / gap** |

## 결론

Decision C의 분기 규칙 자체는 이미 코드에 있다.

- `subscription`/`nonbillable`: budget gate bypass
- `metered`: reservation/preflight enforcement
- unknown: fail-closed
- disabled default: cost subsystem을 만들지 않고 bypass

그러나 **JetBrains를 subscription으로 취급하는 것은 operator의 선택적 env 설정에만 존재**한다. 계획 v2가 요구하는 “JetBrains 설정 누락으로 503이 나지 않는 제품 기본값”은 현재 production code에 없다. 따라서 Cost Decision C는 **분기 semantics PASS, product default FAIL**이다.

## Agent A에 전달할 최소 production 변경

`openai_compatible_bridge/core/async_cost.py`의 billing composition에서 env를 읽은 뒤 JetBrains 기본 classification을 제품 기본값으로 병합해야 한다.

권장 의미론:

```python
billing = {"jetbrains": "subscription", **_billing_config(source)}
```

또는 명시적 operator override를 허용하지 않으려면 반대로 env를 먼저 읽고 마지막에 제품 기본값을 강제한다. 어떤 정책을 택하든 아래 invariant를 테스트로 고정해야 한다.

1. `COST_TRACKING_ENABLED=true` + valid pricing/ledger + JetBrains billing env 누락이어도 `before_attempt("jetbrains") is None`.
2. metered provider는 계속 reservation이 필요하다.
3. unknown provider는 계속 fail-closed다.
4. `COST_TRACKING_ENABLED` 미설정/false에서는 cost admission이 아예 동작하지 않는다.
