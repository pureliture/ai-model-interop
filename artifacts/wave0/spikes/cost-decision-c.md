# Wave 0 Cost Decision C evidence — PR #85 통합 후

실행 evidence:

- `uv run --frozen pytest tests/test_wave0_cost_decision_c.py -q`
- `uv run --frozen pytest tests/test_wave0_*.py -q`
- CI-equivalent offline suite 전체

이 문서는 PR #85가 main에 merge된 뒤의 동작을 기준으로 한다. 초기 spike에서 발견한 “JetBrains subscription product default 부재”는 PR #85에서 해소됐다.

## 현재 고정된 동작

| 조건 | 현재 evidence | 판정 |
|---|---|---|
| `COST_TRACKING_ENABLED` 기본값은 false | `test_cost_tracking_disabled_is_default_and_native_path_bypasses_jetbrains_without_503` — 빈 env에서 `DisabledCostAccounting`, `before_metered_attempt(..., "jetbrains") is None` | PASS |
| JetBrains `subscription` bypass | `test_subscription_and_nonbillable_bypass_while_metered_requires_reservation` | PASS |
| `nonbillable` bypass | 같은 테스트 — `ollama=nonbillable`은 `None` | PASS |
| metered-only enforcement | 같은 테스트 — `vertex=metered`만 reservation context/preflight 필요 | PASS |
| unknown classification fail-closed | `test_unknown_provider_classification_fails_closed` | PASS |
| JetBrains product default | `test_jetbrains_product_default_bypasses_cost_admission_without_503` — missing, empty string, empty object, malformed JSON, invalid classification schema의 5 cases | PASS |
| route-level no-503 regression | PR #85의 `tests/test_wave0_registry_cost_c.py::test_jetbrains_bypasses_cost_admission_when_billing_json_and_pricing_are_missing` — `/v1/responses`가 200으로 upstream에 도달 | PASS |

## 구현 기준

PR #85는 `openai_compatible_bridge/core/cost_policy.py`에 제품 기본값을 추가했다.

```python
PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS = {"jetbrains": "subscription"}
```

`AsyncCostAccounting`와 `_billing_config()`는 모두 `billing_config_with_product_defaults()`를 거치므로, operator billing config가 비어 있거나 invalid여도 JetBrains는 unknown metered로 fall back하지 않는다. operator가 `jetbrains`를 명시하면 명시값이 기본값을 대체하는 계약도 PR #85 테스트에 고정돼 있다.

## 남은 의미론

- disabled default는 그대로 유지되어야 한다.
- metered provider만 budget gate/reservation을 통과해야 한다.
- unknown provider는 계속 fail-closed여야 한다.
- JetBrains bypass는 cost subsystem을 끄는 것이 아니라, 분류상 budget admission을 생략하는 것이다.

## 결론

Cost Decision C는 현재 main 기준으로 **PASS**다. 초기 spike의 production 변경 제안 중 JetBrains 기본 classification 항목은 PR #85로 이미 반영됐다.
