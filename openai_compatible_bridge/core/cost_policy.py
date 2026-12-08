"""Provider billing classification의 제품 기본값."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

COST_CLASSIFICATIONS = frozenset({"metered", "subscription", "nonbillable"})

# JetBrains는 enterprise credit 계약이므로 COST_PROVIDER_BILLING_JSON 누락이
# 곧 unknown-metered fail-closed를 의미하지 않는다. 운영자가 같은 키를 명시하면
# 명시값이 기본값을 대체한다.
PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS = MappingProxyType({
    "jetbrains": "subscription",
})


def billing_config_with_product_defaults(configured: Mapping[str, str]) -> dict[str, str]:
    merged = dict(PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS)
    merged.update(configured)
    return merged


def valid_cost_classification(value: str) -> bool:
    return value in COST_CLASSIFICATIONS
