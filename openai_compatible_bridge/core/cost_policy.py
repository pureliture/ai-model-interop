"""Provider billing classification의 제품 기본값."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

COST_CLASSIFICATIONS = frozenset({"metered", "subscription", "nonbillable"})

# JetBrains는 enterprise credit 계약이므로 COST_PROVIDER_BILLING_JSON 누락이
# 곧 unknown-metered fail-closed를 의미하지 않는다. 이 제품 분류는 잘못된
# 운영자 명시값보다 우선해 budget enforcement bypass를 보장한다.
PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS = MappingProxyType({
    "jetbrains": "subscription",
})


def billing_config_with_product_defaults(configured: Mapping[str, str]) -> dict[str, str]:
    merged = dict(configured)
    merged.update(PRODUCT_DEFAULT_PROVIDER_COST_CLASSIFICATIONS)
    return merged


def valid_cost_classification(value: str) -> bool:
    return value in COST_CLASSIFICATIONS
