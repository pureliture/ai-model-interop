"""Multi-provider LiteLLM dispatch/model registration registry."""

from __future__ import annotations

import re
import threading
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

import httpx
import litellm

from openai_compatible_bridge.core.cost_policy import valid_cost_classification
from openai_compatible_bridge.core.litellm_http import MeteredLiteLLMHTTPHandler


@dataclass(frozen=True)
class LiteLLMRequestContext:
    upstream_client: Any
    resolved_config: Mapping[str, Any] | None
    provider_model: str
    accounting: Any
    stream: bool
    transport: httpx.AsyncBaseTransport | None = None
    extra_headers: Mapping[str, str] | None = None


@dataclass(frozen=True)
class LiteLLMAuthMaterial:
    headers: Mapping[str, str]
    api_key: str | None = None
    secret: str = field(default="", repr=False)
    strip_header_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "headers", dict(self.headers))
        object.__setattr__(self, "strip_header_names", tuple(self.strip_header_names))


ApiBaseFactory = Callable[[LiteLLMRequestContext], str]
AuthHook = Callable[[LiteLLMRequestContext], Awaitable[LiteLLMAuthMaterial]]
ClientFactory = Callable[[LiteLLMRequestContext, LiteLLMAuthMaterial], MeteredLiteLLMHTTPHandler]
ErrorMapper = Callable[[Exception, str, MeteredLiteLLMHTTPHandler], Exception]


@dataclass(frozen=True)
class LiteLLMProviderRegistration:
    bridge_provider: str
    transport_target: str
    litellm_provider: str
    dispatch_model: str
    supported_endpoints: tuple[str, ...]
    native_streaming: bool
    api_base_factory: ApiBaseFactory
    auth_hook: AuthHook
    client_factory: ClientFactory
    cost_classification: str
    state_policy: str
    error_mapper: ErrorMapper
    litellm_mode: str = "responses"
    supports_adaptive_thinking: bool | None = None

    def __post_init__(self) -> None:
        endpoints = tuple(self.supported_endpoints)
        object.__setattr__(self, "supported_endpoints", endpoints)
        for field_name in (
            "bridge_provider", "transport_target", "litellm_provider",
            "dispatch_model", "state_policy", "litellm_mode",
        ):
            if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not self.dispatch_model.startswith("bridge-") or "/" in self.dispatch_model:
            raise ValueError("dispatch_model must use the bridge-local namespace")
        if not endpoints or any(not isinstance(endpoint, str) or not endpoint.startswith("/") for endpoint in endpoints):
            raise ValueError("supported_endpoints must contain absolute endpoint paths")
        if not valid_cost_classification(self.cost_classification):
            raise ValueError("cost_classification must be metered, subscription, or nonbillable")
        if not isinstance(self.native_streaming, bool):
            raise ValueError("native_streaming must be a boolean")
        if self.supports_adaptive_thinking is not None and not isinstance(self.supports_adaptive_thinking, bool):
            raise ValueError("supports_adaptive_thinking must be a boolean or None")

    @property
    def model_cost_key(self) -> str:
        return f"{self.litellm_provider}/{self.dispatch_model}"

    def model_cost_metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "litellm_provider": self.litellm_provider,
            "mode": self.litellm_mode,
            "supports_native_streaming": self.native_streaming,
            "supported_endpoints": list(self.supported_endpoints),
        }
        if self.supports_adaptive_thinking is not None:
            metadata["supports_adaptive_thinking"] = self.supports_adaptive_thinking
        return metadata


def namespaced_dispatch_model(bridge_provider: str, transport_target: str) -> str:
    """provider/transport를 포함하는 충돌-resistant한 bridge-local model 이름을 만든다."""

    def clean(value: str) -> str:
        result = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
        if not result:
            raise ValueError("dispatch model namespace components must be alphanumeric")
        return result

    return f"bridge-{clean(bridge_provider)}-{clean(transport_target)}"


def _metadata_matches(row: Any, metadata: Mapping[str, Any]) -> bool:
    if not isinstance(row, Mapping):
        return False
    return all(row.get(key) == value for key, value in metadata.items())


class LiteLLMModelRegistry:
    """LiteLLM global model-cost registry에 대한 직렬화된 narrow writer.

    bridge dispatch key는 `litellm_provider/bridge-*` namespace에만 쓰고 provider
    model set에는 추가하지 않는다. reload로 비persistent entry가 사라져도 다음
    `ensure_registered` 호출이 동일 metadata를 복구한다.
    """

    def __init__(
        self,
        *,
        register_model: Callable[..., Any] | None = None,
        supports_native_streaming: Callable[[str, str | None], bool] | None = None,
        model_cost_accessor: Callable[[], MutableMapping[str, Any]] | None = None,
    ) -> None:
        self._register_model = register_model or litellm.register_model
        self._supports_native_streaming = (
            supports_native_streaming or litellm.utils.supports_native_streaming
        )
        self._model_cost_accessor = model_cost_accessor or (lambda: litellm.model_cost)
        self._lock = threading.RLock()
        self._managed: dict[str, tuple[dict[str, Any], str]] = {}

    def _write(self, key: str, metadata: Mapping[str, Any], custom_llm_provider: str) -> None:
        self._register_model(
            {key: dict(metadata)},
            persist_across_reloads=False,
            custom_llm_provider=custom_llm_provider,
            add_to_provider_model_sets=False,
        )

    def ensure_capability_registered(
        self,
        *,
        litellm_provider: str,
        model: str,
        metadata: Mapping[str, Any],
        require_native_streaming: bool = False,
    ) -> bool:
        """upstream 실제 모델명에 대한 capability row를 idempotent하게 보강한다.

        bridge dispatch model과 달리 이 row는 LiteLLM transformer가 wire model명 그대로
        조회하는 key다. 기존 cost-map row가 있으면 가격/제한 metadata를 유지한 채
        요청된 capability만 덧쓴다.
        """
        provider = litellm_provider.strip()
        bare_model = model.strip()
        prefix = f"{provider}/"
        if bare_model.startswith(prefix):
            bare_model = bare_model[len(prefix):]
        if not provider or not bare_model:
            raise ValueError("litellm_provider and model must be non-empty strings")
        key = f"{provider}/{bare_model}"
        desired = {**dict(metadata), "litellm_provider": provider}
        with self._lock:
            current = self._model_cost_accessor().get(key)
            if current is not None and not isinstance(current, Mapping):
                raise LiteLLMRegistryConflictError(f"LiteLLM model cost entry {key!r} is not a mapping")
            if isinstance(current, Mapping) and current.get("litellm_provider") not in (None, provider):
                raise LiteLLMRegistryConflictError(
                    f"LiteLLM model cost entry {key!r} is owned by {current.get('litellm_provider')!r}"
                )
            merged = {**dict(current or {}), **desired}
            native_ok = (
                not require_native_streaming
                or self._supports_native_streaming(bare_model, provider)
            )
            if _metadata_matches(current, desired) and native_ok:
                self._managed[key] = (dict(merged), provider)
                return False
            self._write(key, merged, provider)
            self._managed[key] = (dict(merged), provider)
            return True

    def ensure_registered(self, registration: LiteLLMProviderRegistration) -> bool:
        key = registration.model_cost_key
        metadata = registration.model_cost_metadata()
        with self._lock:
            current = self._model_cost_accessor().get(key)
            native_ok = (
                not registration.native_streaming
                or self._supports_native_streaming(registration.dispatch_model, registration.litellm_provider)
            )
            if _metadata_matches(current, metadata) and native_ok:
                self._managed[key] = (dict(metadata), registration.litellm_provider)
                return False
            self._write(key, metadata, registration.litellm_provider)
            self._managed[key] = (dict(metadata), registration.litellm_provider)
            return True

    def restore_missing_registrations(self) -> tuple[str, ...]:
        """cost-map reload로 사라진 bridge entry만 다시 쓰고 복구한 key를 반환한다."""
        restored: list[str] = []
        with self._lock:
            rows = self._model_cost_accessor()
            for key, (metadata, custom_llm_provider) in tuple(self._managed.items()):
                if _metadata_matches(rows.get(key), metadata):
                    continue
                self._write(key, metadata, custom_llm_provider)
                restored.append(key)
        return tuple(restored)

    def registered_keys(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._managed))


class LiteLLMRegistryConflictError(ValueError):
    pass


class LiteLLMEndpointRegistry:
    """bridge provider/transport target을 LiteLLM dispatch entry로 해석한다."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_target: dict[tuple[str, str], LiteLLMProviderRegistration] = {}
        self._by_dispatch_model: dict[str, tuple[str, str]] = {}

    def register(self, registration: LiteLLMProviderRegistration) -> LiteLLMProviderRegistration:
        target = (registration.bridge_provider, registration.transport_target)
        with self._lock:
            existing = self._by_target.get(target)
            if existing is registration:
                return existing
            if existing is not None:
                raise LiteLLMRegistryConflictError(
                    f"LiteLLM registration already exists for {target[0]}/{target[1]}"
                )
            owner = self._by_dispatch_model.get(registration.dispatch_model)
            if owner is not None and owner != target:
                raise LiteLLMRegistryConflictError(
                    f"LiteLLM dispatch model {registration.dispatch_model!r} is already owned by {owner[0]}/{owner[1]}"
                )
            self._by_target[target] = registration
            self._by_dispatch_model[registration.dispatch_model] = target
            return registration

    def get(self, bridge_provider: str, transport_target: str) -> LiteLLMProviderRegistration:
        target = (bridge_provider, transport_target)
        with self._lock:
            try:
                return self._by_target[target]
            except KeyError:
                raise KeyError(f"no LiteLLM registration for {bridge_provider}/{transport_target}") from None

    def entries_for_endpoint(self, endpoint: str) -> tuple[LiteLLMProviderRegistration, ...]:
        with self._lock:
            return tuple(
                registration
                for registration in self._by_target.values()
                if endpoint in registration.supported_endpoints
            )

    def entries(self) -> tuple[LiteLLMProviderRegistration, ...]:
        with self._lock:
            return tuple(self._by_target[key] for key in sorted(self._by_target))


DEFAULT_LITELLM_MODEL_REGISTRY = LiteLLMModelRegistry()
DEFAULT_LITELLM_ENDPOINT_REGISTRY = LiteLLMEndpointRegistry()


def register_litellm_provider(registration: LiteLLMProviderRegistration) -> LiteLLMProviderRegistration:
    return DEFAULT_LITELLM_ENDPOINT_REGISTRY.register(registration)


def get_litellm_provider_registration(
    bridge_provider: str,
    transport_target: str,
) -> LiteLLMProviderRegistration:
    return DEFAULT_LITELLM_ENDPOINT_REGISTRY.get(bridge_provider, transport_target)


def ensure_litellm_model_registered(registration: LiteLLMProviderRegistration) -> bool:
    return DEFAULT_LITELLM_MODEL_REGISTRY.ensure_registered(registration)


def ensure_litellm_capability_model_registered(
    *,
    litellm_provider: str,
    model: str,
    metadata: Mapping[str, Any],
    require_native_streaming: bool = False,
) -> bool:
    return DEFAULT_LITELLM_MODEL_REGISTRY.ensure_capability_registered(
        litellm_provider=litellm_provider,
        model=model,
        metadata=metadata,
        require_native_streaming=require_native_streaming,
    )


__all__ = [
    "DEFAULT_LITELLM_ENDPOINT_REGISTRY",
    "DEFAULT_LITELLM_MODEL_REGISTRY",
    "LiteLLMAuthMaterial",
    "LiteLLMEndpointRegistry",
    "LiteLLMModelRegistry",
    "LiteLLMProviderRegistration",
    "LiteLLMRegistryConflictError",
    "LiteLLMRequestContext",
    "ensure_litellm_capability_model_registered",
    "ensure_litellm_model_registered",
    "get_litellm_provider_registration",
    "namespaced_dispatch_model",
    "register_litellm_provider",
]
