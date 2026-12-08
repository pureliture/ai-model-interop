from __future__ import annotations

import asyncio
import copy
import threading
from dataclasses import replace

import httpx
import litellm
import pytest
from litellm.litellm_core_utils.get_model_cost_map import adopt_model_cost_map

from openai_compatible_bridge.core.cost_tracking import DisabledCostAccounting
from openai_compatible_bridge.core.litellm_http import (
    MeteredLiteLLMHTTPHandler,
    close_litellm_handler,
)
from openai_compatible_bridge.core.litellm_registry import (
    LiteLLMAuthMaterial,
    LiteLLMEndpointRegistry,
    LiteLLMModelRegistry,
    LiteLLMProviderRegistration,
    LiteLLMRegistryConflictError,
    LiteLLMRequestContext,
    namespaced_dispatch_model,
)
from openai_compatible_bridge.litellm_responses import JETBRAINS_OPENAI_RESPONSES_REGISTRATION


def _context(
    client: object,
    *,
    provider_model: str = "upstream-model",
    transport: httpx.AsyncBaseTransport | None = None,
    stream: bool = False,
) -> LiteLLMRequestContext:
    return LiteLLMRequestContext(
        upstream_client=client,
        resolved_config={},
        provider_model=provider_model,
        accounting=DisabledCostAccounting(),
        stream=stream,
        transport=transport,
    )


def _unused_error_mapper(exc: Exception, token: str, handler: MeteredLiteLLMHTTPHandler) -> Exception:
    return exc


def _make_registration(
    *,
    bridge_provider: str = "foundry",
    transport_target: str = "anthropic_messages",
    dispatch_model: str | None = None,
    endpoint: str = "/v1/messages",
    litellm_provider: str = "anthropic",
    cost_classification: str = "metered",
    api_base: str = "https://foundry.test/anthropic",
) -> LiteLLMProviderRegistration:
    async def auth_hook(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
        return LiteLLMAuthMaterial(headers={}, api_key=None, secret="", strip_header_names=())

    def client_factory(context: LiteLLMRequestContext, auth: LiteLLMAuthMaterial) -> MeteredLiteLLMHTTPHandler:
        return MeteredLiteLLMHTTPHandler(
            accounting=context.accounting,
            provider=bridge_provider,
            strip_header_names=auth.strip_header_names,
            transport=context.transport,
        )

    return LiteLLMProviderRegistration(
        bridge_provider=bridge_provider,
        transport_target=transport_target,
        litellm_provider=litellm_provider,
        dispatch_model=dispatch_model or namespaced_dispatch_model(bridge_provider, transport_target),
        supported_endpoints=(endpoint,),
        native_streaming=True,
        api_base_factory=lambda context: api_base,
        auth_hook=auth_hook,
        client_factory=client_factory,
        cost_classification=cost_classification,
        state_policy="test_state_policy",
        error_mapper=_unused_error_mapper,
        litellm_mode="chat",
    )


def test_jetbrains_and_second_native_endpoint_registration_coexist() -> None:
    registry = LiteLLMEndpointRegistry()
    other = _make_registration()

    assert registry.register(JETBRAINS_OPENAI_RESPONSES_REGISTRATION) is JETBRAINS_OPENAI_RESPONSES_REGISTRATION
    assert registry.register(other) is other

    jetbrains = registry.get("jetbrains", "openai_responses")
    foundry = registry.get("foundry", "anthropic_messages")
    assert jetbrains.supported_endpoints == ("/v1/responses",)
    assert foundry.supported_endpoints == ("/v1/messages",)
    assert jetbrains.litellm_provider == "openai_like"
    assert foundry.litellm_provider == "anthropic"
    assert jetbrains.native_streaming is True
    assert foundry.native_streaming is True
    assert jetbrains.cost_classification == "subscription"
    adaptive = replace(other, supports_adaptive_thinking=True)
    assert adaptive.model_cost_metadata()["supports_adaptive_thinking"] is True
    assert other.model_cost_metadata().get("supports_adaptive_thinking") is None
    assert jetbrains.state_policy == "responses_items_append_output"
    assert jetbrains.dispatch_model != foundry.dispatch_model
    assert jetbrains.dispatch_model.startswith("bridge-jetbrains-")
    assert foundry.dispatch_model.startswith("bridge-foundry-")
    assert registry.entries_for_endpoint("/v1/responses") == (jetbrains,)
    assert registry.entries_for_endpoint("/v1/messages") == (foundry,)
    assert len(registry.entries()) == 2


def test_conflicting_dispatch_model_or_target_is_rejected() -> None:
    registry = LiteLLMEndpointRegistry()
    first = _make_registration()
    registry.register(first)

    same_target = _make_registration()
    with pytest.raises(LiteLLMRegistryConflictError):
        registry.register(same_target)

    other_target_same_dispatch = _make_registration(
        transport_target="openai_chat_completions",
        dispatch_model=first.dispatch_model,
        endpoint="/chat/completions",
    )
    with pytest.raises(LiteLLMRegistryConflictError):
        registry.register(other_target_same_dispatch)


def test_distinct_api_base_auth_hooks_and_client_handlers_coexist_in_one_process() -> None:
    async def run() -> None:
        class JetBrainsClient:
            base_url = "https://grazie.test"
            token = "jetbrains-secret"
            auth_mode = None
            grazie_agent = None

        captured: dict[str, dict] = {}

        def jetbrains_upstream(request: httpx.Request) -> httpx.Response:
            captured["jetbrains"] = dict(request.headers)
            return httpx.Response(200, json={"ok": True})

        def foundry_upstream(request: httpx.Request) -> httpx.Response:
            captured["foundry"] = dict(request.headers)
            return httpx.Response(200, json={"ok": True})

        async def foundry_auth(context: LiteLLMRequestContext) -> LiteLLMAuthMaterial:
            secret = context.upstream_client["api_key"]
            return LiteLLMAuthMaterial(
                headers={"x-api-key": secret, "x-foundry-transport": "anthropic"},
                api_key=secret,
                secret=secret,
                strip_header_names=("authorization", "x-goog-api-key"),
            )

        def foundry_client_factory(
            context: LiteLLMRequestContext,
            auth: LiteLLMAuthMaterial,
        ) -> MeteredLiteLLMHTTPHandler:
            return MeteredLiteLLMHTTPHandler(
                accounting=context.accounting,
                provider="foundry",
                strip_header_names=auth.strip_header_names,
                transport=context.transport,
            )

        foundry = replace(
            _make_registration(api_base="https://foundry.test/anthropic"),
            auth_hook=foundry_auth,
            client_factory=foundry_client_factory,
        )

        jetbrains_registration = JETBRAINS_OPENAI_RESPONSES_REGISTRATION
        jetbrains_context = _context(
            JetBrainsClient(),
            provider_model="gpt-6.1-terra",
            transport=httpx.MockTransport(jetbrains_upstream),
        )
        foundry_context = _context(
            {"api_key": "foundry-secret"},
            provider_model="claude-test",
            transport=httpx.MockTransport(foundry_upstream),
        )

        jetbrains_auth = await jetbrains_registration.auth_hook(jetbrains_context)
        foundry_auth = await foundry.auth_hook(foundry_context)
        jetbrains_handler = jetbrains_registration.client_factory(jetbrains_context, jetbrains_auth)
        foundry_handler = foundry.client_factory(foundry_context, foundry_auth)
        try:
            assert jetbrains_registration.api_base_factory(jetbrains_context) == "https://grazie.test/v1"
            assert foundry.api_base_factory(foundry_context) == "https://foundry.test/anthropic"
            assert jetbrains_handler is not foundry_handler
            jetbrains_client = jetbrains_handler.client
            foundry_client = foundry_handler.client
            assert jetbrains_client is not foundry_client

            await jetbrains_client.post(
                f"{jetbrains_registration.api_base_factory(jetbrains_context)}/responses",
                headers={**jetbrains_auth.headers, "x-api-key": "foreign-key", "x-goog-api-key": "foreign-google-key"},
                json={"input": "hello"},
            )
            await foundry_client.post(
                f"{foundry.api_base_factory(foundry_context)}/messages",
                headers={**foundry_auth.headers, "Authorization": "Bearer foreign-key", "x-goog-api-key": "foreign-google-key"},
                json={"messages": []},
            )

            assert captured["jetbrains"]["authorization"] == "Bearer jetbrains-secret"
            assert captured["jetbrains"]["x-llm-model"] == "openai"
            assert "x-api-key" not in captured["jetbrains"]
            assert "x-goog-api-key" not in captured["jetbrains"]
            assert captured["foundry"]["x-api-key"] == "foundry-secret"
            assert captured["foundry"]["x-foundry-transport"] == "anthropic"
            assert "authorization" not in captured["foundry"]
            assert "x-goog-api-key" not in captured["foundry"]
        finally:
            await close_litellm_handler(jetbrains_handler)
            await close_litellm_handler(foundry_handler)
        assert jetbrains_client.is_closed
        assert foundry_client.is_closed

    asyncio.run(run())


def test_model_registry_serializes_writes_and_restores_missing_bridge_entries() -> None:
    rows: dict[str, dict] = {}
    writes = []

    def fake_register_model(model_cost, **kwargs):
        writes.append((copy.deepcopy(model_cost), dict(kwargs)))
        rows.update({key: dict(value) for key, value in model_cost.items()})

    def fake_supports_native_streaming(model: str, provider: str | None) -> bool:
        key = f"{provider}/{model}"
        return rows.get(key, {}).get("supports_native_streaming") is True

    registry = LiteLLMModelRegistry(
        register_model=fake_register_model,
        supports_native_streaming=fake_supports_native_streaming,
        model_cost_accessor=lambda: rows,
    )
    registration = _make_registration()
    key = registration.model_cost_key

    results = []
    threads = [threading.Thread(target=lambda: results.append(registry.ensure_registered(registration))) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()

    assert sorted(results) == [False] * 11 + [True]
    assert len(writes) == 1
    assert writes[0][1] == {
        "persist_across_reloads": False,
        "custom_llm_provider": registration.litellm_provider,
        "add_to_provider_model_sets": False,
    }
    assert key in rows
    assert registration.dispatch_model not in rows
    assert rows[key]["supported_endpoints"] == ["/v1/messages"]
    assert rows[key]["supports_native_streaming"] is True

    rows.clear()
    assert registry.restore_missing_registrations() == (key,)
    assert len(writes) == 2
    assert key in rows

    rows.clear()
    assert registry.ensure_registered(registration) is True
    assert len(writes) == 3
    assert key in rows


def test_real_litellm_cost_map_reload_drops_nonpersistent_entry_and_ensure_recreates_it() -> None:
    registration = _make_registration(
        bridge_provider="reloadprobe",
        transport_target="openai_responses",
        dispatch_model="bridge-reloadprobe-openai-responses",
        endpoint="/v1/responses",
        litellm_provider="openai_like",
    )
    key = registration.model_cost_key
    registry = LiteLLMModelRegistry()
    baseline = {name: value for name, value in litellm.model_cost.items() if name != key}
    try:
        assert registry.ensure_registered(registration) is True
        assert key in litellm.model_cost
        assert litellm.utils.supports_native_streaming(registration.dispatch_model, registration.litellm_provider) is True

        adopt_model_cost_map(copy.deepcopy(baseline))
        assert key not in litellm.model_cost

        assert registry.ensure_registered(registration) is True
        assert key in litellm.model_cost
        assert litellm.model_cost[key]["supported_endpoints"] == ["/v1/responses"]
    finally:
        without_probe = {name: value for name, value in litellm.model_cost.items() if name != key}
        adopt_model_cost_map(copy.deepcopy(without_probe))
