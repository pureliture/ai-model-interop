# LiteLLM 1.111.1 Behavior Snapshot

생성 시각: `2026-12-08T07:59:11.215382Z`

pin: `litellm==1.111.1` / Python `3.14.9`

## Upgrade guard가 고정하는 pinned behaviors

### `vertex-predict-async-client-dropped` — VertexEmbedding async :predict path drops client=

VertexEmbedding.embedding(..., aembedding=True) accepts client but does not pass it into async_embedding; async_embedding therefore builds its own AsyncHTTPHandler when client is None. Sync embedding does pass/use client.

- evidence: `litellm/llms/vertex_ai/vertex_embeddings/embedding_handler.py:44-70`, `embedding_handler.py:186-201`
- migration consequence: Custom TLS, metering, observer and per-request handler ownership are not guaranteed on async :predict. Keep embeddings custom unless fixed and reverified.
- guard: inspect VertexEmbedding.embedding source; fail if the aembedding branch gains/loses client propagation without updating this snapshot

### `google-batch-embeddings-async-client-dropped` — GoogleBatchEmbeddings async path drops client=

GoogleBatchEmbeddings.batch_embeddings accepts client but the aembedding call to async_batch_embeddings omits client. async_batch_embeddings can accept a client, yet receives none through this path.

- evidence: `litellm/llms/vertex_ai/gemini_embeddings/batch_embed_content_handler.py:202-217`, `batch_embed_content_handler.py:293-326`
- migration consequence: Even though :embedContent endpoint selection is correct for vertex_ai, harness HTTP concerns do not propagate. Embeddings remain custom.
- guard: inspect batch_embeddings aembedding call for client=client

### `vertex-rerank-global-only` — Vertex rerank URL hardcodes locations/global

URL is projects/{project}/locations/global/rankingConfigs/default_ranking_config:rank with no configurable location in the transformation.

- evidence: `litellm/llms/vertex_ai/rerank/transformation.py:75-85`
- migration consequence: Only global rerankers can migrate; non-global registry entries require a custom adapter or upstream LiteLLM change.
- guard: source guard for locations/global/default_ranking_config plus golden vertex-rerank-global case

### `openai-like-responses-sanitizes-nested-keys` — OpenAI/openai_like Responses transform sanitizes nested input/tools

transform_responses_api_request validates input, converts/strips prompt cache markers, strips cache_control recursively, normalizes object tool parameters, and sanitizes tool schemas before constructing the final request. raw nested wire input is therefore not guaranteed byte/schema-identical.

- evidence: `litellm/llms/openai/responses/transformation.py:595-632`, `transformation.py:667-701`, `transformation.py:816-845`
- migration consequence: Bridge must use extra_body overlay or another approved mechanism to restore raw Grazie Responses input/tools, especially nested namespace schema and vendor extension keys.
- guard: source guard plus jetbrains-openai-responses-native golden dynamic test

### `anthropic-thinking-capability-registry` — Anthropic adaptive thinking is model-cost-map dependent

Measured in this environment: claude-sonnet-5 adaptive=True always_on=False thinks_by_default=True; claude-sonnet-5-5 adaptive=True always_on=True thinks_by_default=True; claude-opus-4-7 adaptive=True always_on=False thinks_by_default=False; unregistered names such as gpt-6.1-terra/jetbrains-test all False.

- evidence: `litellm/llms/anthropic/common_utils.py:1145-1185`
- migration consequence: JetBrains model names are not in the Anthropic registry by default, so adaptive thinking can be dropped or transformed differently unless registry metadata/deployment capability is explicit.
- guard: dynamic AnthropicModelInfo matrix test

### `rust-bridge-python-client-fallback` — Rust bridge falls back to Python for custom AsyncHTTPHandler or non-positive timeout

sends_through_python(client, timeout) is true when client is AsyncHTTPHandler, unsupported TLS is detected, RSA key exchange/ChaCha20 is excluded, or any timeout component is <= 0. In the snapshot environment None/positive timeout stayed false, but TLS detector results are environment-dependent.

- evidence: `litellm/rust_bridge/host/http_transport.py:23-32`
- migration consequence: Messages native Rust path cannot claim wire/client parity whenever the bridge intentionally supplies AsyncHTTPHandler; Python fallback is the pinned safe path.
- guard: dynamic AsyncHTTPHandler/non-positive-timeout matrix plus source guard

### `responses-client-kwarg-propagates` — Responses entrypoint propagates client kwarg

aresponses/responses accept client through **kwargs and pass client=kwargs.get("client") into response_api_handler; retrieve/delete stream handlers do likewise.

- evidence: `litellm/responses/main.py:1871-1887`, `main.py:2038-2050`, `main.py:2288-2300`
- migration consequence: The harness can use per-request metered clients on Responses, unlike the broken embedding paths.
- guard: source count guard for client=kwargs.get("client")

### `namespace-flattening` — LiteLLM Responses→chat bridge flattens namespaces as {namespace}__{tool}

function calls with namespace serialize as collaboration__spawn_agent unless namespace == raw_name and that self-named namespace is deferred; custom tool calls skip namespace qualification. Namespace tool declarations use the same flattening when nested.

- evidence: `litellm/responses/litellm_completion_transformation/transformation.py:2794-2812`, `transformation.py:2988-3004`
- migration consequence: LiteLLM model-visible names differ from bridge native passthrough and require inverse mapping/parity proof.
- guard: dynamic transformation test

### `custom-tool-content-wrapper` — LiteLLM custom tool uses content rather than bridge input wrapper

Replayed custom_tool_call input PATCH becomes function arguments {"content":"PATCH"}. Response-side unwrap extracts content back to custom_tool_call.input. Bridge legacy conversion wraps as {"input": ...}, so this is a known semantic divergence.

- evidence: `litellm/responses/litellm_completion_transformation/transformation.py:2801-2804`, `custom_tools.py:87-113`
- migration consequence: Tool contract must choose and document an approved mapping; raw passthrough remains the baseline for native Responses.
- guard: dynamic transformation test plus cross-cutting tool contract

### `additional-tools-hoist-dedupe` — additional_tools input items are hoisted and deduplicated only when drop_params is true

additional_tools items are removed from input. With drop_params=False their tools append after existing tools without dedupe. With drop_params=True identity type:name dedupes to first position with newest definition, and repeated namespace copies merge members.

- evidence: `litellm/responses/additional_tools.py:67-113`
- migration consequence: Tool availability/order and duplication differ by drop_params, so parity tests must pin both modes.
- guard: dynamic exact-output test

### `streaming-terminal-usage-estimation-risk` — LiteLLM streaming terminal handling may estimate missing usage

response.completed/incomplete/failed are terminal logging events. For completed/incomplete LiteLLM may estimate missing usage and stamp cost; failure paths can record partial estimated usage. Cancellation shielding exists for logging completion work.

- evidence: `litellm/responses/streaming_iterator.py:225-231`, `streaming_iterator.py:580-626`, `streaming_iterator.py:1033-1075`
- migration consequence: Bridge cost ledger must not confuse LiteLLM estimated usage with authoritative upstream usage. Observer should preserve raw terminal evidence and mark estimates separately or avoid fabrication.
- guard: source guard plus streaming cancellation corpus matrix

## Upgrade policy

- exact pin `litellm==1.111.1` 유지, floating range 금지
- upgrade PR은 behavior diff, client matrix, golden wire/tool/error/streaming cancellation 테스트를 모두 통과해야 함
- 내부 버그 우회 monkey-patch/fork는 원칙적으로 금지; 불가능하면 thin custom 유지

Machine-readable source hashes and dynamic measurements는 `litellm-behavior-snapshot.json`에 있다.
