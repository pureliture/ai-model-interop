"""테스트 격리용 공통 픽스처.

일부 레지스트리 테스트는 `importlib.reload(vertex)`로 환경변수를 반영한다.
reload는 Vertex provider 모듈의 클래스 객체(VertexAPIError, VertexChatClient,
VertexEmbeddingClient 등)를 새로 만들기 때문에, 이미 `from vertex import ...`로
그 심볼들을 바인딩해 둔 bridge app 모듈의 참조가 stale해진다. 그 결과 app의
`except VertexAPIError`가 reload 후 raise된 새 VertexAPIError를 잡지 못하는
정체성 불일치가 발생할 수 있다.

아래 autouse 픽스처는 각 테스트가 끝난 뒤 Vertex provider가 reload되어 app의 참조와
어긋났는지 감지하고, 어긋났다면 app 모듈이 보는 vertex 심볼들을 현재 vertex
모듈 기준으로 재바인딩해 세션 전역 상태를 일관되게 회복한다. 프로덕션 런타임은
reload를 하지 않으므로 영향이 없다.
"""

from __future__ import annotations

import os

import pytest

import openai_compatible_bridge.main as _app
import openai_compatible_bridge.providers.vertex as _vertex

# 운영 canary 환경변수가 로컬 테스트 프로세스에 상속돼도 각 테스트의 기본 flag 상태가
# 오염되지 않도록 하는 migration flag 집합.
_LITELLM_FLAG_ENV_VARS = (
    "LITELLM_NATIVE_RESPONSES",
    "LITELLM_NATIVE_MESSAGES",
    "LITELLM_CODEX_JETBRAINS",
    "LITELLM_CHAT_PROVIDERS",
    "LITELLM_BRIDGE_RESPONSES",
    "LITELLM_BRIDGE_MESSAGES",
)


@pytest.fixture(autouse=True)
def _isolate_litellm_feature_flags():
    """각 테스트 전 LiteLLM migration flag를 비우고 종료 후 ambient 값을 복원한다."""
    snapshot = {name: os.environ.get(name) for name in _LITELLM_FLAG_ENV_VARS}
    for name in _LITELLM_FLAG_ENV_VARS:
        os.environ.pop(name, None)
    try:
        yield
    finally:
        for name, value in snapshot.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _isolate_observed_jetbrains_models_state(tmp_path, monkeypatch):
    """앱 lifespan이 실제 개발/운영 상태 파일을 읽거나 쓰지 않도록 격리한다."""
    monkeypatch.setenv(
        _app._OBSERVED_JETBRAINS_MODELS_PATH_ENV,
        str(tmp_path / "observed-jetbrains-models.json"),
    )


# bridge app이 Vertex provider에서 가져오는 심볼 이름들.
_REBOUND_SYMBOLS = (
    "VertexAPIError",
    "VertexChatClient",
    "VertexEmbeddingClient",
    "_vertex_allowed_models",
    "_vertex_model_config",
)


def _resync_app_with_vertex() -> None:
    """app 모듈의 vertex 유래 심볼을 현재 vertex 모듈 기준으로 재바인딩한다."""
    for name in _REBOUND_SYMBOLS:
        if hasattr(_vertex, name):
            setattr(_app, name, getattr(_vertex, name))


@pytest.fixture(autouse=True)
def _keep_app_in_sync_with_vertex():
    # 테스트 실행 전후로 app <-> vertex 심볼 정체성을 맞춰 reload 누수를 차단한다.
    _resync_app_with_vertex()
    yield
    _resync_app_with_vertex()
