"""LiteLLM 예외를 bridge provider error shape로 변환하는 공용 유틸리티."""

from __future__ import annotations

from typing import Any, Callable

import httpx

from openai_compatible_bridge.core.provider_adapter import map_http_error_for_provider

_ERROR_CODE_BY_STATUS = {
    400: "invalid_request_error",
    401: "provider_auth_error",
    403: "permission_error",
    404: "not_found",
    408: "timeout",
    409: "conflict",
    429: "rate_limit_error",
    500: "upstream_error",
    502: "connection_error",
    503: "service_unavailable",
    504: "timeout",
}


def redact_token(text: Any, token: str) -> str | None:
    if text is None:
        return None
    value = str(text)
    return value.replace(token, "[redacted]") if token else value


def redact_tokens(value: Any, tokens: list[str] | tuple[str, ...]) -> Any:
    """문자열/컨테이너 안의 provider credential을 재귀적으로 마스킹한다."""
    active = [token for token in tokens if token]
    if not active:
        return value
    if isinstance(value, str):
        result = value
        for token in active:
            result = result.replace(token, "[redacted]")
        return result
    if isinstance(value, list):
        return [redact_tokens(item, active) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_tokens(item, active) for item in value)
    if isinstance(value, dict):
        return {key: redact_tokens(item, active) for key, item in value.items()}
    return value


def response_bytes_consumed(response: httpx.Response) -> bool:
    try:
        response.content
    except httpx.ResponseNotRead:
        return False
    return True


def map_litellm_error(
    exc: Exception,
    *,
    provider: str,
    token: str,
    handler: Any,
    error_factory: Callable[..., Exception],
    provider_label: str | None = None,
) -> Exception:
    """LiteLLM/transport 예외를 provider별 HTTP taxonomy로 정규화한다.

    `handler.last_response`가 있으면 wire status와 body를 우선 사용한다. 그렇지
    않으면 LiteLLM exception metadata를 사용하며, credential은 항상 마스킹한다.
    """
    label = provider_label or provider
    if getattr(handler, "admission_error", None) is not None:
        return handler.admission_error

    response = getattr(handler, "last_response", None)
    if (
        response is not None
        and not 200 <= response.status_code < 300
        and response_bytes_consumed(response)
    ):
        try:
            mapped = map_http_error_for_provider(provider, response)
        except (AttributeError, TypeError, ValueError):
            return error_factory(
                response.status_code,
                f"{label} returned a malformed error response.",
                code=str(response.status_code),
            )
        return error_factory(
            mapped.status_code,
            redact_token(mapped.message, token) or f"{label} request failed",
            code=redact_token(mapped.code, token),
        )
    if response is not None and 200 <= response.status_code < 300:
        message = getattr(exc, "message", None) or str(exc) or f"{label} returned a malformed successful response."
        return error_factory(
            502,
            redact_token(message, token) or f"{label} returned a malformed successful response.",
            code="bad_gateway",
        )

    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        if isinstance(exc, httpx.TimeoutException) or "timeout" in type(exc).__name__.lower():
            status = 504
        elif isinstance(exc, httpx.RequestError) or "connection" in type(exc).__name__.lower():
            status = 502
        else:
            status = 500
    if not 400 <= status <= 599:
        status = 502

    body = getattr(exc, "body", None)
    upstream_error: dict[str, Any] = {}
    if isinstance(body, dict):
        candidate = body.get("error")
        if isinstance(candidate, dict):
            upstream_error = candidate
        elif isinstance(candidate, str):
            upstream_error = {"message": candidate}
    message = upstream_error.get("message") or getattr(exc, "message", None) or str(exc)
    code = upstream_error.get("code") or upstream_error.get("type") or getattr(exc, "code", None)
    if code is None:
        code = _ERROR_CODE_BY_STATUS.get(status, str(status))
    return error_factory(
        status,
        redact_token(message, token) or f"{label} request failed",
        code=redact_token(code, token),
    )


__all__ = [
    "map_http_error_for_provider",
    "map_litellm_error",
    "redact_token",
    "redact_tokens",
    "response_bytes_consumed",
]
