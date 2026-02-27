"""Optional API key authentication helpers for the completions server."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .models import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)

class ApiKeyAuthMiddleware:
    """ASGI middleware for optional API-key bearer authentication."""

    def __init__(self, app: ASGIApp, api_key: Optional[str]) -> None:
        self.app = app
        self._configured_api_key = api_key or ""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not auth_enabled(self._configured_api_key):
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers", [])
        auth_header = ""
        for key, value in raw_headers:
            if key == b"authorization":
                auth_header = value.decode("latin-1")
                break

        error_message = validate_bearer_auth(auth_header, self._configured_api_key)
        if error_message:
            response = unauthorized_response(error_message)
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def auth_enabled(api_key: Optional[str]) -> bool:
    """Return whether API-key authentication is enabled.

    Args:
        api_key: Required API key value.

    Returns:
        True when auth is enabled, otherwise False.
    """
    return bool(api_key)


def validate_bearer_auth(
    auth_header: str,
    expected_api_key: str,
) -> str | None:
    """Validate a Bearer auth header against the expected API key.

    Args:
        auth_header: Incoming Authorization header value.
        expected_api_key: Expected API key value.

    Returns:
        Error message on auth failure, otherwise None.
    """
    if not auth_header:
        return "Missing Authorization header"

    # Expect "Bearer <key>"
    parts = auth_header.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return "Invalid Authorization header format. Expected: Bearer <api_key>"

    provided_key = parts[1]
    if provided_key != expected_api_key:
        return "Invalid API key"

    return None


def unauthorized_response(message: str) -> JSONResponse:
    """Build a 401 JSON error response.

    Args:
        message: Error message.

    Returns:
        JSONResponse with 401 status and OpenAI-compatible error body.
    """
    error = ErrorResponse(
        error=ErrorDetail(
            message=message,
            type="invalid_request_error",
            code="invalid_api_key",
        )
    )
    return JSONResponse(
        status_code=401,
        content=error.model_dump(),
    )
