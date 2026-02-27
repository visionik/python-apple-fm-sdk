"""FastAPI application factory for the OpenAI-compatible completions server."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .auth import ApiKeyAuthMiddleware
from .config import ServerConfig
from .models import ErrorDetail, ErrorResponse
from .routes import create_routes
from .session_manager import SessionManagerProtocol, StatelessSessionManager

logger = logging.getLogger(__name__)


def _map_request_validation_error(exc: RequestValidationError) -> ErrorResponse:
    """Convert FastAPI validation/parsing errors into OpenAI-compatible errors."""
    errors = exc.errors()
    is_json_parse_error = any(error.get("type") == "json_invalid" for error in errors)

    if is_json_parse_error:
        return ErrorResponse(
            error=ErrorDetail(
                message="There was an error parsing the body",
                type="invalid_request_error",
                code="invalid_json",
            )
        )

    message = "Invalid request body"
    if errors:
        first_msg = errors[0].get("msg")
        if isinstance(first_msg, str) and first_msg.strip():
            message = first_msg

    return ErrorResponse(
        error=ErrorDetail(
            message=message,
            type="invalid_request_error",
            code="invalid_request",
        )
    )


def create_app(
    config: Optional[ServerConfig] = None,
    session_manager: Optional[SessionManagerProtocol] = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        config: Server configuration. Uses defaults if not provided.
        session_manager: Session manager implementation. Uses StatelessSessionManager if not provided.

    Returns:
        Configured FastAPI application instance.
    """
    if config is None:
        config = ServerConfig()

    if session_manager is None:
        session_manager = StatelessSessionManager()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = FastAPI(
        title="Apple FM OpenAI-Compatible Server",
        description="OpenAI-compatible chat completions API wrapping Apple's Foundation Models SDK",
        version="0.1.0",
    )

    app.add_middleware(ApiKeyAuthMiddleware, api_key=config.api_key)

    @app.exception_handler(RequestValidationError)
    async def request_validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        error = _map_request_validation_error(exc)
        return JSONResponse(status_code=400, content=error.model_dump())

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_to_openai_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        if (
            exc.status_code == 400
            and exc.detail == "There was an error parsing the body"
        ):
            error = ErrorResponse(
                error=ErrorDetail(
                    message="There was an error parsing the body",
                    type="invalid_request_error",
                    code="invalid_json",
                )
            )
            return JSONResponse(status_code=400, content=error.model_dump())
        return await http_exception_handler(request, exc)

    # Register routes
    api_router = create_routes(config, session_manager)
    app.include_router(api_router)

    logger.info(
        "Server configured: host=%s port=%d model=%s auth=%s",
        config.host,
        config.port,
        config.model_name,
        "enabled" if config.api_key else "disabled",
    )

    return app
