"""One error envelope for every failure:  {"error": {"code", "message", "request_id", "retryable"}}

Clients branch on `code` and `retryable`, not on message text. Internal details (stack traces, library
messages) are logged server-side with the request_id and never returned to the caller.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("aiml.api")


class AppError(Exception):
    def __init__(self, code: str, status: int, message: str, retryable: bool = False,
                 headers: dict[str, str] | None = None):
        super().__init__(message)
        self.code, self.status, self.message, self.retryable = code, status, message, retryable
        self.headers = headers or {}


def _envelope(request: Request, code: str, message: str, retryable: bool, status: int,
              headers: dict[str, str] | None = None) -> JSONResponse:
    rid = getattr(request.state, "request_id", "unknown")
    return JSONResponse({"error": {"code": code, "message": message, "request_id": rid, "retryable": retryable}},
                        status_code=status, headers={**(headers or {}), "X-Request-ID": rid})


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError):
        return _envelope(request, exc.code, exc.message, exc.retryable, exc.status, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return _envelope(request, "VALIDATION_ERROR", f"{where}: {first.get('msg', 'invalid request')}", False, 422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        code = {400: "BAD_REQUEST", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED",
                413: "PAYLOAD_TOO_LARGE"}.get(exc.status_code, "HTTP_ERROR")
        return _envelope(request, code, str(exc.detail), False, exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):
        log.exception("unhandled error", extra={"request_id": getattr(request.state, "request_id", None)})
        return _envelope(request, "INTERNAL_ERROR", "Internal error", True, 500)
