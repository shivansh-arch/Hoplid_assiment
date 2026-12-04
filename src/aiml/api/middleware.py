"""Request context: request id, body-size limit, security headers, one JSON access-log line per request.

Logged: request_id, method, route, status, latency_ms, caller fingerprint. NOT logged: bodies, questions,
API keys, client-supplied free text - those can carry personal data.
"""
from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

log = logging.getLogger("aiml.access")
_RID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class BodyLimitMiddleware:
    """Enforce the body limit on the bytes actually received, not only on the Content-Length header.

    A chunked request (Transfer-Encoding: chunked) has no Content-Length, so a header check alone lets a
    client stream an unlimited body into memory. This counts bytes as they arrive and stops reading at the
    limit; the 413 goes through the normal error envelope.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int):
        self.app, self.max_body_bytes = app, max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        seen = 0

        async def limited() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.max_body_bytes:
                    raise HTTPException(413, "Request body too large")
            return message

        await self.app(scope, limited, send)


class RequestContextMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_body_bytes: int):
        super().__init__(app)
        self.max_body_bytes = max_body_bytes

    async def dispatch(self, request: Request, call_next) -> Response:
        incoming = request.headers.get("X-Request-ID", "")
        rid = incoming if _RID.match(incoming) else uuid.uuid4().hex  # never trust/echo arbitrary input
        request.state.request_id = rid
        t0 = time.perf_counter()
        length = request.headers.get("content-length")
        if length and (not length.isdigit() or int(length) > self.max_body_bytes):
            response: Response = JSONResponse(
                {"error": {"code": "PAYLOAD_TOO_LARGE", "message": "Request body too large",
                           "request_id": rid, "retryable": False}}, status_code=413)
        else:
            try:
                response = await call_next(request)
            except Exception:
                log.info("request", extra={"request_id": rid, "method": request.method,
                                           "route": request.url.path, "status": 500,
                                           "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})
                raise
        latency = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["X-Request-ID"] = rid
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        principal = getattr(request.state, "principal", None)
        route = request.scope.get("route")
        log.info("request", extra={
            "request_id": rid, "method": request.method,
            "route": getattr(route, "path", request.url.path), "status": response.status_code,
            "latency_ms": latency, "caller": principal.key_fingerprint if principal else None,
        })
        return response
