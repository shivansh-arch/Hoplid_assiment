"""Authentication boundary.

The API key identifies a principal (user, groups for document ACLs, roles for actions). Identity ALWAYS
comes from here - never from the request body - so a client can't claim to be in the "security" group.
Keys are stored as SHA-256 hashes; comparison uses hmac.compare_digest (constant time).
In production an API gateway would do OAuth2/JWT and this layer would verify scopes from the token.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from fastapi import Request
from fastapi.security import APIKeyHeader

from aiml.api.errors import AppError

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class Principal:
    user_id: str
    groups: frozenset[str]
    roles: frozenset[str]
    key_fingerprint: str  # first 12 hex chars of the hash: safe to log and to key rate limits on


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def authenticate(raw_key: str | None, key_table: dict[str, dict]) -> Principal:
    if not raw_key or len(raw_key) > 256:
        raise AppError("UNAUTHORIZED", 401, "Missing or invalid API key")
    digest = hash_key(raw_key)
    match = None
    for stored, info in key_table.items():  # constant-time compare against every entry
        if hmac.compare_digest(stored, digest):
            match = info
    if match is None:
        raise AppError("UNAUTHORIZED", 401, "Missing or invalid API key")
    return Principal(str(match["user_id"]), frozenset(match.get("groups", ["all"])) | {"all"},
                     frozenset(match.get("roles", [])), digest[:12])


def require_role(principal: Principal, role: str) -> None:
    if role not in principal.roles:
        raise AppError("FORBIDDEN", 403, f"Requires role '{role}'")


def principal_from_request(request: Request, raw_key: str | None) -> Principal:
    p = authenticate(raw_key, request.app.state.settings.api_keys)
    request.state.principal = p  # lets the access log record who called, without the key
    return p
