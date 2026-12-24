"""Password hashing and bearer tokens.

Deliberately dependency-free: PBKDF2-HMAC-SHA256 for passwords and an
HMAC-signed, expiring token for the API. Swap in OAuth/JWT when the project
grows a second client, but this is enough for a single-service MVP.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from threading import Lock

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_session
from .models import User

PBKDF2_ROUNDS = 240_000


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, rounds, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), int(rounds))
    return hmac.compare_digest(digest.hex(), digest_hex)


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def create_token(user_id: uuid.UUID, *, ttl_seconds: int | None = None, secret: str | None = None) -> str:
    settings = get_settings()
    expires_at = int(time.time()) + (ttl_seconds or settings.token_ttl_seconds)
    payload = json.dumps({"sub": str(user_id), "exp": expires_at}, separators=(",", ":")).encode()
    signature = hmac.new((secret or settings.token_secret).encode(), payload, hashlib.sha256).digest()
    return f"{_b64(payload)}.{_b64(signature)}"


def decode_token(token: str, *, secret: str | None = None) -> uuid.UUID:
    settings = get_settings()
    try:
        payload_b64, signature_b64 = token.split(".")
    except ValueError as exc:
        raise ValueError("malformed token") from exc
    payload = _unb64(payload_b64)
    expected = hmac.new((secret or settings.token_secret).encode(), payload, hashlib.sha256).digest()
    if not hmac.compare_digest(expected, _unb64(signature_b64)):
        raise ValueError("bad signature")
    data = json.loads(payload)
    if int(data["exp"]) < int(time.time()):
        raise ValueError("expired token")
    return uuid.UUID(data["sub"])


def current_user(
    authorization: str | None = Header(default=None),
    session: Session = Depends(get_session),
) -> User:
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not authorization or not authorization.lower().startswith("bearer "):
        raise credentials_error
    try:
        user_id = decode_token(authorization.split(" ", 1)[1].strip())
    except ValueError:
        raise credentials_error
    user = session.get(User, user_id)
    if user is None:
        raise credentials_error
    return user


_RATE_BUCKETS: dict[str, tuple[float, int]] = {}
_RATE_LOCK = Lock()


def rate_limit(authorization: str | None = Header(default=None)) -> None:
    """A fixed window per bearer token.

    In-process and therefore per-worker, which is honest for a single-process
    deployment and the first thing to move to Redis when there is more than one.
    """
    limit = get_settings().rate_limit_per_minute
    if limit <= 0 or not authorization:
        return
    key = hashlib.sha256(authorization.encode()).hexdigest()[:16]
    now = time.monotonic()
    with _RATE_LOCK:
        window_start, count = _RATE_BUCKETS.get(key, (now, 0))
        if now - window_start >= 60:
            window_start, count = now, 0
        count += 1
        _RATE_BUCKETS[key] = (window_start, count)
    if count > limit:
        retry_after = max(1, int(60 - (now - window_start)))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit of {limit} requests per minute exceeded",
            headers={"Retry-After": str(retry_after)},
        )


def reset_rate_limits() -> None:
    """Tests and long-lived processes: forget every bucket."""
    with _RATE_LOCK:
        _RATE_BUCKETS.clear()


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    admin_token = get_settings().admin_token
    if not admin_token:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, admin_token):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Bad admin token")
