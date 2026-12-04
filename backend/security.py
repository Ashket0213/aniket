# backend/security.py
"""
Security, authorization, rate limiting, and privacy utilities for LawBot 2.0
Document Analysis and Lawyer Connect modules.
"""

from __future__ import annotations

import hmac
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock

from fastapi import Header, HTTPException, Request

PRIVACY_NOTICE = (
    "Privacy & AI Processing Notice: Uploaded documents are validated in temporary "
    "storage that is deleted immediately after text extraction. Raw uploaded files "
    "are not permanently stored on disk. Extracted text segments and analysis results "
    "may be sent to your configured AI provider (Google Gemini or OpenAI) only when an "
    "API key is configured, and are never used to train LawBot models. Consultation "
    "details are shared with the selected advocate only after your explicit consent."
)


def sanitize_filename(filename: str | None) -> str:
    """Strip directory traversal and unsafe characters from an uploaded filename."""
    if not filename:
        return "document"
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", base).strip(" .")
    return cleaned[:160] or "document"


def get_configured_admin_token() -> str:
    """Return configured LAWYER_ADMIN_TOKEN dynamically from environment."""
    return os.getenv("LAWYER_ADMIN_TOKEN", "").strip()


def require_admin_auth(
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> str:
    """
    Require a valid administrator token for protected lawyer/consultation admin endpoints.
    Fails closed if LAWYER_ADMIN_TOKEN is unset.
    """
    expected = get_configured_admin_token()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Administrator authentication is not configured (set LAWYER_ADMIN_TOKEN).",
        )

    provided = (x_admin_token or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid administrator token required.",
        )

    return "admin"


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter for AI endpoints."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str, limit_per_minute: int | None = None) -> None:
        if limit_per_minute is None:
            try:
                limit_per_minute = int(os.getenv("AI_RATE_LIMIT_PER_MIN", "30"))
            except (TypeError, ValueError):
                limit_per_minute = 30

        if limit_per_minute <= 0:
            return

        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit_per_minute:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded for AI processing. Please wait a moment and try again.",
                )
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


AI_RATE_LIMITER = SlidingWindowRateLimiter()


def enforce_ai_rate_limit(request: Request, scope: str = "ai") -> None:
    """Rate-limit key scoped by client host and route category."""
    client_host = request.client.host if request.client else "unknown"
    AI_RATE_LIMITER.check(f"{scope}:{client_host}")
