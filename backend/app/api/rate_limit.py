"""Lightweight in-memory sliding-window rate limiter for FastAPI routes."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

from fastapi import HTTPException, Request


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client + route."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}

    def check(
        self,
        key: str,
        limit: int,
        window_seconds: float,
        now: Optional[float] = None,
    ) -> tuple[bool, int]:
        """Record a request if under limit.

        Returns ``(allowed, retry_after_seconds)``.
        """
        if limit <= 0:
            return True, 0

        current = now if now is not None else time.monotonic()
        cutoff = current - window_seconds

        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                oldest = bucket[0]
                retry_after = max(1, int(window_seconds - (current - oldest)) + 1)
                return False, retry_after

            bucket.append(current)
            return True, 0

    def reset(self) -> None:
        """Clear all recorded rate-limit timestamps (useful for tests)."""
        with self._lock:
            self._hits.clear()


_LIMITER = SlidingWindowRateLimiter()


def get_rate_limiter() -> SlidingWindowRateLimiter:
    """Return the shared sliding-window rate limiter instance."""
    return _LIMITER


def reset_rate_limiter() -> None:
    """Reset the shared rate limiter state."""
    _LIMITER.reset()


def get_client_ip(request: Request) -> str:
    """Extract caller IP honoring X-Forwarded-For when behind a proxy."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def enforce_rate_limit(
    request: Request,
    scope: str,
    env_var: str,
    default_limit: int,
    default_window: float = 60.0,
) -> None:
    """Enforce a sliding-window limit, raising HTTP 429 when exceeded."""
    try:
        limit = int(os.getenv(env_var, str(default_limit)))
    except ValueError:
        limit = default_limit

    try:
        window = float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", str(default_window)))
    except ValueError:
        window = default_window

    key = f"{scope}:{get_client_ip(request)}"
    allowed, retry_after = _LIMITER.check(key=key, limit=limit, window_seconds=window)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded for {scope}. Retry after {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )
