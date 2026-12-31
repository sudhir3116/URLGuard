"""
Lightweight thread-safe in-memory sliding-window rate limiter for FastAPI.

Suitable for single-worker academic/MVP deployments; can be backed by Redis
for horizontally scaled production deployments.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Tracks request timestamps per (scope, client_ip) key."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, key: str, max_requests: int, window_seconds: int) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= max_requests:
                retry_after = max(1, int(window_seconds - (now - bucket[0])) + 1)
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

    def reset(self) -> None:
        """Clear all recorded request counters (useful in automated tests)."""
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()


def make_rate_limiter(
    max_requests: int, window_seconds: int = 60, scope: str = "default"
) -> Callable[[Request], None]:
    """Build a FastAPI dependency enforcing `max_requests` per `window_seconds`."""

    def _dependency(request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        key = f"{scope}:{client_host}"
        rate_limiter.check(key, max_requests=max_requests, window_seconds=window_seconds)

    return _dependency
