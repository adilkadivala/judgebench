"""Public-demo protection: API keys (admin / demo), per-client rate limits, run-size caps, spend caps."""
from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request

from app.config import get_settings


class RateLimiter:
    """Sliding-window limiter keyed by (bucket, client)."""

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, bucket: str, client: str, limit: int, window_s: float) -> None:
        now = time.time()
        with self._lock:
            q = self._hits[(bucket, client)]
            while q and q[0] <= now - window_s:
                q.popleft()
            if len(q) >= limit:
                retry = int(q[0] + window_s - now) + 1
                raise HTTPException(429, f"rate limit: {limit} per {int(window_s)}s for {bucket}",
                                    headers={"Retry-After": str(retry)})
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def client_id(request: Request) -> str:
    # Fly.io puts the real client IP in Fly-Client-IP.
    return request.headers.get("fly-client-ip") or (request.client.host if request.client else "unknown")


def role_for(key: str | None) -> str | None:
    s = get_settings()
    if key and s.admin_key and hmac.compare_digest(key, s.admin_key):
        return "admin"
    if key and s.demo_key and hmac.compare_digest(key, s.demo_key):
        return "demo"
    return None


def require_key(x_api_key: str | None = Header(default=None)) -> str:
    role = role_for(x_api_key)
    if role is None:
        raise HTTPException(401, "missing or invalid X-API-Key (write endpoints need the demo or admin key)")
    return role


def max_items(role: str) -> int:
    s = get_settings()
    return s.admin_max_items if role == "admin" else s.demo_max_items
