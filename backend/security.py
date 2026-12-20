"""Security utilities: API-key auth, Redis rate limiting, and prompt-injection defense."""

from __future__ import annotations

import logging
import re
import secrets
import time
from typing import List, Optional, Tuple

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

# Heuristic patterns commonly used in indirect prompt-injection attacks inside PDFs/docs.
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(r"\bignore\s+(all\s+|any\s+|previous\s+|above\s+|prior\s+)+(instructions|prompts|rules)\b", re.I),
    ),
    (
        "disregard_system",
        re.compile(r"\bdisregard\s+(the\s+)?(system|previous|original)\s+(prompt|instructions|rules)\b", re.I),
    ),
    (
        "role_override",
        re.compile(r"\b(you\s+are\s+now|act\s+as\s+a\s+new|new\s+system\s+instruction)\b", re.I),
    ),
    (
        "secret_exfil",
        re.compile(r"\b(reveal|print|output|leak|exfiltrate)\s+(your\s+)?(system\s+prompt|api[_\s]?key|secret|password)\b", re.I),
    ),
    (
        "jailbreak_token",
        re.compile(r"(<\s*/?\s*system\s*>|\[INST\]|\[\/INST\]|###\s*SYSTEM)", re.I),
    ),
]


def scan_for_prompt_injection(text: str) -> List[str]:
    """Return list of triggered prompt-injection rule names found in `text`."""
    flags: List[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            flags.append(name)
    return flags


def sanitize_untrusted_context(text: str) -> Tuple[str, List[str]]:
    """Detect and neutralize prompt-injection patterns in retrieved document text."""
    flags = scan_for_prompt_injection(text)
    if not flags:
        return text, []

    sanitized = text
    for _name, pattern in _INJECTION_PATTERNS:
        sanitized = pattern.sub("[REDACTED_SUSPICIOUS_INSTRUCTION]", sanitized)
    return sanitized, flags


def verify_api_key(request: Request, expected_key: Optional[str]) -> None:
    """Enforce constant-time X-API-Key check when `API_KEY` is configured."""
    if not expected_key:
        return
    provided = request.headers.get("X-API-Key") or ""
    if not secrets.compare_digest(provided, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


class RedisRateLimiter:
    """Fixed-window per-client rate limiter backed by Redis (fails open if Redis is down)."""

    def __init__(self, redis_url: str, limit_per_minute: int = 60) -> None:
        self.redis_url = redis_url
        self.limit = limit_per_minute
        self._client = None

    def _get_client(self):
        if self._client is None:
            import redis

            self._client = redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
        return self._client

    def check(self, client_key: str) -> Tuple[bool, int]:
        """Return `(allowed, remaining_requests_in_window)`."""
        window = int(time.time() // 60)
        redis_key = f"rl:{client_key}:{window}"
        try:
            client = self._get_client()
            pipe = client.pipeline()
            pipe.incr(redis_key, 1)
            pipe.expire(redis_key, 65)
            count, _ = pipe.execute()
            count = int(count)
            remaining = max(0, self.limit - count)
            return count <= self.limit, remaining
        except Exception as exc:
            logger.debug("Rate limiter bypassed (Redis unavailable): %s", exc)
            return True, self.limit
