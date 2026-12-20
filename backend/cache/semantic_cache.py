"""Redis Stack vector similarity semantic cache (>0.95 cosine hit, <45ms target)."""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import time
from typing import List, Optional, Tuple

import numpy as np

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _escape_tag(value: str) -> str:
    """Escape special characters for RediSearch TAG filters."""
    return value.replace("\\", "\\\\").replace("-", "\\-").replace(":", "\\:").replace(".", "\\.")


def _to_float32_bytes(vector: List[float]) -> bytes:
    """Pack a Python float vector into little-endian float32 bytes for Redis Stack."""
    return struct.pack(f"<{len(vector)}f", *vector)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SemanticCache:
    """Redis Stack cosine-similarity semantic cache for RAG responses.

    Uses RediSearch HNSW vector indexing (`FT.SEARCH ... KNN 1`) when Redis Stack
    is available so lookups complete well under 45ms. Falls back cleanly to cache
    miss (never crashes the request path) if Redis is unreachable.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.enabled = self.settings.semantic_cache_enabled
        self.threshold = self.settings.semantic_cache_threshold
        self.ttl = self.settings.semantic_cache_ttl_seconds
        self.index_name = self.settings.semantic_cache_index
        self.prefix = f"{self.index_name}:"
        self.dim = self.settings.embedding_dim
        self._client = None
        self._index_ready = False

    def _get_client(self):
        if not self.enabled:
            return None
        if self._client is None:
            import redis

            self._client = redis.from_url(
                self.settings.redis_url,
                decode_responses=False,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
        return self._client

    def ensure_index(self) -> bool:
        """Create RediSearch vector index for semantic cache if missing."""
        if self._index_ready:
            return True
        client = self._get_client()
        if client is None:
            return False
        try:
            info = client.execute_command("FT.INFO", self.index_name)
            # Upgrade index automatically if legacy schema lacks tenant_id TAG
            info_str = str(info)
            if "tenant_id" not in info_str:
                logger.info("Upgrading Redis semantic cache index '%s' to include tenant_id TAG", self.index_name)
                client.execute_command("FT.DROPINDEX", self.index_name, "DD")
                raise KeyError("schema_upgrade")
            self._index_ready = True
            return True
        except Exception:
            try:
                client.execute_command(
                    "FT.CREATE",
                    self.index_name,
                    "ON",
                    "HASH",
                    "PREFIX",
                    "1",
                    self.prefix,
                    "SCHEMA",
                    "query",
                    "TEXT",
                    "tenant_id",
                    "TAG",
                    "source_filter",
                    "TAG",
                    "payload",
                    "TEXT",
                    "embedding",
                    "VECTOR",
                    "HNSW",
                    "6",
                    "TYPE",
                    "FLOAT32",
                    "DIM",
                    str(self.dim),
                    "DISTANCE_METRIC",
                    "COSINE",
                )
                self._index_ready = True
                logger.info("Created Redis semantic cache HNSW index '%s' (tenant-isolated)", self.index_name)
                return True
            except Exception as exc:
                logger.warning("Redis semantic cache index unavailable: %s", exc)
                return False

    def get(
        self,
        query_embedding: List[float],
        source_filter: Optional[str] = None,
        tenant_id: str = "default",
    ) -> Tuple[Optional[dict], Optional[float], float]:
        """Lookup closest cached response strictly scoped to `(tenant_id, source_filter)`.

        Returns `(cached_payload_dict_or_None, cosine_similarity_or_None, elapsed_ms)`.
        """
        started = time.perf_counter()
        if not self.enabled or not self.ensure_index():
            return None, None, round((time.perf_counter() - started) * 1000.0, 2)

        client = self._get_client()
        if client is None:
            return None, None, round((time.perf_counter() - started) * 1000.0, 2)

        try:
            src_tag = _escape_tag(source_filter or "__all__")
            tenant_tag = _escape_tag(tenant_id or "default")
            query_str = (
                f"(@tenant_id:{{{tenant_tag}}} @source_filter:{{{src_tag}}})"
                f"=>[KNN 1 @embedding $vec AS distance]"
            )
            vec_bytes = _to_float32_bytes(query_embedding)
            raw = client.execute_command(
                "FT.SEARCH",
                self.index_name,
                query_str,
                "PARAMS",
                "2",
                "vec",
                vec_bytes,
                "RETURN",
                "2",
                "payload",
                "distance",
                "SORTBY",
                "distance",
                "DIALECT",
                "2",
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

            # Support both RESP3 dict replies and legacy RESP2 list replies
            distance_raw = None
            payload_raw = None
            if isinstance(raw, dict):
                total = raw.get(b"total_results", raw.get("total_results", 0))
                results = raw.get(b"results", raw.get("results", []))
                if not total or not results:
                    return None, None, elapsed_ms
                extra = results[0].get(b"extra_attributes", results[0].get("extra_attributes", {}))
                distance_raw = extra.get(b"distance", extra.get("distance"))
                payload_raw = extra.get(b"payload", extra.get("payload"))
            elif isinstance(raw, (list, tuple)) and len(raw) >= 3 and raw[0]:
                fields = raw[2]
                field_map = {
                    (fields[i].decode("utf-8") if isinstance(fields[i], bytes) else fields[i]): fields[i + 1]
                    for i in range(0, len(fields), 2)
                }
                distance_raw = field_map.get("distance")
                payload_raw = field_map.get("payload")
            else:
                return None, None, elapsed_ms

            if distance_raw is None:
                return None, None, elapsed_ms
            distance = float(distance_raw.decode("utf-8") if isinstance(distance_raw, bytes) else distance_raw)
            similarity = max(0.0, min(1.0, 1.0 - distance))

            if similarity >= self.threshold and payload_raw is not None:
                payload_str = payload_raw.decode("utf-8") if isinstance(payload_raw, bytes) else payload_raw
                logger.info(
                    "Semantic cache HIT (tenant=%s, similarity=%.4f, latency=%.2fms)",
                    tenant_id,
                    similarity,
                    elapsed_ms,
                )
                return json.loads(payload_str), round(similarity, 4), elapsed_ms
            return None, round(similarity, 4), elapsed_ms
        except Exception as exc:
            logger.warning("Semantic cache lookup failed: %s", exc)
            return None, None, round((time.perf_counter() - started) * 1000.0, 2)

    def set(
        self,
        query: str,
        query_embedding: List[float],
        payload: dict,
        source_filter: Optional[str] = None,
        tenant_id: str = "default",
    ) -> bool:
        """Store a tenant-scoped response payload and its normalized embedding in Redis with TTL."""
        if not self.enabled or not self.ensure_index():
            return False
        client = self._get_client()
        if client is None:
            return False

        try:
            src_tag = source_filter or "__all__"
            t_tag = tenant_id or "default"
            key_hash = hashlib.sha256(
                f"{t_tag}|{src_tag}|{query.strip().lower()}".encode("utf-8")
            ).hexdigest()[:24]
            redis_key = f"{self.prefix}{key_hash}"
            client.hset(
                redis_key,
                mapping={
                    "query": query.encode("utf-8"),
                    "tenant_id": t_tag.encode("utf-8"),
                    "source_filter": src_tag.encode("utf-8"),
                    "payload": json.dumps(payload).encode("utf-8"),
                    "embedding": _to_float32_bytes(query_embedding),
                },
            )
            client.expire(redis_key, self.ttl)
            return True
        except Exception as exc:
            logger.warning("Semantic cache store failed: %s", exc)
            return False

    def invalidate_tenant(self, tenant_id: str = "default") -> int:
        """Invalidate semantic cache entries strictly for `tenant_id`, preserving other tenants."""
        if not self.enabled or not self.ensure_index():
            return 0
        client = self._get_client()
        if client is None:
            return 0
        try:
            tenant_tag = _escape_tag(tenant_id or "default")
            raw = client.execute_command(
                "FT.SEARCH",
                self.index_name,
                f"@tenant_id:{{{tenant_tag}}}",
                "NOCONTENT",
                "LIMIT",
                "0",
                "1000",
                "DIALECT",
                "2",
            )
            keys = []
            if isinstance(raw, dict):
                for item in raw.get(b"results", raw.get("results", [])):
                    k = item.get(b"id", item.get("id"))
                    if k:
                        keys.append(k)
            elif isinstance(raw, (list, tuple)) and len(raw) > 1:
                keys = list(raw[1:])
            if keys:
                deleted = int(client.delete(*keys))
                logger.info("Invalidated %d semantic cache entries for tenant='%s'", deleted, tenant_id)
                return deleted
            return 0
        except Exception as exc:
            logger.warning("Per-tenant cache invalidation failed (%s); falling back to invalidate_all", exc)
            return self.invalidate_all()

    def invalidate_all(self) -> int:
        """Flush all semantic cache entries (called automatically after document mutations)."""
        if not self.enabled:
            return 0
        client = self._get_client()
        if client is None:
            return 0
        try:
            deleted = 0
            cursor = 0
            pattern = f"{self.prefix}*"
            while True:
                cursor, keys = client.scan(cursor=cursor, match=pattern, count=200)
                if keys:
                    deleted += int(client.delete(*keys))
                if cursor == 0:
                    break
            logger.info("Invalidated %d semantic cache entries", deleted)
            return deleted
        except Exception as exc:
            logger.warning("Semantic cache invalidation failed: %s", exc)
            return 0

    def health_check(self) -> bool:
        """Return True if Redis responds to PING."""
        try:
            client = self._get_client()
            return bool(client and client.ping())
        except Exception:
            return False
