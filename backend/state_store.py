"""Redis-backed state store for stateless ingestion jobs and FinOps metrics across workers/restarts."""

from __future__ import annotations

import logging
from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np

from backend.models import IngestJobStatus, TelemetryHUD

logger = logging.getLogger(__name__)

_STATS_KEY = "rag:finops:stats"
_LATENCY_KEY = "rag:finops:latencies"
_JOBS_KEY = "rag:jobs"
_JOBS_ORDER_KEY = "rag:jobs:order"
_MAX_LATENCIES = 500
_MAX_JOBS = 200


class RedisStateStore:
    """Stores ingestion jobs and FinOps metrics atomically in Redis with safe in-memory fallback."""

    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url
        self._client = None
        # Fallback structures used only when Redis is unreachable
        self._mem_jobs: Dict[str, IngestJobStatus] = {}
        self._mem_stats: Dict[str, float] = {
            "total_queries": 0.0,
            "cache_hits": 0.0,
            "cache_misses": 0.0,
            "abstentions": 0.0,
            "injection_flags": 0.0,
            "total_tokens": 0.0,
            "total_cost_usd": 0.0,
        }
        self._mem_latencies: Deque[float] = deque(maxlen=_MAX_LATENCIES)

    def _get_client(self):
        if self._client is None:
            import redis

            self._client = redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
        return self._client

    # --- Ingestion Jobs ---
    def save_job(self, job: IngestJobStatus) -> None:
        self._mem_jobs[job.job_id] = job
        try:
            client = self._get_client()
            pipe = client.pipeline()
            pipe.hset(_JOBS_KEY, job.job_id, job.model_dump_json())
            # Track recency (avoid duplicate entries via LREM + LPUSH)
            pipe.lrem(_JOBS_ORDER_KEY, 0, job.job_id)
            pipe.lpush(_JOBS_ORDER_KEY, job.job_id)
            pipe.ltrim(_JOBS_ORDER_KEY, 0, _MAX_JOBS - 1)
            pipe.execute()
        except Exception as exc:
            logger.debug("Redis save_job fallback to memory: %s", exc)

    def get_job(self, job_id: str) -> Optional[IngestJobStatus]:
        try:
            client = self._get_client()
            raw = client.hget(_JOBS_KEY, job_id)
            if raw:
                return IngestJobStatus.model_validate_json(raw)
        except Exception as exc:
            logger.debug("Redis get_job fallback to memory: %s", exc)
        return self._mem_jobs.get(job_id)

    def list_jobs(self, limit: int = 50) -> List[IngestJobStatus]:
        try:
            client = self._get_client()
            ids = client.lrange(_JOBS_ORDER_KEY, 0, limit - 1)
            if ids:
                raws = client.hmget(_JOBS_KEY, ids)
                jobs = [IngestJobStatus.model_validate_json(r) for r in raws if r]
                return sorted(jobs, key=lambda j: j.created_at, reverse=True)
            return []
        except Exception as exc:
            logger.debug("Redis list_jobs fallback to memory: %s", exc)
            return sorted(self._mem_jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]

    def active_job_count(self) -> int:
        return sum(1 for j in self.list_jobs(limit=_MAX_JOBS) if j.status in {"queued", "running"})

    # --- FinOps Metrics ---
    def record_query(self, telemetry: TelemetryHUD) -> None:
        self._mem_stats["total_queries"] += 1
        if telemetry.cache_status == "HIT":
            self._mem_stats["cache_hits"] += 1
        elif telemetry.cache_status == "MISS":
            self._mem_stats["cache_misses"] += 1
        if telemetry.abstained:
            self._mem_stats["abstentions"] += 1
        self._mem_stats["injection_flags"] += getattr(telemetry, "injection_flags", 0)
        self._mem_stats["total_tokens"] += telemetry.total_tokens
        self._mem_stats["total_cost_usd"] += telemetry.estimated_cost_usd
        self._mem_latencies.append(telemetry.total_ms)

        try:
            client = self._get_client()
            pipe = client.pipeline()
            pipe.hincrby(_STATS_KEY, "total_queries", 1)
            if telemetry.cache_status == "HIT":
                pipe.hincrby(_STATS_KEY, "cache_hits", 1)
            elif telemetry.cache_status == "MISS":
                pipe.hincrby(_STATS_KEY, "cache_misses", 1)
            if telemetry.abstained:
                pipe.hincrby(_STATS_KEY, "abstentions", 1)
            inj = int(getattr(telemetry, "injection_flags", 0))
            if inj:
                pipe.hincrby(_STATS_KEY, "injection_flags", inj)
            if telemetry.total_tokens:
                pipe.hincrby(_STATS_KEY, "total_tokens", int(telemetry.total_tokens))
            if telemetry.estimated_cost_usd:
                pipe.hincrbyfloat(_STATS_KEY, "total_cost_usd", float(telemetry.estimated_cost_usd))
            pipe.lpush(_LATENCY_KEY, f"{telemetry.total_ms:.2f}")
            pipe.ltrim(_LATENCY_KEY, 0, _MAX_LATENCIES - 1)
            pipe.execute()
        except Exception as exc:
            logger.debug("Redis record_query fallback to memory: %s", exc)

    def get_metrics(self) -> dict:
        stats = dict(self._mem_stats)
        latencies: List[float] = list(self._mem_latencies)
        backend = "memory"
        try:
            client = self._get_client()
            raw_stats = client.hgetall(_STATS_KEY)
            stats = {
                "total_queries": int(float(raw_stats.get("total_queries", 0))),
                "cache_hits": int(float(raw_stats.get("cache_hits", 0))),
                "cache_misses": int(float(raw_stats.get("cache_misses", 0))),
                "abstentions": int(float(raw_stats.get("abstentions", 0))),
                "injection_flags": int(float(raw_stats.get("injection_flags", 0))),
                "total_tokens": int(float(raw_stats.get("total_tokens", 0))),
                "total_cost_usd": float(raw_stats.get("total_cost_usd", 0.0)),
            }
            raw_lat = client.lrange(_LATENCY_KEY, 0, _MAX_LATENCIES - 1)
            latencies = [float(x) for x in raw_lat]
            backend = "redis"
        except Exception as exc:
            logger.debug("Redis get_metrics fallback to memory: %s", exc)

        total_q = stats["total_queries"]
        hit_rate = (stats["cache_hits"] / total_q) if total_q > 0 else 0.0
        abstention_rate = (stats["abstentions"] / total_q) if total_q > 0 else 0.0
        if latencies:
            arr = np.asarray(latencies, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
        else:
            p50 = p95 = p99 = 0.0

        return {
            **stats,
            "cache_hit_rate": round(hit_rate, 4),
            "abstention_rate": round(abstention_rate, 4),
            "total_cost_usd": round(stats["total_cost_usd"], 6),
            "latency_p50_ms": round(p50, 1),
            "latency_p95_ms": round(p95, 1),
            "latency_p99_ms": round(p99, 1),
            "active_jobs": self.active_job_count(),
            "state_backend": backend,
        }
