"""Hybrid dense (Qdrant) + lexical (BM25) retrieval fused with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Sequence

from qdrant_client.models import FieldCondition, Filter, MatchValue

from backend.config import Settings, get_settings
from backend.ingestion.sync_manager import SyncManager
from backend.models import RetrievedChunk

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    k: int = 60,
    top_n: int = 25,
) -> List[RetrievedChunk]:
    """Fuse multiple ranked candidate lists using Reciprocal Rank Fusion.

    Formula:
        RRF_score(d) = sum_{r in ranked_lists} 1 / (k + rank_r(d))

    Why RRF instead of linear score combination?
    - BM25 scores are unbounded positive floats (corpus-dependent), while cosine
      similarity is bounded in [-1, 1]. Normalizing them naively breaks across
      different query lengths and corpora.
    - RRF relies purely on rank positions, making fusion scale-invariant and robust.
    """
    rrf_scores: Dict[str, float] = {}
    merged: Dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (1.0 / (k + rank))
            existing = merged.get(chunk.chunk_id)
            if existing is None:
                merged[chunk.chunk_id] = chunk.model_copy()
            else:
                if chunk.dense_score is not None and (
                    existing.dense_score is None or chunk.dense_score > existing.dense_score
                ):
                    existing.dense_score = chunk.dense_score
                if chunk.bm25_score is not None and (
                    existing.bm25_score is None or chunk.bm25_score > existing.bm25_score
                ):
                    existing.bm25_score = chunk.bm25_score

    ordered = sorted(rrf_scores.items(), key=lambda pair: pair[1], reverse=True)[:top_n]
    results: List[RetrievedChunk] = []
    for final_rank, (cid, score) in enumerate(ordered, start=1):
        item = merged[cid]
        item.rrf_score = round(score, 6)
        item.retrieval_rank = final_rank
        results.append(item)
    return results


class HybridRetriever:
    """Executes metadata-filtered Qdrant dense search + BM25 lexical search + RRF fusion."""

    def __init__(self, sync_manager: SyncManager, settings: Optional[Settings] = None) -> None:
        self.sync_manager = sync_manager
        self.settings = settings or get_settings()

    def search_dense(
        self,
        query: str,
        top_k: Optional[int] = None,
        source_filter: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Search Qdrant dense vector index with optional metadata source & tenant filter."""
        limit = top_k or self.settings.top_k_per_retriever
        query_vector = self.sync_manager.embed_query(query)
        conditions = []
        if source_filter:
            conditions.append(FieldCondition(key="source", match=MatchValue(value=source_filter)))
        if tenant_id and tenant_id != "default":
            conditions.append(FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id)))
        qdrant_filter = Filter(must=conditions) if conditions else None

        # Support both qdrant-client >=1.12 query_points and legacy search API
        if hasattr(self.sync_manager.qdrant, "query_points"):
            response = self.sync_manager.qdrant.query_points(
                collection_name=self.sync_manager.collection_name,
                query=query_vector,
                query_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
            )
            hits = response.points
        else:
            hits = self.sync_manager.qdrant.search(
                collection_name=self.sync_manager.collection_name,
                query_vector=query_vector,
                query_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
            )

        results: List[RetrievedChunk] = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", hit.id)),
                    text=str(payload.get("text", "")),
                    source=str(payload.get("source", "unknown")),
                    page=int(payload.get("page", 1)),
                    section=str(payload.get("section", "General")),
                    content_type=str(payload.get("content_type", "text")),
                    dense_score=float(hit.score),
                    retrieval_rank=rank,
                )
            )
        return results

    def search_bm25(
        self,
        query: str,
        top_k: Optional[int] = None,
        source_filter: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Search persisted Rank-BM25 lexical index with optional source and tenant filter."""
        limit = top_k or self.settings.top_k_per_retriever
        effective_tenant = tenant_id if (tenant_id and tenant_id != "default") else None
        return self.sync_manager.bm25.search(
            query=query,
            top_k=limit,
            source_filter=source_filter,
            tenant_id=effective_tenant,
        )

    def search(
        self,
        queries: Sequence[str],
        source_filter: Optional[str] = None,
        tenant_id: Optional[str] = None,
        top_n: Optional[int] = None,
        mode: str = "hybrid",
    ) -> tuple[List[RetrievedChunk], float]:
        """Run retrieval for one or more queries and return (candidates, elapsed_ms).

        `mode` supports:
        - "hybrid" (default): Qdrant dense + BM25 fused via RRF (k=60)
        - "dense": Qdrant dense only (used for ablation benchmarking)
        - "bm25": BM25 lexical only
        """
        started = time.perf_counter()
        limit = top_n or self.settings.rerank_top_n
        per_k = self.settings.top_k_per_retriever
        ranked_lists: List[List[RetrievedChunk]] = []

        for q in queries:
            if not q.strip():
                continue
            if mode in {"hybrid", "dense"}:
                ranked_lists.append(
                    self.search_dense(q, top_k=per_k, source_filter=source_filter, tenant_id=tenant_id)
                )
            if mode in {"hybrid", "bm25"}:
                ranked_lists.append(
                    self.search_bm25(q, top_k=per_k, source_filter=source_filter, tenant_id=tenant_id)
                )

        if not ranked_lists:
            return [], round((time.perf_counter() - started) * 1000.0, 2)

        if mode == "dense" and len(ranked_lists) == 1:
            fused = ranked_lists[0][:limit]
        else:
            fused = reciprocal_rank_fusion(ranked_lists, k=self.settings.rrf_k, top_n=limit)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return fused, elapsed_ms
