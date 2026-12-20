"""Shared Pydantic schemas used across ingestion, retrieval, generation, cache, and API."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


def compute_chunk_hash(text: str, source: str = "", page: int = 1, section: str = "") -> str:
    """Compute a deterministic SHA-256 hash for a normalized chunk."""
    normalized = " ".join(text.strip().split())
    canonical = f"{source.strip().lower()}|{page}|{section.strip().lower()}|{normalized}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DocumentChunk(BaseModel):
    """A single parsed, metadata-enriched chunk ready for dual indexing."""

    chunk_id: str = Field(description="Deterministic SHA-256 identifier for the chunk.")
    text: str
    source: str
    tenant_id: str = "default"
    page: int = Field(default=1, ge=1)
    section: str = Field(default="General")
    content_type: Literal["text", "table"] = "text"
    chunk_index: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def create(
        cls,
        text: str,
        source: str,
        page: int = 1,
        section: str = "General",
        content_type: Literal["text", "table"] = "text",
        chunk_index: int = 0,
        tenant_id: str = "default",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "DocumentChunk":
        chunk_id = compute_chunk_hash(text=text, source=f"{tenant_id}:{source}", page=page, section=section)
        return cls(
            chunk_id=chunk_id,
            text=text.strip(),
            source=source,
            tenant_id=tenant_id,
            page=max(1, page),
            section=section or "General",
            content_type=content_type,
            chunk_index=chunk_index,
            metadata=metadata or {},
        )


class SyncResult(BaseModel):
    """Summary returned after an atomic dual-index sync operation."""

    source: str
    total_chunks: int
    inserted: int
    skipped_duplicates: int
    deleted_stale: int
    elapsed_ms: float


class DeleteResult(BaseModel):
    """Summary returned after deleting a document from both indexes."""

    source: str
    deleted_qdrant: int
    deleted_bm25: int
    elapsed_ms: float


class RetrievedChunk(BaseModel):
    """A chunk retrieved from dense, lexical, or fused hybrid search."""

    chunk_id: str
    text: str
    source: str
    page: int = 1
    section: str = "General"
    content_type: str = "text"
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    retrieval_rank: Optional[int] = None


class Citation(BaseModel):
    """Structured citation pointing back to a source document page."""

    label: str = Field(description="Inline label formatted as [Source § Page].")
    source: str
    page: int
    section: str
    snippet: str
    rerank_score: Optional[float] = None


class TelemetryHUD(BaseModel):
    """FinOps telemetry returned with every RAG response."""

    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    cache_status: Literal["HIT", "MISS", "BYPASS"] = "MISS"
    cache_similarity: Optional[float] = None
    model_used: str = "none"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    abstained: bool = False
    top_rerank_score: Optional[float] = None
    injection_flags: int = 0
    request_id: Optional[str] = None


class IngestJobStatus(BaseModel):
    """Status of an asynchronous background document ingestion job."""

    job_id: str
    source: str
    tenant_id: str = "default"
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    result: Optional[SyncResult] = None
    error: Optional[str] = None
    created_at: float
    updated_at: float


class QueryRequest(BaseModel):
    """API request payload for RAG query."""

    query: str = Field(min_length=1, max_length=2000)
    source_filter: Optional[str] = None
    tenant_id: str = "default"
    top_k: int = Field(default=5, ge=1, le=20)
    use_cache: bool = True
    use_query_rewriting: bool = True


class QueryResponse(BaseModel):
    """API response payload containing answer, citations, abstention flag, and FinOps HUD."""

    query: str
    expanded_queries: List[str] = Field(default_factory=list)
    answer: str
    abstained: bool = False
    abstention_reason: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
    contexts: List[RetrievedChunk] = Field(default_factory=list)
    telemetry: TelemetryHUD
