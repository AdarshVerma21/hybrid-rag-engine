"""Unified RAG pipeline orchestrator shared by FastAPI, MCP Server, and Evals."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path
from typing import AsyncIterator, Optional

from backend.cache.semantic_cache import SemanticCache
from backend.config import Settings, get_settings
from backend.generation.generator import AnswerGenerator, build_citations
from backend.ingestion.parser import DoclingParser
from backend.ingestion.sync_manager import SyncManager
from backend.models import DeleteResult, QueryRequest, QueryResponse, SyncResult, TelemetryHUD
from backend.retrieval.hybrid_search import HybridRetriever
from backend.retrieval.query_rewriter import QueryRewriter
from backend.retrieval.reranker import BGEReranker

logger = logging.getLogger(__name__)

# Broad document-level intents where cross-encoders (trained on factoid QA) score artificially low.
_BROAD_INTENT_RE = re.compile(
    r"\b("
    r"summarize|summary|summarise|overview|tl;?dr|key\s+findings|key\s+points|"
    r"main\s+points|main\s+ideas|highlights|compare|risks|limitations|caveats|"
    r"what\s+is\s+(this|the)\s+(doc|document|pdf|file|paper)\s+about|"
    r"explain\s+(this|the)\s+(doc|document|pdf|file|paper)|"
    r"tell\s+me\s+about\s+(this|the|my)\s+(doc|document|pdf|file|paper)|"
    r"all\s+(sections|topics|phases|steps)"
    r")\b",
    re.I,
)


def _is_broad_query(query: str) -> bool:
    return bool(_BROAD_INTENT_RE.search(query))


class HybridRAGPipeline:
    """End-to-end pipeline: Cache -> Rewrite -> Hybrid RRF -> BGE Rerank & Gate -> Generate."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        sync_manager: Optional[SyncManager] = None,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[BGEReranker] = None,
        rewriter: Optional[QueryRewriter] = None,
        generator: Optional[AnswerGenerator] = None,
        cache: Optional[SemanticCache] = None,
        parser: Optional[DoclingParser] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.parser = parser or DoclingParser(
            max_tokens=self.settings.chunk_max_tokens,
            overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        self.sync_manager = sync_manager or SyncManager(settings=self.settings)
        self.retriever = retriever or HybridRetriever(self.sync_manager, settings=self.settings)
        self.reranker = reranker or BGEReranker(settings=self.settings)
        self.rewriter = rewriter or QueryRewriter(settings=self.settings)
        self.generator = generator or AnswerGenerator(settings=self.settings)
        self.cache = cache or SemanticCache(settings=self.settings)

    def ingest_file(
        self,
        file_path: str | Path,
        source_name: Optional[str] = None,
        tenant_id: str = "default",
    ) -> SyncResult:
        """Parse and atomically sync a document across Qdrant and BM25, then invalidate cache."""
        chunks = self.parser.parse_file(file_path, source_name=source_name)
        if tenant_id and tenant_id != "default":
            chunks = [c.model_copy(update={"tenant_id": tenant_id}) for c in chunks]
        source = source_name or Path(file_path).name
        result = self.sync_manager.sync_document(source=source, chunks=chunks)
        if result.inserted > 0 or result.deleted_stale > 0:
            self.cache.invalidate_tenant(tenant_id or "default")
        return result

    def delete_document(self, source: str, tenant_id: Optional[str] = None) -> DeleteResult:
        """Atomically delete a document from both indexes and invalidate that tenant's cache."""
        result = self.sync_manager.delete_document(source)
        if tenant_id:
            self.cache.invalidate_tenant(tenant_id)
        else:
            self.cache.invalidate_all()
        return result

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Execute the full hybrid RAG pipeline with FinOps telemetry tracking."""
        total_start = time.perf_counter()

        # 1. Redis semantic cache lookup (>0.95 cosine hit, <45ms)
        query_embedding = await asyncio.to_thread(self.sync_manager.embed_query, request.query)
        cache_status = "BYPASS"
        cache_sim: Optional[float] = None
        if request.use_cache and self.cache.enabled:
            cached, cache_sim, cache_ms = self.cache.get(
                query_embedding=query_embedding,
                source_filter=request.source_filter,
                tenant_id=request.tenant_id,
            )
            if cached is not None:
                resp = QueryResponse.model_validate(cached)
                resp.telemetry.cache_status = "HIT"
                resp.telemetry.cache_similarity = cache_sim
                resp.telemetry.retrieval_ms = cache_ms
                resp.telemetry.rerank_ms = 0.0
                resp.telemetry.llm_ms = 0.0
                resp.telemetry.total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                resp.telemetry.estimated_cost_usd = 0.0
                resp.telemetry.prompt_tokens = 0
                resp.telemetry.completion_tokens = 0
                resp.telemetry.total_tokens = 0
                return resp
            cache_status = "MISS"

        # 2. Multi-query rewriting / expansion
        if request.use_query_rewriting:
            expanded_queries = await self.rewriter.rewrite(request.query)
        else:
            expanded_queries = [request.query]

        # 3. Hybrid dense (Qdrant) + BM25 lexical search + RRF (k=60)
        candidates, retrieval_ms = await asyncio.to_thread(
            self.retriever.search,
            queries=expanded_queries,
            source_filter=request.source_filter,
            tenant_id=request.tenant_id,
            top_n=self.settings.rerank_top_n,
            mode="hybrid",
        )

        # 4. Cross-encoder rerank (top-25 -> top-5) + 0.35 abstention gate
        # Bypass the factoid gate on broad/summary intents whenever candidate chunks exist.
        apply_gate = not (_is_broad_query(request.query) and bool(candidates))
        rerank_result = await asyncio.to_thread(
            self.reranker.rerank,
            query=request.query,
            candidates=candidates,
            top_k=request.top_k,
            apply_gate=apply_gate,
        )

        # 5. Abstention short-circuit (avoids hallucination & saves LLM spend!)
        if rerank_result.abstained:
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            return QueryResponse(
                query=request.query,
                expanded_queries=expanded_queries,
                answer=self.generator.build_abstention_answer(
                    rerank_result.abstention_reason or "Relevance score below threshold."
                ),
                abstained=True,
                abstention_reason=rerank_result.abstention_reason,
                citations=[],
                contexts=rerank_result.chunks,
                telemetry=TelemetryHUD(
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_result.elapsed_ms,
                    llm_ms=0.0,
                    total_ms=total_ms,
                    cache_status=cache_status,
                    cache_similarity=cache_sim,
                    model_used="abstention-gate",
                    abstained=True,
                    top_rerank_score=rerank_result.top_score,
                ),
            )

        # 6. LiteLLM failover generation with strict [Source § Page] citations
        gen = await self.generator.generate(request.query, rerank_result.chunks)
        citations = build_citations(rerank_result.chunks)
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        response = QueryResponse(
            query=request.query,
            expanded_queries=expanded_queries,
            answer=gen.answer,
            abstained=False,
            abstention_reason=None,
            citations=citations,
            contexts=rerank_result.chunks,
            telemetry=TelemetryHUD(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_result.elapsed_ms,
                llm_ms=gen.llm_ms,
                total_ms=total_ms,
                cache_status=cache_status,
                cache_similarity=cache_sim,
                model_used=gen.model_used,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                total_tokens=gen.total_tokens,
                estimated_cost_usd=gen.estimated_cost_usd,
                abstained=False,
                top_rerank_score=rerank_result.top_score,
                injection_flags=gen.injection_flags,
            ),
        )

        # Cache successful, grounded responses
        if request.use_cache and self.cache.enabled:
            self.cache.set(
                query=request.query,
                query_embedding=query_embedding,
                payload=response.model_dump(),
                source_filter=request.source_filter,
                tenant_id=request.tenant_id,
            )

        return response

    async def query_stream(self, request: QueryRequest) -> AsyncIterator[dict]:
        """Yield SSE-friendly dict events: stage, token, and final (with citations & telemetry)."""
        total_start = time.perf_counter()
        query_embedding = await asyncio.to_thread(self.sync_manager.embed_query, request.query)
        cache_status = "BYPASS"
        cache_sim: Optional[float] = None

        if request.use_cache and self.cache.enabled:
            cached, cache_sim, cache_ms = self.cache.get(
                query_embedding=query_embedding,
                source_filter=request.source_filter,
                tenant_id=request.tenant_id,
            )
            if cached is not None:
                resp = QueryResponse.model_validate(cached)
                resp.telemetry.cache_status = "HIT"
                resp.telemetry.cache_similarity = cache_sim
                resp.telemetry.retrieval_ms = cache_ms
                resp.telemetry.rerank_ms = 0.0
                resp.telemetry.llm_ms = 0.0
                resp.telemetry.total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                resp.telemetry.estimated_cost_usd = 0.0
                resp.telemetry.prompt_tokens = 0
                resp.telemetry.completion_tokens = 0
                resp.telemetry.total_tokens = 0
                yield {"event": "token", "data": {"text": resp.answer}}
                yield {"event": "done", "data": resp.model_dump()}
                return
            cache_status = "MISS"

        yield {"event": "stage", "data": {"stage": "retrieving"}}
        if request.use_query_rewriting:
            expanded_queries = await self.rewriter.rewrite(request.query)
        else:
            expanded_queries = [request.query]

        candidates, retrieval_ms = await asyncio.to_thread(
            self.retriever.search,
            queries=expanded_queries,
            source_filter=request.source_filter,
            tenant_id=request.tenant_id,
            top_n=self.settings.rerank_top_n,
            mode="hybrid",
        )

        yield {"event": "stage", "data": {"stage": "reranking"}}
        apply_gate = not (_is_broad_query(request.query) and bool(candidates))
        rerank_result = await asyncio.to_thread(
            self.reranker.rerank,
            query=request.query,
            candidates=candidates,
            top_k=request.top_k,
            apply_gate=apply_gate,
        )

        if rerank_result.abstained:
            ans = self.generator.build_abstention_answer(
                rerank_result.abstention_reason or "Relevance score below threshold."
            )
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            resp = QueryResponse(
                query=request.query,
                expanded_queries=expanded_queries,
                answer=ans,
                abstained=True,
                abstention_reason=rerank_result.abstention_reason,
                citations=[],
                contexts=rerank_result.chunks,
                telemetry=TelemetryHUD(
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_result.elapsed_ms,
                    llm_ms=0.0,
                    total_ms=total_ms,
                    cache_status=cache_status,
                    cache_similarity=cache_sim,
                    model_used="abstention-gate",
                    abstained=True,
                    top_rerank_score=rerank_result.top_score,
                ),
            )
            yield {"event": "token", "data": {"text": ans}}
            yield {"event": "done", "data": resp.model_dump()}
            return

        yield {"event": "stage", "data": {"stage": "generating"}}
        final_meta: dict = {}
        async for ev in self.generator.generate_stream(request.query, rerank_result.chunks):
            if ev["type"] == "token":
                yield {"event": "token", "data": {"text": ev["text"]}}
            elif ev["type"] == "final":
                final_meta = ev

        citations = build_citations(rerank_result.chunks)
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
        resp = QueryResponse(
            query=request.query,
            expanded_queries=expanded_queries,
            answer=final_meta.get("answer", ""),
            abstained=False,
            abstention_reason=None,
            citations=citations,
            contexts=rerank_result.chunks,
            telemetry=TelemetryHUD(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_result.elapsed_ms,
                llm_ms=final_meta.get("llm_ms", 0.0),
                total_ms=total_ms,
                cache_status=cache_status,
                cache_similarity=cache_sim,
                model_used=final_meta.get("model_used", "unknown"),
                prompt_tokens=final_meta.get("prompt_tokens", 0),
                completion_tokens=final_meta.get("completion_tokens", 0),
                total_tokens=final_meta.get("total_tokens", 0),
                estimated_cost_usd=final_meta.get("estimated_cost_usd", 0.0),
                abstained=False,
                top_rerank_score=rerank_result.top_score,
                injection_flags=final_meta.get("injection_flags", 0),
            ),
        )
        if request.use_cache and self.cache.enabled:
            self.cache.set(
                query=request.query,
                query_embedding=query_embedding,
                payload=resp.model_dump(),
                source_filter=request.source_filter,
                tenant_id=request.tenant_id,
            )
        yield {"event": "done", "data": resp.model_dump()}
