"""Async FastAPI application with FinOps telemetry, SSE streaming, async ingestion jobs,
optional API-key auth, Redis rate limiting, and structured JSON logging."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import get_settings
from backend.ingestion.parser import SUPPORTED_EXTENSIONS
from backend.logging_config import configure_json_logging, request_id_ctx
from backend.models import DeleteResult, IngestJobStatus, QueryRequest, QueryResponse, SyncResult
from backend.pipeline import HybridRAGPipeline
from backend.security import RedisRateLimiter, verify_api_key
from backend.state_store import RedisStateStore

settings = get_settings()
configure_json_logging(settings.log_level)
logger = logging.getLogger(__name__)

# Stateless Redis-backed stores (shared across Uvicorn workers and survive restarts)
state_store = RedisStateStore(settings.redis_url)
pipeline: HybridRAGPipeline | None = None
rate_limiter = RedisRateLimiter(settings.redis_url, limit_per_minute=settings.rate_limit_per_minute)


def _record_query_metrics(telemetry) -> None:
    state_store.record_query(telemetry)


def get_pipeline() -> HybridRAGPipeline:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is still initializing.")
    return pipeline


def _warmup_models_background(rag: HybridRAGPipeline) -> None:
    """Warm embedding and reranker models in a daemon thread so startup stays non-blocking."""
    try:
        rag.sync_manager.embed_query("warmup")
        rag.reranker._load_model()
        logger.info("Background model warmup complete (embedder + reranker ready in RAM).")
    except Exception as exc:
        logger.warning("Background model warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipeline
    import threading

    settings.uploads_path.mkdir(parents=True, exist_ok=True)
    logger.info("Initializing Hybrid RAG Pipeline...")
    pipeline = HybridRAGPipeline(settings=settings)
    threading.Thread(target=_warmup_models_background, args=(pipeline,), daemon=True).start()
    logger.info("Hybrid RAG Pipeline ready.")
    yield
    logger.info("Shutting down Hybrid RAG Engine.")


app = FastAPI(
    title="Production Hybrid RAG Engine",
    version="2.0.0",
    description=(
        "Production FastAPI Hybrid RAG backend: Docling layout-aware ingestion, "
        "async background jobs (202), SHA-256 atomic Qdrant + BM25 sync, "
        "multi-tenant filtering, RRF (k=60), BGE reranker + 0.35 abstention gate, "
        "Redis semantic cache + rate limiting, SSE streaming, prompt-injection guard, "
        "LiteLLM failover, FastMCP exposure, and live FinOps HUD."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def observability_and_guard_middleware(request: Request, call_next):
    """Attach X-Request-ID, enforce optional API-key auth & Redis rate limit, log latency."""
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    token = request_id_ctx.set(req_id)
    started = time.perf_counter()
    try:
        # Protect mutating/query API routes (keep UI, docs, and health open)
        if request.url.path in {"/query", "/query/stream", "/ingest"} or request.url.path.startswith("/documents/"):
            verify_api_key(request, settings.api_key)
            client_ip = request.client.host if request.client else "unknown"
            allowed, remaining = rate_limiter.check(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Try again in a minute."},
                    headers={"X-Request-ID": req_id, "X-RateLimit-Remaining": "0"},
                )
        else:
            remaining = settings.rate_limit_per_minute

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-App-Name"] = settings.app_name
        return response
    finally:
        request_id_ctx.reset(token)


STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_ui():
    """Serve the built-in FastAPI FinOps HUD web UI."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse({"message": "Hybrid RAG Engine API running. Visit /docs for Swagger UI."})
    return FileResponse(index_file)


@app.get("/health")
async def health() -> dict:
    """Service health check (FastAPI, Qdrant, Redis, BM25)."""
    qdrant_ok = False
    redis_ok = False
    doc_count = 0
    if pipeline is not None:
        try:
            pipeline.sync_manager.qdrant.get_collections()
            qdrant_ok = True
        except Exception:
            qdrant_ok = False
        redis_ok = pipeline.cache.health_check()
        doc_count = len(pipeline.sync_manager.list_documents())

    return {
        "status": "ok" if pipeline is not None else "initializing",
        "version": "2.0.0",
        "qdrant": qdrant_ok,
        "redis": redis_ok,
        "indexed_documents": doc_count,
        "abstention_threshold": settings.abstention_threshold,
        "rrf_k": settings.rrf_k,
        "auth_enabled": bool(settings.api_key),
        "rate_limit_per_min": settings.rate_limit_per_minute,
        "prompt_injection_guard": settings.prompt_injection_guard,
    }


@app.get("/metrics")
async def metrics() -> dict:
    """Aggregate FinOps telemetry + p50/p95/p99 latency percentiles (persisted in Redis)."""
    return state_store.get_metrics()


@app.get("/documents")
async def list_documents(tenant_id: str | None = Query(default=None)) -> dict:
    """Return indexed documents and their chunk counts (optionally scoped by tenant_id)."""
    rag = get_pipeline()
    return {"documents": rag.sync_manager.list_documents(tenant_id=tenant_id)}


def _run_ingest_job(job_id: str, dest_path: Path, filename: str, tenant_id: str) -> None:
    job = state_store.get_job(job_id)
    if job is None:
        return
    job.status = "running"
    job.updated_at = time.time()
    state_store.save_job(job)
    try:
        rag = get_pipeline()
        result = rag.ingest_file(dest_path, source_name=filename, tenant_id=tenant_id)
        job.result = result
        job.status = "completed"
    except Exception as exc:
        logger.exception("Background ingest job %s failed for '%s'", job_id, filename)
        job.error = str(exc)
        job.status = "failed"
    finally:
        job.updated_at = time.time()
        state_store.save_job(job)


@app.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    tenant_id: str = Form(default="default"),
    sync: bool = Query(default=False, description="Set true to wait synchronously instead of 202 async job."),
):
    """Upload a document, parse with Docling, and sync atomically into Qdrant + BM25.

    Defaults to **async background processing** (`202 Accepted` + `job_id`).
    Poll `GET /jobs/{job_id}` until status is `completed` or `failed`.
    """
    rag = get_pipeline()
    filename = Path(file.filename or "upload.bin").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    dest_path = settings.uploads_path / filename
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    if sync:
        try:
            return rag.ingest_file(dest_path, source_name=filename, tenant_id=tenant_id)
        except Exception as exc:
            logger.exception("Sync ingestion failed for '%s'", filename)
            raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}") from exc

    # Deduplicate concurrent in-flight uploads for the same (tenant_id, source)
    for existing in state_store.list_jobs(limit=50):
        if (
            existing.source == filename
            and existing.tenant_id == tenant_id
            and existing.status in {"queued", "running"}
        ):
            logger.info("Reusing in-flight ingest job %s for '%s' (tenant=%s)", existing.job_id, filename, tenant_id)
            return JSONResponse(status_code=202, content=existing.model_dump())

    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    job = IngestJobStatus(
        job_id=job_id,
        source=filename,
        tenant_id=tenant_id,
        status="queued",
        created_at=now,
        updated_at=now,
    )
    state_store.save_job(job)
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _run_ingest_job, job_id, dest_path, filename, tenant_id)
    return JSONResponse(status_code=202, content=job.model_dump())


@app.get("/jobs")
async def list_jobs() -> dict:
    """List recent asynchronous ingestion jobs (persisted in Redis)."""
    return {"jobs": [j.model_dump() for j in state_store.list_jobs(limit=50)]}


@app.get("/jobs/{job_id}", response_model=IngestJobStatus)
async def get_job_status(job_id: str) -> IngestJobStatus:
    """Poll status of an asynchronous background ingestion job."""
    job = state_store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.delete("/documents/{source}", response_model=DeleteResult)
async def delete_document(source: str, tenant_id: str | None = Query(default=None)) -> DeleteResult:
    """Atomically purge a document from both Qdrant and BM25 indexes."""
    rag = get_pipeline()
    try:
        return rag.delete_document(source, tenant_id=tenant_id)
    except Exception as exc:
        logger.exception("Delete failed for '%s'", source)
        raise HTTPException(status_code=500, detail=f"Delete error: {exc}") from exc


@app.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest) -> JSONResponse:
    """Run hybrid RAG pipeline with semantic cache, RRF, BGE rerank, gate, and FinOps HUD."""
    rag = get_pipeline()
    try:
        result = await rag.query(request)
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=f"Query error: {exc}") from exc

    result.telemetry.request_id = request_id_ctx.get()
    _record_query_metrics(result.telemetry)

    t = result.telemetry
    headers = {
        "X-Cache-Status": t.cache_status,
        "X-Retrieval-Ms": f"{t.retrieval_ms:.2f}",
        "X-Rerank-Ms": f"{t.rerank_ms:.2f}",
        "X-LLM-Ms": f"{t.llm_ms:.2f}",
        "X-Total-Tokens": str(t.total_tokens),
        "X-Estimated-Cost-USD": f"{t.estimated_cost_usd:.6f}",
        "X-Abstained": str(t.abstained).lower(),
        "X-Injection-Flags": str(t.injection_flags),
    }
    return JSONResponse(content=result.model_dump(), headers=headers)


@app.post("/query/stream")
async def query_knowledge_base_stream(request: QueryRequest):
    """Stream retrieval stages, answer tokens, citations, and final FinOps telemetry via SSE."""
    rag = get_pipeline()
    req_id = request_id_ctx.get()

    async def event_generator():
        try:
            async for event in rag.query_stream(request):
                ev_name = event["event"]
                data = event["data"]
                if ev_name == "done":
                    telemetry = data.get("telemetry", {})
                    telemetry["request_id"] = req_id
                    from backend.models import TelemetryHUD

                    _record_query_metrics(TelemetryHUD.model_validate(telemetry))
                yield f"event: {ev_name}\ndata: {json.dumps(data)}\n\n"
        except Exception as exc:
            logger.exception("Streaming query failed")
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
