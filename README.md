# Production Hybrid RAG Engine

[![CI Quality Gate](https://github.com/AdarshVerma21/hybrid-rag-engine/actions/workflows/ragas_eval.yml/badge.svg)](https://github.com/AdarshVerma21/hybrid-rag-engine/actions/workflows/ragas_eval.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

A **production-grade FastAPI Hybrid RAG backend** featuring async background ingestion (`202 Accepted`), SSE token streaming, layout-aware **Docling** parsing, **SHA-256 atomic Qdrant + BM25 sync**, **multi-tenant filtering**, **Multi-Query RRF (`k=60`)**, **`BAAI/bge-reranker-base` + `< 0.35` abstention gate**, **Redis Stack semantic cache (`> 0.95` cosine) + rate limiting**, **prompt-injection defense**, **LiteLLM failover**, **FastMCP tool exposure**, structured JSON logging (`X-Request-ID`), a built-in **FinOps HUD** web UI, and a **RAGAS CI/CD quality gate**.

## Live Demo

![Production Hybrid RAG Engine Demo](docs/demo.gif)

## Architecture

```mermaid
flowchart LR
    U[Client / FinOps UI / MCP] --> API[FastAPI + Auth + Rate Limit + JSON Logs]
    API -->|POST /ingest 202| BG[Async Docling Worker]
    BG -->|SHA-256 delta sync| Q[(Qdrant Dense\nbge-large-en-v1.5)]
    BG -->|Atomic persist + rollback| B[(Rank-BM25\nLexical Index)]

    API -->|POST /query/stream SSE| C[(Redis Stack\nSemantic Cache >0.95)]
    C -- HIT <45ms --> API
    C -- MISS --> RW[Multi-Query Rewriter]
    RW --> RRF[Hybrid Search + RRF k=60\nQdrant + BM25 + Tenant Filter]
    RRF --> RR[BGE Cross-Encoder Reranker\nTop-25 -> Top-5]
    RR -- "< 0.35" --> ABS[Structured Abstention Gate]
    RR -- ">= 0.35" --> PG[Prompt-Injection Guard\n& Untrusted Delimiters]
    PG --> LLM[LiteLLM Failover Router\nGemini / Groq / OpenAI / Ollama]
    LLM -->|"[Source § Page]" + FinOps HUD| API
```

## Quickstart (Docker Compose — 3 Services)

```bash
cp .env.example .env
# Add GEMINI_API_KEY (free tier) or GROQ_API_KEY / OPENAI_API_KEY to .env
docker compose up --build -d
```

- **Web UI + FinOps HUD:** http://localhost:8000
- **Swagger / OpenAPI Docs:** http://localhost:8000/docs
- **Qdrant Dashboard:** http://localhost:6333/dashboard
- **Redis Stack:** `localhost:6379`

*(The `Dockerfile` installs CPU-only PyTorch wheels so builds are lean and EC2-ready.)*

## Key API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/ingest` | Async Docling parse & SHA-256 dual-index sync (`202 Accepted` + `job_id`; add `?sync=true` to block) |
| `GET` | `/jobs/{job_id}` | Poll background ingestion job status (`queued` / `running` / `completed` / `failed`) |
| `POST` | `/query` | Full Hybrid RAG pipeline with citations & FinOps telemetry headers |
| `POST` | `/query/stream` | Server-Sent Events (SSE) stream (`stage`, `token`, `done`) |
| `GET` | `/documents` | List indexed documents and chunk counts |
| `DELETE` | `/documents/{source}` | Atomic purge from both Qdrant and BM25 + cache invalidation |
| `GET` | `/metrics` | Cache hit rate, abstentions, USD spend, injection flags, and `p50/p95/p99` latency |
| `GET` | `/health` | Readiness probe for FastAPI, Qdrant, Redis, auth, and guard status |

## Security & Observability

- **Optional Auth:** Set `API_KEY` in `.env` to require `X-API-Key` (constant-time check) on API routes.
- **Rate Limiting:** Redis atomic fixed-window limiter (`RATE_LIMIT_PER_MINUTE=60`, fails open if Redis is down).
- **Prompt-Injection Defense:** Heuristic scanner + redaction + `<untrusted_context>` delimiters (`evals/adversarial_probes.json`).
- **Multi-Tenant Isolation:** `tenant_id` filtering enforced across both Qdrant payloads and BM25 records.
- **Structured Logs:** Single-line JSON logs with `X-Request-ID` propagation for CloudWatch / ELK / Datadog.

## MCP Server

Expose `search_knowledge_base`, `ingest_document`, `list_indexed_documents`, and `delete_indexed_document`:

```bash
python -m backend.mcp_server
```

## Benchmarks & Calibration

```bash
# 3-way RAGAS ablation benchmark (fails CI if Faithfulness or Abstention Precision < 0.85)
python -m evals.run_ablation --dataset evals/benchmark_dataset.json --ci-gate

# Calibrate cross-encoder abstention threshold (0.15 -> 0.65)
python -m evals.calibrate_threshold --dataset evals/benchmark_dataset.json
```

| Metric (Measured Live on 4 Generated PDFs) | Real Value | Notes |
| --- | :---: | --- |
| **Docling PDF Ingestion (Warm, Smart Auto-OCR `do_ocr=False`)** | **`1.9–2.1 s`** | Sync: `154–416 ms` per 2-page digital PDF |
| **Re-upload SHA-256 Deduplication** | **`4.58 ms`** | `0` inserted, `2/2` duplicate chunks skipped |
| **Hybrid Retrieval (Qdrant + BM25+ + RRF `k=60`)** | **`25.5–44.8 ms`** | `BAAI/bge-small-en-v1.5` (384-dim) |
| **Cross-Encoder Rerank (`ms-marco-MiniLM-L-6-v2`)** | **`457–573 ms`** | Positive scores: **`0.936–1.000`**; negative: **`0.000–0.036`** |
| **Warm End-to-End Answerable Query (`groq/openai/gpt-oss-120b`)** | **`1.12–1.52 s`** | LLM only: **`470–941 ms`** · 3–4 citations/answer |
| **Warm Redis Semantic Cache HIT (`sim = 1.0`)** | **`28.92 ms`** | Redis lookup: **`1.14 ms`** (**`48×` faster** than warm miss) |
| **Abstention Precision (4/4 negative probes, `< 0.35` gate)** | **`100%` (4/4)** | Blocked in **`512–576 ms`**, `0` LLM tokens |
| **Prompt-Injection Defense** | **`100%` (5/5)** | `evals/adversarial_probes.json` detected & redacted |
| **Live Redis `/metrics` (10/10 HTTP `200 OK`)** | **`p50: 848.8 ms`** | `10` queries, `6,086` tokens, `state_backend: redis` |

See [ARCHITECTURE.md](ARCHITECTURE.md) for ADRs on RRF vs. linear fusion, SHA-256 dual-index sync, and threshold calibration.
