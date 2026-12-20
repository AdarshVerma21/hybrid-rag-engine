# Changelog

All notable changes to **Production Hybrid RAG Engine** are documented in this file.

## [2.0.0] - 2026-12-20

### Added
- **Clean Light Editorial Web UI (`backend/static/index.html`)** served directly by FastAPI with **Ask**, **Sources**, and **Metrics** views, inline PDF upload, Markdown rendering, clickable `[Source § Page]` / `【Source § Page】` citations, Copy button, and expandable Retrieval Trace.
- **Async background ingestion (`POST /ingest` → `202 Accepted` + `GET /jobs/{job_id}`)** with in-flight duplicate upload deduplication.
- **Smart Auto-OCR (`backend/ingestion/parser.py`)** using `pypdfium2` to detect digital vs. scanned PDFs (`do_ocr=False` on digital PDFs for 1.9–2.1 s warm ingestion while keeping OCR enabled for scanned docs).
- **SSE token streaming (`POST /query/stream`)** emitting `stage`, `token`, and final `done` events.
- **Security & Observability:** optional constant-time `X-API-Key` auth, Redis atomic fixed-window rate limiting, prompt-injection heuristic guard + `<untrusted_context>` delimiters (`5/5` adversarial probes detected & redacted), and single-line JSON logging with `X-Request-ID`.
- **Multi-tenant isolation** across Qdrant payloads, `BM25Plus` lexical index, and Redis Stack HNSW semantic cache.
- **Redis-backed stateless state store (`backend/state_store.py`)** persisting jobs, FinOps totals, and sliding `p50/p95/p99` latencies across restarts and workers.
- **Live benchmark & README demo (`docs/demo.gif`)** with real measured metrics on 4 sample PDFs.

### Fixed
- Upgraded `BM25Okapi` → `BM25Plus` to avoid zero-IDF misses on small corpora.
- Fixed `redis-py` RESP3 dict parsing in `SemanticCache.get()` (verified `1.14 ms` lookup, `28.92 ms` end-to-end cache HIT).
- Offloaded embedding, retrieval, and reranking to worker threads (`asyncio.to_thread`) so FastAPI stays responsive.
- Updated LLM defaults to live fast provider chain: `groq/openai/gpt-oss-120b` → `groq/openai/gpt-oss-20b` → `gemini/gemini-3.8-flash`, with `litellm.drop_params = True`.
