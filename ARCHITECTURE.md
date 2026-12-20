# Architecture Decision Records (ADRs)

## ADR-001: Reciprocal Rank Fusion (RRF, `k=60`) vs. Linear Score Fusion

**Context:**  
We combine dense semantic retrieval from Qdrant (`BAAI/bge-large-en-v1.5`, cosine similarity bounded in `[-1, 1]`) with lexical keyword retrieval from Rank-BM25 (unbounded positive scores dependent on corpus size and term frequency).

**Decision:**  
Use Reciprocal Rank Fusion instead of weighted linear score normalization:

$$
\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60
$$

**Why:**
- Eliminates brittle min-max or z-score normalization between incompatible score distributions.
- Rewards consensus documents appearing near the top of **both** dense and lexical rankings.
- Scale-invariant across corpora, document lengths, and query types (acronyms, IDs, prose).

**Trade-off:**  
RRF discards raw margin magnitude (e.g. a huge gap between rank #1 and rank #2). We compensate by feeding the top-25 fused candidates into a cross-encoder reranker (`BAAI/bge-reranker-base`).

---

## ADR-002: SHA-256 Chunk Deduplication & Atomic Dual-Index Sync

**Context:**  
Hybrid search requires Qdrant and the persisted `rank_bm25` store to stay strictly consistent. Naive re-uploads duplicate chunks, inflate embedding spend, and leave **ghost/stale chunks** after partial page edits.

**Decision:**  
Assign every chunk a deterministic SHA-256 `chunk_id` derived from normalized `(source, page, section, text)` and convert it to a Qdrant UUIDv5. On `sync_document(source, chunks)`:
1. Skip chunk IDs already present in **both** Qdrant and BM25 (zero embedding cost).
2. Embed and upsert only new/modified chunks into Qdrant.
3. Apply additions and stale-hash deletions atomically to BM25 (write `.tmp` + `fsync` + `os.replace`).
4. Delete stale hashes from Qdrant only after BM25 persistence succeeds.
5. Roll back Qdrant and restore BM25 snapshot on any error.

**Edge Case Verified:**  
When a single page of a multi-page PDF is edited, unchanged pages are skipped while the old chunk hash for the edited page is cleanly purged from **both** Qdrant and BM25 (`tests/test_sync.py::test_partial_page_edit_removes_stale_chunks`).

---

## ADR-003: Cross-Encoder Abstention Gate (`threshold = 0.35`)

**Context:**  
LLMs frequently hallucinate confident answers when retrieval returns marginally related passages for out-of-domain or unanswerable queries.

**Decision:**  
Normalize `BAAI/bge-reranker-base` logits via sigmoid into `[0, 1]` and enforce a hard abstention gate at `0.35`. If the highest rerank score is `< 0.35`, short-circuit before calling the LLM and return a structured abstention response.

**Calibration Trade-offs:**
- **Lower threshold (e.g. `0.20`):** Higher recall on paraphrased questions, but more false-positive answers and lower Abstention Precision.
- **Selected threshold (`0.35`):** Strong balance targeting `>= 0.85` Abstention Precision on the 20 negative benchmark probes while preserving answerable recall.
- **Higher threshold (e.g. `0.55`):** Near-zero hallucination, but risks refusing valid short/indirect questions.

**Recommended Action:**  
Re-calibrate `ABSTENTION_THRESHOLD` in `.env` against your own domain PDFs using `python -m evals.run_ablation` and record observed precision/recall shifts here.
