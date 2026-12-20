"""SHA-256 chunk deduplication and atomic Qdrant + persisted BM25 dual-index sync manager."""

from __future__ import annotations

import logging
import os
import pickle
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Plus

from backend.config import Settings, get_settings
from backend.models import DeleteResult, DocumentChunk, RetrievedChunk, SyncResult

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> List[str]:
    """Simple lowercase alphanumeric tokenizer for BM25 indexing and querying."""
    return _TOKEN_PATTERN.findall(text.lower())


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Convert a SHA-256 hex digest deterministically into a Qdrant UUID string."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"hybrid-rag:{chunk_id}"))


class EmbedderProtocol(Protocol):
    """Protocol for dense text embedders (allows clean mocking in unit tests)."""

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = True) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around BAAI/bge-large-en-v1.5."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Optional[object] = None

    def _load(self) -> object:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s on %s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = True) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._load()
        vectors = model.encode(
            list(texts),
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class BM25Store:
    """Thread-safe, atomically persisted Rank-BM25 lexical index."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = Path(index_path)
        self._lock = threading.RLock()
        self._records: Dict[str, dict] = {}
        self._ordered_ids: List[str] = []
        self._bm25: Optional[BM25Plus] = None
        self.load()

    def load(self) -> None:
        """Load persisted BM25 corpus from disk if present."""
        with self._lock:
            if not self.index_path.exists():
                self._records = {}
                self._ordered_ids = []
                self._bm25 = None
                return
            with self.index_path.open("rb") as f:
                payload = pickle.load(f)
            self._records = payload.get("records", {})
            self._rebuild_index()
            logger.info("Loaded BM25 index with %d chunks from %s", len(self._records), self.index_path)

    def _rebuild_index(self) -> None:
        self._ordered_ids = list(self._records.keys())
        if not self._ordered_ids:
            self._bm25 = None
            return
        tokenized_corpus = [self._records[cid]["tokens"] for cid in self._ordered_ids]
        self._bm25 = BM25Plus(tokenized_corpus)

    def _persist_atomic(self) -> None:
        """Persist BM25 records atomically using temp file + os.replace."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.index_path.with_suffix(".pkl.tmp")
        with tmp_path.open("wb") as f:
            pickle.dump({"records": self._records}, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self.index_path)

    def snapshot(self) -> Dict[str, dict]:
        """Return a shallow copy of current records for rollback on dual-index failure."""
        with self._lock:
            return dict(self._records)

    def restore(self, snapshot: Dict[str, dict]) -> None:
        """Restore records from a previous snapshot and persist atomically."""
        with self._lock:
            self._records = dict(snapshot)
            self._rebuild_index()
            self._persist_atomic()

    def get_source_hashes(self, source: str) -> set[str]:
        """Return all currently indexed chunk SHA-256 IDs for a given document source."""
        with self._lock:
            return {cid for cid, rec in self._records.items() if rec["source"] == source}

    def all_hashes(self) -> set[str]:
        with self._lock:
            return set(self._records.keys())

    def apply_delta(self, to_add: List[DocumentChunk], to_delete: Sequence[str]) -> int:
        """Atomically apply additions and deletions, rebuild BM25, and persist to disk."""
        with self._lock:
            deleted = 0
            for cid in to_delete:
                if cid in self._records:
                    del self._records[cid]
                    deleted += 1

            for chunk in to_add:
                self._records[chunk.chunk_id] = {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "tenant_id": getattr(chunk, "tenant_id", "default"),
                    "page": chunk.page,
                    "section": chunk.section,
                    "content_type": chunk.content_type,
                    "chunk_index": chunk.chunk_index,
                    "tokens": tokenize(chunk.text),
                }

            self._rebuild_index()
            self._persist_atomic()
            return deleted

    def delete_source(self, source: str) -> int:
        """Delete all records matching `source` and persist atomically."""
        with self._lock:
            stale = [cid for cid, rec in self._records.items() if rec["source"] == source]
            if not stale:
                return 0
            return self.apply_delta(to_add=[], to_delete=stale)

    def list_documents(self, tenant_id: Optional[str] = None) -> Dict[str, int]:
        """Return mapping of source filename -> indexed chunk count, optionally scoped by tenant."""
        with self._lock:
            counts: Dict[str, int] = {}
            for rec in self._records.values():
                if tenant_id and rec.get("tenant_id", "default") != tenant_id:
                    continue
                src = rec["source"]
                counts[src] = counts.get(src, 0) + 1
            return dict(sorted(counts.items()))

    def search(
        self,
        query: str,
        top_k: int = 25,
        source_filter: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Perform lexical BM25 search with optional metadata source and tenant filter."""
        with self._lock:
            if not self._bm25 or not self._ordered_ids:
                return []
            query_tokens = tokenize(query)
            if not query_tokens:
                return []

            scores = self._bm25.get_scores(query_tokens)
            query_term_set = set(query_tokens)
            ranked: List[tuple[float, str]] = []
            for idx, cid in enumerate(self._ordered_ids):
                score = float(scores[idx])
                rec = self._records[cid]
                if not (query_term_set & set(rec["tokens"])):
                    continue
                if score <= 0.0:
                    continue
                if source_filter and rec["source"] != source_filter:
                    continue
                if tenant_id and rec.get("tenant_id", "default") != tenant_id:
                    continue
                ranked.append((score, cid))

            ranked.sort(key=lambda pair: pair[0], reverse=True)
            results: List[RetrievedChunk] = []
            for rank, (score, cid) in enumerate(ranked[:top_k], start=1):
                rec = self._records[cid]
                results.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        text=rec["text"],
                        source=rec["source"],
                        page=rec["page"],
                        section=rec["section"],
                        content_type=rec["content_type"],
                        bm25_score=score,
                        retrieval_rank=rank,
                    )
                )
            return results


class SyncManager:
    """Atomically keeps Qdrant dense vectors and persisted BM25 index in sync via SHA-256."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        qdrant_client: Optional[QdrantClient] = None,
        embedder: Optional[EmbedderProtocol] = None,
        bm25_store: Optional[BM25Store] = None,
        vector_size: Optional[int] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = self.settings.qdrant_collection
        self.vector_size = vector_size or self.settings.embedding_dim
        self._lock = threading.RLock()

        self.qdrant = qdrant_client or QdrantClient(
            host=self.settings.qdrant_host,
            port=self.settings.qdrant_port,
            api_key=self.settings.qdrant_api_key,
        )
        self.embedder: EmbedderProtocol = embedder or SentenceTransformerEmbedder(
            model_name=self.settings.embedding_model,
            device=self.settings.reranker_device,
        )
        self.bm25 = bm25_store or BM25Store(self.settings.bm25_path)
        self.ensure_collection()

    def ensure_collection(self) -> None:
        """Create the Qdrant collection if it does not exist."""
        collections = [c.name for c in self.qdrant.get_collections().collections]
        if self.collection_name not in collections:
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d, distance=COSINE)",
                self.collection_name,
                self.vector_size,
            )

    def _get_qdrant_source_hashes(self, source: str) -> set[str]:
        """Scroll Qdrant for all chunk_ids belonging to `source`."""
        hashes: set[str] = set()
        offset = None
        source_filter = Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=source))]
        )
        while True:
            points, next_offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                scroll_filter=source_filter,
                limit=256,
                offset=offset,
                with_payload=["chunk_id"],
                with_vectors=False,
            )
            for pt in points:
                cid = (pt.payload or {}).get("chunk_id")
                if cid:
                    hashes.add(cid)
            if next_offset is None:
                break
            offset = next_offset
        return hashes

    def sync_document(self, source: str, chunks: List[DocumentChunk]) -> SyncResult:
        """Atomically synchronize a document across Qdrant and BM25 using SHA-256 deduplication.

        Edge cases handled:
        - Re-uploading an unchanged document skips all embeddings and upserts.
        - Partial page edits insert only new/changed chunk hashes and purge stale hashes
          for the same `source` from BOTH indexes so ghost chunks never pollute retrieval.
        - If BM25 persistence fails after Qdrant mutation, Qdrant mutations are rolled back.
        """
        started = time.perf_counter()

        # Deduplicate incoming chunks while preserving order
        unique_incoming: Dict[str, DocumentChunk] = {}
        for chunk in chunks:
            unique_incoming.setdefault(chunk.chunk_id, chunk)

        with self._lock:
            existing_bm25 = self.bm25.get_source_hashes(source)
            existing_qdrant = self._get_qdrant_source_hashes(source)
            existing_for_source = existing_bm25 | existing_qdrant

            incoming_ids = set(unique_incoming.keys())
            to_add_ids = [cid for cid in unique_incoming if cid not in (existing_bm25 & existing_qdrant)]
            to_delete_ids = sorted(existing_for_source - incoming_ids)
            skipped = len(incoming_ids & (existing_bm25 & existing_qdrant))

            to_add = [unique_incoming[cid] for cid in to_add_ids]
            bm25_snapshot = self.bm25.snapshot()
            inserted_point_ids: List[str] = []

            try:
                # Step 1: Embed and upsert new chunks into Qdrant
                if to_add:
                    vectors = self.embedder.encode(
                        [c.text for c in to_add], normalize_embeddings=True
                    )
                    points = [
                        PointStruct(
                            id=chunk_id_to_point_id(chunk.chunk_id),
                            vector=vectors[i].tolist(),
                            payload={
                                "chunk_id": chunk.chunk_id,
                                "text": chunk.text,
                                "source": chunk.source,
                                "tenant_id": getattr(chunk, "tenant_id", "default"),
                                "page": chunk.page,
                                "section": chunk.section,
                                "content_type": chunk.content_type,
                                "chunk_index": chunk.chunk_index,
                            },
                        )
                        for i, chunk in enumerate(to_add)
                    ]
                    self.qdrant.upsert(collection_name=self.collection_name, points=points, wait=True)
                    inserted_point_ids = [str(p.id) for p in points]

                # Step 2: Update and atomically persist BM25 index
                if to_add or to_delete_ids:
                    self.bm25.apply_delta(to_add=to_add, to_delete=to_delete_ids)

                # Step 3: Remove stale chunk hashes from Qdrant only after BM25 succeeds
                if to_delete_ids:
                    stale_point_ids = [chunk_id_to_point_id(cid) for cid in to_delete_ids]
                    self.qdrant.delete(
                        collection_name=self.collection_name,
                        points_selector=PointIdsList(points=stale_point_ids),
                        wait=True,
                    )
            except Exception as exc:
                logger.error("Atomic sync failed for '%s': %s — rolling back", source, exc)
                if inserted_point_ids:
                    try:
                        self.qdrant.delete(
                            collection_name=self.collection_name,
                            points_selector=PointIdsList(points=inserted_point_ids),
                            wait=True,
                        )
                    except Exception as rb_exc:
                        logger.critical("Qdrant rollback failed for '%s': %s", source, rb_exc)
                try:
                    self.bm25.restore(bm25_snapshot)
                except Exception as rb_exc:
                    logger.critical("BM25 rollback failed for '%s': %s", source, rb_exc)
                raise

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        result = SyncResult(
            source=source,
            total_chunks=len(unique_incoming),
            inserted=len(to_add),
            skipped_duplicates=skipped,
            deleted_stale=len(to_delete_ids),
            elapsed_ms=round(elapsed_ms, 2),
        )
        logger.info("Synced '%s': %s", source, result.model_dump())
        return result

    def delete_document(self, source: str) -> DeleteResult:
        """Atomically purge all chunks for `source` from both Qdrant and BM25."""
        started = time.perf_counter()
        with self._lock:
            qdrant_hashes = self._get_qdrant_source_hashes(source)
            bm25_snapshot = self.bm25.snapshot()
            deleted_bm25 = 0
            deleted_qdrant = len(qdrant_hashes)

            try:
                deleted_bm25 = self.bm25.delete_source(source)
                if qdrant_hashes:
                    point_ids = [chunk_id_to_point_id(cid) for cid in qdrant_hashes]
                    self.qdrant.delete(
                        collection_name=self.collection_name,
                        points_selector=PointIdsList(points=point_ids),
                        wait=True,
                    )
            except Exception as exc:
                logger.error("Atomic delete failed for '%s': %s — restoring BM25", source, exc)
                self.bm25.restore(bm25_snapshot)
                raise

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return DeleteResult(
            source=source,
            deleted_qdrant=deleted_qdrant,
            deleted_bm25=deleted_bm25,
            elapsed_ms=round(elapsed_ms, 2),
        )

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string for dense search or semantic cache lookup."""
        vec = self.embedder.encode([query], normalize_embeddings=True)
        return vec[0].tolist()

    def list_documents(self, tenant_id: Optional[str] = None) -> Dict[str, int]:
        """Return indexed sources and their chunk counts, optionally filtered by tenant."""
        return self.bm25.list_documents(tenant_id=tenant_id)
