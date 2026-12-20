"""Unit tests for SHA-256 deduplication and atomic Qdrant + BM25 dual-index sync."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from qdrant_client import QdrantClient

from backend.config import Settings
from backend.ingestion.parser import DoclingParser
from backend.ingestion.sync_manager import BM25Store, SyncManager
from backend.models import DocumentChunk


class FakeEmbedder:
    """Deterministic lightweight embedder for fast, offline unit tests."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: int = 0

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = True) -> np.ndarray:
        self.calls += len(texts)
        vectors = []
        for text in texts:
            seed = sum(ord(ch) for ch in text) % 10000
            rng = np.random.default_rng(seed)
            vec = rng.normal(size=self.dim).astype(np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors) if vectors else np.empty((0, self.dim), dtype=np.float32)


@pytest.fixture()
def sync_env(tmp_path: Path):
    bm25_path = tmp_path / "bm25_index.pkl"
    settings = Settings(
        qdrant_collection="test_hybrid_rag",
        bm25_index_path=str(bm25_path),
        embedding_dim=8,
    )
    qdrant = QdrantClient(":memory:")
    embedder = FakeEmbedder(dim=8)
    bm25 = BM25Store(bm25_path)
    manager = SyncManager(
        settings=settings,
        qdrant_client=qdrant,
        embedder=embedder,
        bm25_store=bm25,
        vector_size=8,
    )
    return manager, qdrant, embedder, bm25_path


def test_initial_sync_and_skip_duplicates(sync_env):
    manager, qdrant, embedder, _ = sync_env
    chunks = [
        DocumentChunk.create("Alpha quarterly revenue grew 20%.", "report.pdf", page=1, section="Summary"),
        DocumentChunk.create("Operating margin reached 18.5%.", "report.pdf", page=2, section="Financials"),
    ]

    first = manager.sync_document("report.pdf", chunks)
    assert first.inserted == 2
    assert first.skipped_duplicates == 0
    assert first.deleted_stale == 0
    assert embedder.calls == 2

    # Re-upload identical document — zero embeddings or writes
    second = manager.sync_document("report.pdf", chunks)
    assert second.inserted == 0
    assert second.skipped_duplicates == 2
    assert second.deleted_stale == 0
    assert embedder.calls == 2

    assert manager.list_documents() == {"report.pdf": 2}
    assert qdrant.count("test_hybrid_rag").count == 2


def test_partial_page_edit_removes_stale_chunks(sync_env):
    manager, qdrant, embedder, bm25_path = sync_env
    original = [
        DocumentChunk.create("Page one unchanged policy.", "policy.md", page=1, section="Overview"),
        DocumentChunk.create("Page two old retention limit is 30 days.", "policy.md", page=2, section="Retention"),
    ]
    manager.sync_document("policy.md", original)
    assert qdrant.count("test_hybrid_rag").count == 2

    # Edit page 2 only
    updated = [
        DocumentChunk.create("Page one unchanged policy.", "policy.md", page=1, section="Overview"),
        DocumentChunk.create("Page two new retention limit is 90 days.", "policy.md", page=2, section="Retention"),
    ]
    res = manager.sync_document("policy.md", updated)
    assert res.inserted == 1
    assert res.skipped_duplicates == 1
    assert res.deleted_stale == 1
    assert qdrant.count("test_hybrid_rag").count == 2

    # Reload BM25 from disk to confirm atomic persistence
    reloaded = BM25Store(bm25_path)
    old_hits = reloaded.search("30 days", top_k=5, source_filter="policy.md")
    new_hits = reloaded.search("90 days", top_k=5, source_filter="policy.md")
    assert len(old_hits) == 0
    assert len(new_hits) == 1
    assert "90 days" in new_hits[0].text


def test_atomic_delete_document(sync_env):
    manager, qdrant, _, bm25_path = sync_env
    doc_a = [DocumentChunk.create("Document A content about Kubernetes.", "a.md", page=1, section="Infra")]
    doc_b = [DocumentChunk.create("Document B content about Terraform.", "b.md", page=1, section="IaC")]
    manager.sync_document("a.md", doc_a)
    manager.sync_document("b.md", doc_b)

    deleted = manager.delete_document("a.md")
    assert deleted.deleted_qdrant == 1
    assert deleted.deleted_bm25 == 1
    assert qdrant.count("test_hybrid_rag").count == 1
    assert manager.list_documents() == {"b.md": 1}

    reloaded = BM25Store(bm25_path)
    assert len(reloaded.search("Kubernetes", top_k=5)) == 0
    assert len(reloaded.search("Terraform", top_k=5)) == 1


def test_rollback_on_bm25_failure(sync_env, monkeypatch):
    manager, qdrant, _, _ = sync_env
    chunks = [DocumentChunk.create("Important atomic chunk.", "safe.md", page=1, section="Safety")]

    def boom(*args, **kwargs):
        raise RuntimeError("Simulated disk failure")

    monkeypatch.setattr(manager.bm25, "apply_delta", boom)
    with pytest.raises(RuntimeError, match="Simulated disk failure"):
        manager.sync_document("safe.md", chunks)

    # Qdrant must have rolled back the inserted point
    assert qdrant.count("test_hybrid_rag").count == 0
    assert manager.list_documents() == {}


def test_markdown_parser_preserves_sections_and_tables(tmp_path: Path):
    md_file = tmp_path / "architecture.md"
    md_file.write_text(
        "# System Overview\n\nThis engine uses hybrid retrieval.\n\n"
        "## Metrics\n\n| Metric | Target |\n| --- | --- |\n| Faithfulness | 0.85 |\n",
        encoding="utf-8",
    )
    parser = DoclingParser(max_tokens=128, overlap_tokens=16)
    chunks = parser.parse_file(md_file)
    assert len(chunks) >= 2
    assert any(c.section == "System Overview" and c.content_type == "text" for c in chunks)
    assert any(c.section == "Metrics" and c.content_type == "table" for c in chunks)
