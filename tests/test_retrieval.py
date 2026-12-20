"""Unit tests for Reciprocal Rank Fusion (RRF) and cross-encoder abstention gate."""

from __future__ import annotations

from typing import Sequence, Tuple

from backend.models import RetrievedChunk
from backend.retrieval.hybrid_search import reciprocal_rank_fusion
from backend.retrieval.reranker import BGEReranker


class StubCrossEncoder:
    def __init__(self, scores: Sequence[float]) -> None:
        self._scores = list(scores)

    def predict(self, pairs: Sequence[Tuple[str, str]]) -> Sequence[float]:
        return self._scores[: len(pairs)]


def _chunk(cid: str, text: str, dense: float | None = None, bm25: float | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        text=text,
        source="doc.pdf",
        page=1,
        section="Test",
        dense_score=dense,
        bm25_score=bm25,
    )


def test_rrf_boosts_consensus_documents():
    dense_list = [
        _chunk("a", "alpha", dense=0.91),
        _chunk("b", "beta", dense=0.88),
        _chunk("c", "gamma", dense=0.80),
    ]
    bm25_list = [
        _chunk("b", "beta", bm25=12.4),
        _chunk("d", "delta", bm25=9.1),
        _chunk("a", "alpha", bm25=7.2),
    ]
    fused = reciprocal_rank_fusion([dense_list, bm25_list], k=60, top_n=5)
    assert fused[0].chunk_id == "b"
    assert fused[0].dense_score == 0.88
    assert fused[0].bm25_score == 12.4
    assert fused[0].rrf_score > fused[2].rrf_score


def test_reranker_triggers_abstention_below_threshold():
    candidates = [_chunk("x", "unrelated text"), _chunk("y", "other noise")]
    reranker = BGEReranker(model=StubCrossEncoder([0.12, 0.28]), threshold=0.35)
    result = reranker.rerank("What is the Mars colony tax rate?", candidates, top_k=5)
    assert result.abstained is True
    assert result.top_score == 0.28
    assert "0.35" in (result.abstention_reason or "")


def test_reranker_passes_above_threshold_and_orders_desc():
    candidates = [_chunk("x", "low match"), _chunk("y", "high match"), _chunk("z", "mid match")]
    reranker = BGEReranker(model=StubCrossEncoder([0.22, 0.91, 0.64]), threshold=0.35)
    result = reranker.rerank("What is the SLA?", candidates, top_k=2)
    assert result.abstained is False
    assert [c.chunk_id for c in result.chunks] == ["y", "z"]
    assert result.top_score == 0.91
