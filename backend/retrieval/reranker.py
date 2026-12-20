"""Cross-encoder reranker (BAAI/bge-reranker-base) with calibrated 0.35 abstention gate."""

from __future__ import annotations

import logging
import math
import time
from typing import List, Optional, Protocol, Sequence, Tuple

from pydantic import BaseModel

from backend.config import Settings, get_settings
from backend.models import RetrievedChunk

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    """Map unbounded cross-encoder logits to [0, 1] probability-like scores."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderProtocol(Protocol):
    """Protocol for cross-encoder scorers (enables clean unit testing)."""

    def predict(self, pairs: Sequence[Tuple[str, str]]) -> Sequence[float]: ...


class RerankResult(BaseModel):
    """Output of the reranking stage plus abstention gate decision."""

    chunks: List[RetrievedChunk]
    abstained: bool
    abstention_reason: Optional[str] = None
    top_score: Optional[float] = None
    elapsed_ms: float


class BGEReranker:
    """Scores top-25 candidates with BAAI/bge-reranker-base, returns top-5, gates at < 0.35."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model: Optional[CrossEncoderProtocol] = None,
        threshold: Optional[float] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.reranker_model
        self.device = self.settings.reranker_device
        self.threshold = (
            self.settings.abstention_threshold if threshold is None else threshold
        )
        self._model: Optional[CrossEncoderProtocol] = model

    def _load_model(self) -> CrossEncoderProtocol:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker %s on %s", self.model_name, self.device)
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: Optional[int] = None,
        apply_gate: bool = True,
    ) -> RerankResult:
        """Rerank candidates and trigger structured abstention if top score < threshold."""
        started = time.perf_counter()
        final_k = top_k or self.settings.final_top_k

        if not candidates:
            return RerankResult(
                chunks=[],
                abstained=apply_gate,
                abstention_reason="No relevant chunks found in the indexed knowledge base." if apply_gate else None,
                top_score=0.0,
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        pool = candidates[: self.settings.rerank_top_n]
        model = self._load_model()
        pairs = [(query, c.text) for c in pool]
        raw_scores = model.predict(pairs)

        scored: List[RetrievedChunk] = []
        for chunk, raw in zip(pool, raw_scores):
            raw_float = float(raw)
            # If the scorer returns logits outside [0, 1], apply sigmoid normalization.
            prob = raw_float if 0.0 <= raw_float <= 1.0 else _sigmoid(raw_float)
            item = chunk.model_copy()
            item.rerank_score = round(prob, 4)
            scored.append(item)

        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        top_chunks = scored[:final_k]
        top_score = top_chunks[0].rerank_score if top_chunks else 0.0

        # Cross-encoders trained on prose (e.g. ms-marco-MiniLM) often underscore Markdown tables.
        # If the top candidate is a strong dense match containing a table, keep it grounded rather than false-abstaining.
        top_dense = max((c.dense_score or 0.0) for c in top_chunks) if top_chunks else 0.0
        table_rescued = (
            apply_gate
            and any(c.content_type == "table" for c in top_chunks[:2])
            and top_dense >= 0.55
        )

        abstained = False
        reason: Optional[str] = None
        if apply_gate and not table_rescued and (top_score is None or top_score < self.threshold):
            abstained = True
            reason = (
                f"Insufficient evidence in indexed documents: highest cross-encoder "
                f"relevance score ({top_score:.3f}) is below abstention threshold "
                f"({self.threshold:.2f})."
            )
        elif apply_gate and not table_rescued and len(top_chunks) > 1:
            # Drop low-relevance secondary chunks (< 0.15) to save tokens and prevent unrelated chunk bleed
            min_secondary = min(0.15, self.threshold)
            filtered = [c for c in top_chunks if (c.rerank_score or 0.0) >= min_secondary]
            top_chunks = filtered if filtered else top_chunks[:1]

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RerankResult(
            chunks=top_chunks,
            abstained=abstained,
            abstention_reason=reason,
            top_score=top_score,
            elapsed_ms=elapsed_ms,
        )
