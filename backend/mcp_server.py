"""Native MCP server exposing hybrid RAG tools (`search_knowledge_base`, `ingest_document`, etc.)."""

from __future__ import annotations

import logging
from typing import Optional

from mcp.server.fastmcp import FastMCP

from backend.models import QueryRequest
from backend.pipeline import HybridRAGPipeline

logger = logging.getLogger(__name__)

mcp = FastMCP("hybrid-rag-engine")
_pipeline: Optional[HybridRAGPipeline] = None


def _get_pipeline() -> HybridRAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = HybridRAGPipeline()
    return _pipeline


@mcp.tool()
async def search_knowledge_base(
    query: str,
    source_filter: Optional[str] = None,
    top_k: int = 5,
    use_cache: bool = True,
) -> dict:
    """Search the Hybrid RAG knowledge base using RRF + BGE reranking + abstention gate.

    Returns the cited answer, [Source § Page] citations, abstention status, and FinOps telemetry.
    """
    pipeline = _get_pipeline()
    req = QueryRequest(
        query=query,
        source_filter=source_filter,
        top_k=max(1, min(20, top_k)),
        use_cache=use_cache,
    )
    response = await pipeline.query(req)
    return response.model_dump()


@mcp.tool()
def ingest_document(file_path: str, source_name: Optional[str] = None) -> dict:
    """Parse a PDF/Markdown/table document with Docling and sync atomically into Qdrant + BM25."""
    pipeline = _get_pipeline()
    result = pipeline.ingest_file(file_path=file_path, source_name=source_name)
    return result.model_dump()


@mcp.tool()
def list_indexed_documents() -> dict:
    """List all indexed documents and their chunk counts."""
    pipeline = _get_pipeline()
    return {"documents": pipeline.sync_manager.list_documents()}


@mcp.tool()
def delete_indexed_document(source: str) -> dict:
    """Atomically delete a document from both Qdrant and BM25 indexes."""
    pipeline = _get_pipeline()
    return pipeline.delete_document(source).model_dump()


if __name__ == "__main__":
    mcp.run()
