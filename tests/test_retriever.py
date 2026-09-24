"""Tests for local BM25 + Vector Cosine + RRF HybridRetriever."""

from pathlib import Path

from agentic_rag_engine.retriever import HybridRetriever


def test_hybrid_rrf_retrieves_exact_technical_docs() -> None:
    root = Path(__file__).resolve().parents[1]
    retriever = HybridRetriever.from_json(root / "data" / "knowledge_corpus.json")

    hits_rrf = retriever.search_hybrid_rrf("Reciprocal Rank Fusion BM25 k=60", top_k=3)
    assert hits_rrf[0].doc_id == "KB-03"

    hits_vllm = retriever.search_hybrid_rrf("vLLM PagedAttention KV-cache VRAM blocks", top_k=3)
    assert hits_vllm[0].doc_id == "KB-08"

    hits_mcp = retriever.search_hybrid_rrf("Model Context Protocol MCP JSON-RPC tools", top_k=3)
    assert hits_mcp[0].doc_id == "KB-02"
