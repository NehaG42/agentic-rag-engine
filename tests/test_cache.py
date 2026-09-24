"""Tests for unified SQLite LLM + external search cache."""

from pathlib import Path

from agentic_rag_engine.cache import SQLiteRAGCache


def test_sqlite_rag_cache_llm_and_search_roundtrip(tmp_path: Path) -> None:
    cache = SQLiteRAGCache(tmp_path / "rag_cache.sqlite")
    lk = cache.hash_payload({"model": "deepseek-v4-pro", "q": "test"})
    assert cache.get_llm(lk) is None
    cache.set_llm(lk, "deepseek-v4-pro", {"text": "ok", "input_tokens": 10, "output_tokens": 5})
    assert cache.get_llm(lk)["text"] == "ok"

    sk = cache.hash_payload({"source": "arxiv", "q": "rag"})
    assert cache.get_search(sk) is None
    cache.set_search(sk, "arxiv", [{"doc_id": "ARXIV-1", "title": "RAG", "source": "arxiv", "content": "..."}])
    assert cache.get_search(sk)[0]["doc_id"] == "ARXIV-1"

    stats = cache.stats()
    assert stats["llm_cached_entries"] == 1
    assert stats["search_cached_entries"] == 1
    assert stats["session_llm_hits"] == 1
    assert stats["session_search_hits"] == 1
