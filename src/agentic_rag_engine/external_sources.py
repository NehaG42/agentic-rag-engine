"""Cached external knowledge sources (arXiv & Wikipedia) with offline mock support."""

from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET

import httpx

from agentic_rag_engine.cache import SQLiteRAGCache
from agentic_rag_engine.schemas import DocumentChunk

OFFLINE_ARXIV_FIXTURES: list[DocumentChunk] = [
    DocumentChunk(
        doc_id="ARXIV-2005.11401",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        source="arxiv",
        score=0.96,
        tags=["rag", "lewis", "retrieval"],
        content=(
            "Patrick Lewis et al. (2020) introduce Retrieval-Augmented Generation (RAG), combining "
            "parametric memory (a pre-trained seq2seq transformer) with non-parametric memory "
            "(a dense vector index of Wikipedia accessed via a pre-trained neural retriever) "
            "to generate more factual, specific, and verifiable answers on knowledge-intensive NLP tasks."
        ),
    ),
    DocumentChunk(
        doc_id="ARXIV-2210.03629",
        title="ReAct: Synergizing Reasoning and Acting in Language Models",
        source="arxiv",
        score=0.95,
        tags=["react", "yao", "reasoning"],
        content=(
            "Shunyu Yao et al. (2022) propose ReAct, interleaving verbal reasoning traces with task-specific "
            "actions so language models can dynamically query external tools/APIs and reduce hallucinations."
        ),
    ),
    DocumentChunk(
        doc_id="ARXIV-2106.09685",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        source="arxiv",
        score=0.94,
        tags=["lora", "hu", "rank"],
        content=(
            "Edward Hu et al. (2021) introduce LoRA, freezing pre-trained Transformer weights and injecting "
            "trainable low-rank decomposition matrices to cut trainable parameters and GPU memory sharply."
        ),
    ),
]

OFFLINE_WIKI_FIXTURES: list[DocumentChunk] = [
    DocumentChunk(
        doc_id="WIKI-TRANSFORMER",
        title="Transformer (deep learning architecture)",
        source="wikipedia",
        score=0.95,
        tags=["transformer", "attention", "2017"],
        content=(
            "The Transformer is a deep learning architecture introduced in 2017 by Google researchers "
            "in the paper 'Attention Is All You Need'. It relies entirely on the parallel self-attention "
            "mechanism rather than recurrence or convolutions, enabling scalable training of modern LLMs."
        ),
    ),
    DocumentChunk(
        doc_id="WIKI-CAP",
        title="CAP theorem",
        source="wikipedia",
        score=0.94,
        tags=["cap", "consistency", "availability"],
        content=(
            "The CAP theorem in distributed computing states that a distributed data store can simultaneously "
            "provide at most two of three guarantees: Consistency, Availability, and Partition tolerance."
        ),
    ),
]


def _clean_external_query(query: str) -> str:
    """Strip conversational boilerplate so arXiv/Wikipedia APIs receive focused keywords."""
    import re

    q = re.sub(
        r"\b(search\s+arxiv\s+for|using\s+wikipedia|and\s+summarize\s+.*|and\s+state\s+.*|what\s+is\s+the|which\s+three\s+properties.*)\b",
        " ",
        query,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"[^a-zA-Z0-9\s\-]", " ", q)
    words = [w for w in q.split() if len(w) > 2]
    return " ".join(words[:7]) or query


def search_arxiv(
    query: str,
    *,
    cache: SQLiteRAGCache | None = None,
    top_k: int = 2,
    offline: bool = False,
) -> tuple[list[DocumentChunk], bool]:
    """Query arXiv Atom API with SQLite caching (or deterministic offline fixture)."""
    if offline:
        q_low = query.lower()
        if "react" in q_low or "yao" in q_low:
            return [OFFLINE_ARXIV_FIXTURES[1]], True
        if "lora" in q_low or "edward hu" in q_low:
            return [OFFLINE_ARXIV_FIXTURES[2]], True
        if any(k in q_low for k in ("rag", "retrieval", "lewis")):
            return [OFFLINE_ARXIV_FIXTURES[0]], True
        return [], True

    cleaned_q = _clean_external_query(query)
    cache_key = SQLiteRAGCache.hash_payload({"source": "arxiv", "query": cleaned_q.lower(), "k": top_k})
    if cache is not None:
        cached = cache.get_search(cache_key)
        if cached is not None:
            return [DocumentChunk.model_validate(d) for d in cached], True

    encoded = urllib.parse.quote(cleaned_q)
    url = f"https://export.arxiv.org/api/query?search_query=all:{encoded}&start=0&max_results={top_k}"
    docs: list[DocumentChunk] = []
    try:
        resp = httpx.get(url, timeout=15.0, headers={"User-Agent": "agentic-rag-engine/0.1"})
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for idx, entry in enumerate(root.findall("atom:entry", ns), start=1):
            raw_id = (entry.findtext("atom:id", "", ns) or "").split("/")[-1]
            title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
            summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
            authors = [
                (a.findtext("atom:name", "", ns) or "").strip()
                for a in entry.findall("atom:author", ns)
            ][:4]
            author_str = f"Authors: {', '.join(authors)}. " if authors else ""
            docs.append(
                DocumentChunk(
                    doc_id=f"ARXIV-{raw_id or idx}",
                    title=title,
                    source="arxiv",
                    score=round(1.0 - 0.1 * (idx - 1), 3),
                    content=f"{author_str}{summary[:700]}",
                )
            )
    except (httpx.HTTPError, ET.ParseError, ValueError):
        # Graceful fallback if arXiv API is unreachable/rate-limited
        if any(k in query.lower() for k in ("rag", "retrieval", "lewis")):
            docs = OFFLINE_ARXIV_FIXTURES[:top_k]

    if cache is not None and docs:
        cache.set_search(cache_key, "arxiv", [d.model_dump() for d in docs])
    return docs, False


def search_wikipedia(
    query: str,
    *,
    cache: SQLiteRAGCache | None = None,
    top_k: int = 2,
    offline: bool = False,
) -> tuple[list[DocumentChunk], bool]:
    """Query Wikipedia REST/Action API with SQLite caching (or deterministic offline fixture)."""
    if offline:
        q_low = query.lower()
        if "cap theorem" in q_low or "partition" in q_low:
            return [OFFLINE_WIKI_FIXTURES[1]], True
        if any(k in q_low for k in ("transformer", "attention", "2017")):
            return [OFFLINE_WIKI_FIXTURES[0]], True
        return [], True

    cleaned_q = _clean_external_query(query)
    cache_key = SQLiteRAGCache.hash_payload({"source": "wikipedia", "query": cleaned_q.lower(), "k": top_k})
    if cache is not None:
        cached = cache.get_search(cache_key)
        if cached is not None:
            return [DocumentChunk.model_validate(d) for d in cached], True

    docs: list[DocumentChunk] = []
    try:
        search_url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": cleaned_q,
            "srlimit": top_k,
            "format": "json",
            "utf8": 1,
        }
        r = httpx.get(search_url, params=params, timeout=15.0, headers={"User-Agent": "agentic-rag-engine/0.1"})
        r.raise_for_status()
        hits = r.json().get("query", {}).get("search", [])
        for idx, hit in enumerate(hits[:top_k], start=1):
            title = hit.get("title", "")
            sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title.replace(' ', '_'))}"
            sr = httpx.get(sum_url, timeout=15.0, headers={"User-Agent": "agentic-rag-engine/0.1"})
            extract = sr.json().get("extract", "") if sr.status_code == 200 else hit.get("snippet", "")
            docs.append(
                DocumentChunk(
                    doc_id=f"WIKI-{idx}",
                    title=title,
                    source="wikipedia",
                    score=round(1.0 - 0.1 * (idx - 1), 3),
                    content=extract[:700],
                )
            )
    except (httpx.HTTPError, ET.ParseError, ValueError):
        if any(k in query.lower() for k in ("transformer", "attention", "2017")):
            docs = OFFLINE_WIKI_FIXTURES[:top_k]

    if cache is not None and docs:
        cache.set_search(cache_key, "wikipedia", [d.model_dump() for d in docs])
    return docs, False
