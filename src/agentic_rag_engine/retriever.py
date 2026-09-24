"""Local Hybrid Retriever: BM25Okapi + Subword/TF-IDF Vector Cosine + Reciprocal Rank Fusion (RRF).

100% local and deterministic (zero embedding API cost), supporting:
- naive_vector: single vector cosine top-k (for Naive RAG baseline)
- bm25: pure sparse lexical BM25Okapi
- hybrid_rrf: BM25 + Vector merged via Reciprocal Rank Fusion (k=60) + title/tag reranking
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from agentic_rag_engine.schemas import DocumentChunk

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-_.]*")
STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or", "of", "to", "in", "for",
    "on", "with", "as", "by", "at", "from", "that", "this", "it", "be", "can", "how",
    "what", "why", "when", "where", "which", "does", "do", "its", "their", "our", "your",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    clean = re.sub(r"\s+", " ", text.lower()).strip()
    if len(clean) < n:
        return Counter([clean]) if clean else Counter()
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


class HybridRetriever:
    """Pure-Python BM25Okapi + TF-IDF Character/Word Vector Store + RRF Reranker."""

    def __init__(self, docs: list[DocumentChunk], rrf_k: int = 60) -> None:
        self.docs = docs
        self.rrf_k = rrf_k
        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._vec_idf: dict[str, float] = {}
        self._doc_vecs: list[dict[str, float]] = []
        self._build_index()

    @classmethod
    def from_json(cls, path: Path) -> HybridRetriever:
        raw = json.loads(path.read_text(encoding="utf-8"))
        docs = [DocumentChunk.model_validate(item) for item in raw]
        return cls(docs)

    def _build_index(self) -> None:
        n_docs = max(len(self.docs), 1)
        ngram_df: Counter[str] = Counter()
        raw_ngrams: list[Counter[str]] = []

        for d in self.docs:
            full_text = f"{d.title} {' '.join(d.tags)} {d.content}"
            toks = _tokenize(full_text)
            self._doc_tokens.append(toks)
            tf = Counter(toks)
            self._doc_tf.append(tf)
            for term in tf:
                self._df[term] += 1

            ng = _char_ngrams(full_text, 3)
            raw_ngrams.append(ng)
            for g in ng:
                ngram_df[g] += 1

        self._avgdl = sum(len(t) for t in self._doc_tokens) / n_docs if self.docs else 1.0

        # Build L2-normalized TF-IDF dense-like subword vectors
        self._vec_idf = {
            g: math.log((n_docs + 1) / (df + 1)) + 1.0 for g, df in ngram_df.items()
        }
        for ng in raw_ngrams:
            vec = {g: (1.0 + math.log(cnt)) * self._vec_idf.get(g, 1.0) for g, cnt in ng.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._doc_vecs.append({g: v / norm for g, v in vec.items()})

    def search_bm25(self, query: str, top_k: int = 4, k1: float = 1.5, b: float = 0.75) -> list[DocumentChunk]:
        q_tokens = _tokenize(query)
        n_docs = len(self.docs)
        scored: list[tuple[float, int]] = []

        for idx, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[idx])
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                df = self._df[term]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * (dl / max(self._avgdl, 1.0)))
                score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-9))
            scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            self.docs[idx].model_copy(update={"score": round(sc, 4)})
            for sc, idx in scored[:top_k]
        ]

    def search_vector(self, query: str, top_k: int = 4) -> list[DocumentChunk]:
        ng = _char_ngrams(query, 3)
        q_vec = {g: (1.0 + math.log(cnt)) * self._vec_idf.get(g, 1.0) for g, cnt in ng.items()}
        norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {g: v / norm for g, v in q_vec.items()}

        scored: list[tuple[float, int]] = []
        for idx, d_vec in enumerate(self._doc_vecs):
            dot = sum(val * d_vec.get(g, 0.0) for g, val in q_vec.items())
            scored.append((dot, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            self.docs[idx].model_copy(update={"score": round(sc, 4)})
            for sc, idx in scored[:top_k]
        ]

    def search_hybrid_rrf(self, query: str, top_k: int = 4) -> list[DocumentChunk]:
        """Fuse BM25 + Vector Cosine rankings via Reciprocal Rank Fusion (k=60) + title boost."""
        bm25_hits = self.search_bm25(query, top_k=min(len(self.docs), 8))
        vec_hits = self.search_vector(query, top_k=min(len(self.docs), 8))
        q_tokens = set(_tokenize(query))

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, DocumentChunk] = {}

        for rank, doc in enumerate(bm25_hits, start=1):
            rrf_scores[doc.doc_id] = rrf_scores.get(doc.doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
            doc_map[doc.doc_id] = doc

        for rank, doc in enumerate(vec_hits, start=1):
            rrf_scores[doc.doc_id] = rrf_scores.get(doc.doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
            doc_map[doc.doc_id] = doc

        # Lightweight cross-feature rerank boost for title/tag overlap
        reranked: list[tuple[float, str]] = []
        for doc_id, base_sc in rrf_scores.items():
            d = doc_map[doc_id]
            title_toks = set(_tokenize(d.title)) | {t.lower() for t in d.tags}
            overlap = len(q_tokens & title_toks) / max(len(q_tokens), 1)
            final_sc = base_sc * (1.0 + 0.35 * overlap)
            reranked.append((final_sc, doc_id))

        reranked.sort(key=lambda x: x[0], reverse=True)
        return [
            doc_map[doc_id].model_copy(update={"score": round(sc, 4)})
            for sc, doc_id in reranked[:top_k]
        ]
