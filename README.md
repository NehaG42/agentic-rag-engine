# Agentic RAG Engine — Corrective Multi-Source LangGraph RAG

Production-grade **Corrective Multi-Source Agentic RAG (CRAG)** built with **LangGraph `StateGraph`**, **Hybrid BM25 + Vector RRF Retrieval**, **Bounded Query Rewriting**, **Grounding/Hallucination Verification**, **Cost-Aware Model Routing** (`deepseek-v4-pro` control plane + `gpt-6-luna` synthesis), and an interactive **FastAPI Studio UI**.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> RT["route_query\n(deepseek-v4-pro)"]
    RT -->|"local_kb"| HYB["Hybrid Retriever\n(BM25 + Vector RRF + Rerank)"]
    RT -->|"arxiv"| ARX["arXiv API\n(SQLite Cached)"]
    RT -->|"wikipedia"| WIK["Wikipedia API\n(SQLite Cached)"]
    HYB --> GR["grade_documents\n(deepseek-v4-pro)"]
    ARX --> GR
    WIK --> GR
    GR -->|"0 relevant & rewrites < cap"| RW["rewrite_query\n(deepseek-v4-pro)"]
    RW --> RT
    GR -->|"0 relevant & cap hit"| ABS["Safe Abstention\n(Zero Hallucination)"]
    GR -->|"relevant chunks"| SYN["synthesize_answer\n(gpt-6-luna, low reasoning)\nInline [DOC_ID] Citations"]
    SYN --> VER["verify_grounding\n(deepseek-v4-pro)"]
    VER --> OUT["Grounded Answer + Citations + Cost Trace"]
```

## Key Engineering Highlights
- **Hybrid BM25 + Subword/TF-IDF Vector RRF (`k=60`):** 100% local deterministic hybrid retrieval with zero embedding API cost.
- **Corrective RAG with Bounded Loops:** Grades retrieved chunks in a single batched LLM call, rewrites weak queries under a hard `max_rewrites` cap, and triggers **Safe Abstention** when evidence is missing.
- **Cost-Aware Model Routing:** Routes high-frequency control-plane nodes (`route_query`, `grade_documents`, `rewrite_query`, `verify_grounding`) to economical `deepseek-v4-pro` while reserving `gpt-6-luna` strictly for grounded multi-source synthesis.
- **Unified SQLite Cache:** Deterministically caches both LLM responses and arXiv/Wikipedia API results in `.cache/rag_cache.sqlite` so repeated evaluations and UI replays cost **0 API calls**.

---

## Verified 3-Way Ablation Benchmark (10-Question Suite)

Evaluated across local technical queries, multi-hop synthesis, live arXiv/Wikipedia lookups, and unanswerable hallucination traps (`deepseek-v4-pro` + `gpt-6-luna`, all 60 LLM calls + 3 external searches cached):

| RAG Mode | Pass Rate | Fact Recall | Citation Precision | Abstention Acc. (Traps) | Grounding | Avg Rewrites | p95 Latency | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` (Vector top-2) | 80.0% (8/10) | 55.0% | 60.0% | 0.0% | 100.0% | 0.00 | 4,752 ms | $0.0116 |
| `hybrid` (BM25 + Vector RRF) | 80.0% (8/10) | 75.0% | 80.0% | 100.0% | 100.0% | 0.00 | 2,326 ms | $0.0103 |
| `agentic` (LangGraph CRAG + Routing) | **90.0% (9/10)** | **80.0%** | **90.0%** | **100.0%** | 100.0% | 0.30 | 23,917 ms | $0.0165 |

**Key Takeaways:**
- **+25% Fact Recall & +30% Citation Precision** over Naive RAG (55% → 80% recall, 60% → 90% citations).
- **0% → 100% Abstention Accuracy** on unanswerable hallucination-trap questions (`rag-09`, `rag-10`).
- **\$0.00165 average cost per query** via control-plane routing (`deepseek-v4-pro` handled 33 control calls vs 7 frontier synthesis calls).

---

## Quickstart

```bash
# 1. Install with uv
uv sync --extra dev

# 2. Run offline unit & LangGraph tests (0 API calls)
uv run pytest -v

# 3. Run offline 3-way ablation demo (0 API calls)
uv run agentic-rag-engine benchmark --mode mock

# 4. Run cached live 3-way ablation (configure .env from .env.example)
cp .env.example .env
uv run agentic-rag-engine benchmark --mode live --output reports/live_ablation.json

# 5. Launch interactive Agentic RAG Studio UI (http://127.0.0.1:8002)
uv run agentic-rag-engine ui
```

---

## Interactive Agentic RAG Studio UI

Run `uv run agentic-rag-engine ui` and open `http://127.0.0.1:8002` to explore:
- **3-Way Ablation Dashboard:** Side-by-side Naive vs. Hybrid vs. Corrective Agentic RAG metrics and clickable per-question LangGraph trace inspector.
- **Interactive Query Playground:** Run cached queries across `local_kb`, `arxiv`, and `wikipedia` and inspect graded chunks, citations, and per-node cost routing.
