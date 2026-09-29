# Agentic RAG Engine — Corrective Multi-Source LangGraph RAG

Production-grade **Corrective Multi-Source Agentic RAG (CRAG)** built with **LangGraph `StateGraph`**, **Hybrid BM25 + Vector RRF Retrieval**, **Bounded Query Rewriting with Source Fallback**, **Grounding/Hallucination Verification**, **Cost-Aware Model Routing** (`deepseek-v4-pro` control plane + `gpt-6-luna` synthesis), and a light-themed **FastAPI Studio UI**.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> RT["route_query\n(explicit guard + deepseek-v4-pro)"]
    RT -->|"local_kb"| HYB["Hybrid Retriever\n(BM25 + Vector RRF + Rerank)\n40-Doc Multi-Domain Corpus"]
    RT -->|"arxiv"| ARX["arXiv API\n(Keyword Clean + SQLite Cache)"]
    RT -->|"wikipedia"| WIK["Wikipedia API\n(Keyword Clean + SQLite Cache)"]
    HYB --> GR["grade_documents\n(deepseek-v4-pro)"]
    ARX --> GR
    WIK --> GR
    GR -->|"0 relevant & rewrites < cap"| RW["rewrite_query + local_kb fallback\n(deepseek-v4-pro)"]
    RW --> RT
    GR -->|"0 relevant & cap hit"| ABS["Safe Abstention\n(Zero Hallucination)"]
    GR -->|"relevant chunks"| SYN["synthesize_answer\n(gpt-6-luna, low reasoning)\nInline [DOC_ID] Citations"]
    SYN --> VER["verify_grounding\n(deepseek-v4-pro)"]
    VER --> OUT["Grounded Answer + Citations + Cost Trace"]
```

---

## 50-Question Multi-Benchmark Evaluation Suite (40-Doc Corpus)

Inspired by **Meta CRAG**, **RGB (Retrieval-Augmented Generation Benchmark)**, **RAGTruth**, and **HotpotQA**, the evaluation suite tests **50 curated questions** across 7 failure-mode categories:

| Category | Count | Benchmark Reference | What It Stress-Tests |
|---|---:|---|---|
| `single_hop_technical` | 10 | Technical QA | Exact acronyms, formulas, protocol specs (BM25 vs dense vector) |
| `multi_hop_hotpot` | 10 | HotpotQA | Synthesizing facts across 2+ separate documents |
| `comparison_crag` | 6 | Meta CRAG | Architectural trade-off comparisons (DPO vs PPO, HNSW vs IVF-PQ, etc.) |
| `noise_and_counterfactual_rgb` | 6 | RGB | Distractor robustness & internal policy overrides vs parametric memory |
| `false_premise_crag` | 5 | Meta CRAG | Detecting & correcting impossible/false premises using retrieved evidence |
| `external_multisource` | 5 | Multi-Source | Live routed arXiv (3) + Wikipedia (2) queries unavailable in local KB |
| `negative_rejection_rgb` | 8 | RGB / RAGTruth | Unanswerable, future, or confidential traps requiring strict abstention |

---

## Verified 3-Way Ablation Benchmark (Live Cached: `deepseek-v4-pro` + `gpt-6-luna`)

All LLM & external search calls are deterministically cached in `.cache/rag_cache.sqlite` (SQLite WAL mode):

| RAG Mode | Pass Rate | Fact Recall | Citation Precision | Abstention Acc. (Traps) | Grounding | Avg Rewrites | Est. Cost (50 Qs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive` (Vector top-2) | 84.0% (42/50) | 69.3% | 80.0% | 25.0% (2/8) | 100.0% | 0.00 | $0.0609 |
| `hybrid` (BM25 + Vector RRF) | 84.0% (42/50) | 77.3% | 90.0% | 100.0% (8/8) | 100.0% | 0.00 | $0.0572 |
| `agentic` (v1 — initial graph) | 76.0% (38/50) | 75.0% | 88.0% | 100.0% (8/8) | 90.0% | 0.30 | $0.1129 |
| **`agentic` (v2 — hardened CRAG + routing)** | **90.0% (45/50)** | **82.0%** | **96.0%** | **100.0% (8/8)** | **96.0%** | **0.20** | **$0.1016** |

### Production Failure Analysis (v1 → v2 Iteration)
Running the tougher 50-question benchmark exposed 3 real failure modes in v1 (`76%` pass rate) that were diagnosed from traces and fixed in v2 (`90%` pass rate, `-64%` p95 latency, `-10%` cost):
1. **Misrouting without fallback:** Local KB queries (e.g., Raft consensus, XLM-R vs LaBSE) were routed to Wikipedia/arXiv and stayed stuck on rewrite. **Fix:** Added explicit-source routing guards + automatic fallback to `local_kb` on rewrite.
2. **External search query dilution:** Passing conversational prompts verbatim to arXiv/Wikipedia diluted keyword matching. **Fix:** Added query keyword extraction before calling external APIs.
3. **Over-strict grounding verifier:** Flagged valid paraphrases (e.g., "one-way" for "unidirectional") as ungrounded despite 100% fact recall. **Fix:** Calibrated `verify_grounding` to accept accurate paraphrasing while still rejecting fabricated numbers/entities.

---

## Quickstart

```bash
# 1. Install with uv
uv sync --extra dev

# 2. Run offline unit & FastAPI tests (0 API calls)
uv run pytest -v

# 3. Run offline 50-question 3-way ablation demo (0 API calls)
uv run agentic-rag-engine benchmark --mode mock

# 4. Run cached live 50-question 3-way ablation (configure .env from .env.example)
cp .env.example .env
uv run agentic-rag-engine benchmark --mode live --output reports/live_ablation.json

# 5. Launch light-themed interactive Studio UI (http://127.0.0.1:8002)
uv run agentic-rag-engine ui
```

---

## Interactive Agentic RAG Studio UI

Run `uv run agentic-rag-engine ui` and open `http://127.0.0.1:8002` to explore:
- **3-Way Ablation Dashboard:** Side-by-side Naive vs. Hybrid vs. Corrective Agentic RAG metrics across all 50 questions and 7 benchmark categories, with a clickable per-question LangGraph trace inspector.
- **Interactive Query Playground:** Run cached queries across `local_kb`, `arxiv`, and `wikipedia` and inspect graded chunks, citations, and per-node cost routing.
