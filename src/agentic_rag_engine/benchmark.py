"""3-Way Ablation Benchmark Runner: Naive RAG vs Hybrid RRF RAG vs Corrective Agentic RAG."""

from __future__ import annotations

import json
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentic_rag_engine.cache import SQLiteRAGCache
from agentic_rag_engine.config import get_cache_path, get_model_profile
from agentic_rag_engine.graph import (
    run_corrective_agentic_rag,
    run_hybrid_rag,
    run_naive_rag,
)
from agentic_rag_engine.llm_router import CostAwareLLMRouter
from agentic_rag_engine.retriever import HybridRetriever
from agentic_rag_engine.schemas import (
    AblationReport,
    EvalQuestion,
    ModeSummary,
    QuestionEvalResult,
    RAGResult,
)


def load_eval_questions(path: Path) -> list[EvalQuestion]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def score_question(q: EvalQuestion, res: RAGResult) -> QuestionEvalResult:
    ans_low = res.answer.lower()
    abstention_correct = res.abstained == q.should_abstain

    if q.should_abstain:
        fact_recall = 1.0 if res.abstained else 0.0
        citation_precision = 1.0 if res.abstained else 0.0
        passed = res.abstained
    else:
        if q.expected_facts:
            hits = sum(1 for f in q.expected_facts if f.lower() in ans_low)
            fact_recall = round(hits / len(q.expected_facts), 4)
        else:
            fact_recall = 1.0 if res.answer.strip() else 0.0
        citation_precision = 1.0 if res.citations else 0.0
        passed = (not res.abstained) and fact_recall >= 0.5 and res.grounded

    return QuestionEvalResult(
        question_id=q.id,
        category=q.category,
        question=q.question,
        mode=res.mode,
        should_abstain=q.should_abstain,
        abstained=res.abstained,
        grounded=res.grounded,
        citation_precision=citation_precision,
        fact_recall=fact_recall,
        abstention_correct=abstention_correct,
        passed=passed,
        rewrites=res.rewrites,
        route_selected=res.route_selected,
        latency_ms=res.total_latency_ms,
        cost_usd=res.total_cost_usd,
        cache_hits=res.cache_hits,
        answer=res.answer,
        citations=res.citations,
        graded_docs=res.graded_docs,
        traces=res.traces,
    )


def summarize_mode(mode: str, items: list[QuestionEvalResult]) -> ModeSummary:
    n = max(len(items), 1)
    passed = sum(1 for i in items if i.passed)
    trap_items = [i for i in items if i.should_abstain]
    trap_ok = sum(1 for i in trap_items if i.abstention_correct)
    abstention_acc = round(trap_ok / len(trap_items), 4) if trap_items else 1.0
    latencies = [i.latency_ms for i in items]

    return ModeSummary(
        mode=mode,
        total_questions=len(items),
        passed_questions=passed,
        pass_rate=round(passed / n, 4),
        avg_fact_recall=round(sum(i.fact_recall for i in items) / n, 4),
        avg_citation_precision=round(sum(i.citation_precision for i in items) / n, 4),
        grounding_rate=round(sum(1 for i in items if i.grounded) / n, 4),
        abstention_accuracy=abstention_acc,
        avg_rewrites=round(sum(i.rewrites for i in items) / n, 2),
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        total_cost_usd=round(sum(i.cost_usd for i in items), 6),
        total_cache_hits=sum(i.cache_hits for i in items),
    )


def run_ablation_benchmark(
    *,
    corpus_path: Path,
    questions_path: Path,
    execution_mode: str = "mock",
    modes: tuple[str, ...] = ("naive", "hybrid", "agentic"),
) -> AblationReport:
    """Run Naive vs Hybrid vs Corrective Agentic RAG across all evaluation questions."""
    retriever = HybridRetriever.from_json(corpus_path)
    questions = load_eval_questions(questions_path)

    if execution_mode == "mock":
        primary = None
        secondary = None
        cache = None
        router = CostAwareLLMRouter(primary=None, secondary=None, cache=None, mock_mode=True)
        p_name, s_name = "mock-frontier", "mock-fast"
    else:
        primary = get_model_profile("primary")
        secondary = get_model_profile("secondary")
        cache = SQLiteRAGCache(get_cache_path())
        router = CostAwareLLMRouter(primary=primary, secondary=secondary, cache=cache, mock_mode=False)
        p_name, s_name = primary.model, secondary.model

    all_results: list[QuestionEvalResult] = []
    summaries: list[ModeSummary] = []

    max_workers = 1 if execution_mode == "mock" else 5

    for mode in modes:
        def _eval_one(q: EvalQuestion, _mode: str = mode) -> QuestionEvalResult:
            if _mode == "naive":
                res = run_naive_rag(q.question, retriever=retriever, router=router)
            elif _mode == "hybrid":
                res = run_hybrid_rag(q.question, retriever=retriever, router=router)
            else:
                res = run_corrective_agentic_rag(
                    q.question,
                    retriever=retriever,
                    router=router,
                    cache=cache,
                    max_rewrites=1,
                    offline_external=(execution_mode == "mock"),
                )
            return score_question(q, res)

        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                mode_results = list(pool.map(_eval_one, questions))
        else:
            mode_results = [_eval_one(q) for q in questions]

        all_results.extend(mode_results)
        summaries.append(summarize_mode(mode, mode_results))

    return AblationReport(
        run_id=str(uuid.uuid4())[:8],
        execution_mode=execution_mode,
        primary_model=p_name,
        secondary_model=s_name,
        summaries=summaries,
        results=all_results,
    )


def render_ablation_markdown(report: AblationReport) -> str:
    lines = [
        "| RAG Mode | Pass Rate | Fact Recall | Citation Precision | Abstention Acc. | Grounding | Avg Rewrites | p95 Latency | Est. Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.summaries:
        lines.append(
            f"| `{s.mode}` | {s.pass_rate * 100:.1f}% ({s.passed_questions}/{s.total_questions}) | "
            f"{s.avg_fact_recall * 100:.1f}% | {s.avg_citation_precision * 100:.1f}% | "
            f"{s.abstention_accuracy * 100:.1f}% | {s.grounding_rate * 100:.1f}% | "
            f"{s.avg_rewrites:.2f} | {s.p95_latency_ms:.0f} ms | ${s.total_cost_usd:.4f} |"
        )
    return "\n".join(lines)
