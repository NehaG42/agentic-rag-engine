"""End-to-end offline tests for LangGraph Corrective Agentic RAG and 3-way ablation (0 API calls)."""

from pathlib import Path

from agentic_rag_engine.benchmark import run_ablation_benchmark


def test_offline_3_way_ablation_proves_crag_abstention_and_routing() -> None:
    root = Path(__file__).resolve().parents[1]
    report = run_ablation_benchmark(
        corpus_path=root / "data" / "knowledge_corpus.json",
        questions_path=root / "data" / "eval_questions.json",
        execution_mode="mock",
    )
    by_mode = {s.mode: s for s in report.summaries}
    assert set(by_mode.keys()) == {"naive", "hybrid", "agentic"}

    # Naive fails abstention traps; Corrective Agentic RAG passes strongly including 100% abstentions + external routing
    assert len(report.results) == 150
    assert by_mode["agentic"].abstention_accuracy == 1.0
    assert by_mode["agentic"].pass_rate >= 0.85
    assert by_mode["agentic"].pass_rate > by_mode["naive"].pass_rate

    agentic_routes = {r.route_selected for r in report.results if r.mode == "agentic"}
    assert {"local_kb", "arxiv", "wikipedia"}.issubset(agentic_routes)
