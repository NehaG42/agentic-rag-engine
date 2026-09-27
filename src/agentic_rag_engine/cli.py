"""Typer CLI for Agentic RAG Engine: query, 3-way ablation benchmark, cache-stats, and UI."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agentic_rag_engine.benchmark import render_ablation_markdown, run_ablation_benchmark
from agentic_rag_engine.cache import SQLiteRAGCache
from agentic_rag_engine.config import get_cache_path, get_model_profile
from agentic_rag_engine.graph import (
    run_corrective_agentic_rag,
    run_hybrid_rag,
    run_naive_rag,
)
from agentic_rag_engine.llm_router import CostAwareLLMRouter
from agentic_rag_engine.retriever import HybridRetriever

app = typer.Typer(help="Corrective Multi-Source Agentic RAG with LangGraph & Cost-Aware Model Routing.")
console = Console()

DEFAULT_CORPUS = Path("data/knowledge_corpus.json")
DEFAULT_QUESTIONS = Path("data/eval_questions.json")


@app.command()
def query(
    question: str = typer.Argument(..., help="User question to answer."),
    rag_mode: str = typer.Option("agentic", help="RAG mode: 'naive', 'hybrid', or 'agentic'."),
    exec_mode: str = typer.Option("live", help="Execution mode: 'live' (cached) or 'mock'."),
) -> None:
    """Run a single query through Naive, Hybrid, or Corrective Agentic RAG."""
    retriever = HybridRetriever.from_json(DEFAULT_CORPUS)
    cache = SQLiteRAGCache(get_cache_path()) if exec_mode == "live" else None
    router = (
        CostAwareLLMRouter(primary=None, secondary=None, mock_mode=True)
        if exec_mode == "mock"
        else CostAwareLLMRouter(
            primary=get_model_profile("primary"),
            secondary=get_model_profile("secondary"),
            cache=cache,
            mock_mode=False,
        )
    )

    if rag_mode == "naive":
        res = run_naive_rag(question, retriever=retriever, router=router)
    elif rag_mode == "hybrid":
        res = run_hybrid_rag(question, retriever=retriever, router=router)
    else:
        res = run_corrective_agentic_rag(
            question,
            retriever=retriever,
            router=router,
            cache=cache,
            offline_external=(exec_mode == "mock"),
        )

    console.print(f"[bold cyan]Mode:[/bold cyan] {res.mode} | [bold]Route:[/bold] {res.route_selected} | [bold]Abstained:[/bold] {res.abstained}")
    console.print(f"\n[bold]Answer:[/bold]\n{res.answer}\n")
    console.print(f"[dim]Citations: {res.citations} | Latency: {res.total_latency_ms:.0f} ms | Cost: ${res.total_cost_usd:.5f} | Cache Hits: {res.cache_hits}[/dim]")


@app.command()
def benchmark(
    mode: str = typer.Option("mock", help="'mock' (offline) or 'live' (cached LLM + search)."),
    output: Path = typer.Option(Path("reports/ablation_report.json"), help="Output JSON report path."),
) -> None:
    """Run the 3-way ablation benchmark (Naive vs Hybrid vs Corrective Agentic RAG)."""
    report = run_ablation_benchmark(
        corpus_path=DEFAULT_CORPUS,
        questions_path=DEFAULT_QUESTIONS,
        execution_mode=mode,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    table = Table(title=f"3-Way RAG Ablation ({mode}: {report.secondary_model} + {report.primary_model})")
    for col in ["Mode", "Pass Rate", "Fact Recall", "Citation Prec.", "Abstention", "Grounding", "Rewrites", "p95 ms", "Cost"]:
        table.add_column(col)
    for s in report.summaries:
        table.add_row(
            s.mode,
            f"{s.pass_rate * 100:.1f}% ({s.passed_questions}/{s.total_questions})",
            f"{s.avg_fact_recall * 100:.1f}%",
            f"{s.avg_citation_precision * 100:.1f}%",
            f"{s.abstention_accuracy * 100:.1f}%",
            f"{s.grounding_rate * 100:.1f}%",
            f"{s.avg_rewrites:.2f}",
            f"{s.p95_latency_ms:.0f}",
            f"${s.total_cost_usd:.4f}",
        )
    console.print(table)
    console.print("\n[bold]Markdown Table:[/bold]\n" + render_ablation_markdown(report))
    if mode == "live":
        console.print(f"[dim]Cache stats: {SQLiteRAGCache(get_cache_path()).stats()}[/dim]")


@app.command("cache-stats")
def cache_stats() -> None:
    """Display SQLite LLM and external search cache statistics."""
    console.print_json(data=SQLiteRAGCache(get_cache_path()).stats())


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8002, help="Bind port."),
) -> None:
    """Launch the interactive Agentic RAG Studio Web UI."""
    import uvicorn

    console.print(f"[bold green]Starting Agentic RAG Studio UI at http://{host}:{port}[/bold green]")
    uvicorn.run("agentic_rag_engine.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
