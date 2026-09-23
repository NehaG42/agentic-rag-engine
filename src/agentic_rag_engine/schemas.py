"""Pydantic v2 schemas for Corrective Agentic RAG execution, citations, and 3-way ablation."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """Retrieved document chunk from local KB, arXiv, or Wikipedia."""

    doc_id: str
    title: str
    source: str  # "local_kb" | "arxiv" | "wikipedia"
    content: str
    score: float = 0.0
    tags: list[str] = Field(default_factory=list)


class GradedDocument(BaseModel):
    """Document chunk annotated by the Corrective RAG relevance grader."""

    doc: DocumentChunk
    relevant: bool
    reason: str = ""


class NodeTrace(BaseModel):
    """Per-node execution telemetry for LangGraph observability and cost routing."""

    node: str
    model: str = "local"
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cache_hit: bool = False
    detail: str = ""


class RAGResult(BaseModel):
    """Complete output of a single RAG execution (Naive, Hybrid, or Corrective Agentic)."""

    query: str
    mode: str  # "naive" | "hybrid" | "agentic"
    answer: str
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    grounded: bool = True
    grounding_reason: str = ""
    route_selected: str = "local_kb"
    rewrites: int = 0
    rewritten_queries: list[str] = Field(default_factory=list)
    graded_docs: list[GradedDocument] = Field(default_factory=list)
    traces: list[NodeTrace] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    cache_hits: int = 0


class EvalQuestion(BaseModel):
    id: str
    category: str
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    should_abstain: bool = False


class QuestionEvalResult(BaseModel):
    question_id: str
    category: str
    question: str
    mode: str
    should_abstain: bool
    abstained: bool
    grounded: bool
    citation_precision: float
    fact_recall: float
    abstention_correct: bool
    passed: bool
    rewrites: int
    route_selected: str
    latency_ms: float
    cost_usd: float
    cache_hits: int
    answer: str
    citations: list[str] = Field(default_factory=list)
    graded_docs: list[GradedDocument] = Field(default_factory=list)
    traces: list[NodeTrace] = Field(default_factory=list)


class ModeSummary(BaseModel):
    mode: str
    total_questions: int
    passed_questions: int
    pass_rate: float
    avg_fact_recall: float
    avg_citation_precision: float
    grounding_rate: float
    abstention_accuracy: float
    avg_rewrites: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    total_cache_hits: int


class AblationReport(BaseModel):
    run_id: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    execution_mode: str  # "mock" | "live"
    primary_model: str
    secondary_model: str
    summaries: list[ModeSummary]
    results: list[QuestionEvalResult]
