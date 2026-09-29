"""LangGraph StateGraph Corrective Multi-Source Agentic RAG + Naive/Hybrid ablation runners."""

from __future__ import annotations

import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agentic_rag_engine.cache import SQLiteRAGCache
from agentic_rag_engine.external_sources import search_arxiv, search_wikipedia
from agentic_rag_engine.llm_router import CostAwareLLMRouter, parse_json_block
from agentic_rag_engine.retriever import HybridRetriever
from agentic_rag_engine.schemas import DocumentChunk, GradedDocument, NodeTrace, RAGResult

CITATION_RE = re.compile(r"\[([A-Z]+-[A-Za-z0-9.\-_]+)\]")


class RAGGraphState(TypedDict):
    original_query: str
    current_query: str
    route: str
    retrieved_docs: list[DocumentChunk]
    graded_docs: list[GradedDocument]
    rewrites: int
    max_rewrites: int
    rewritten_queries: list[str]
    answer: str
    citations: list[str]
    abstained: bool
    grounded: bool
    grounding_reason: str
    traces: list[NodeTrace]


def _extract_citations(text: str, valid_ids: set[str]) -> list[str]:
    found = CITATION_RE.findall(text)
    seen: list[str] = []
    for cid in found:
        if cid in valid_ids and cid not in seen:
            seen.append(cid)
    return seen


def _format_context(docs: list[DocumentChunk]) -> str:
    return "\n".join(f"[{d.doc_id}] {d.title}: {d.content}" for d in docs)


def run_naive_rag(
    query: str,
    *,
    retriever: HybridRetriever,
    router: CostAwareLLMRouter,
) -> RAGResult:
    """Baseline A: Single dense/vector top-2 retrieval -> direct frontier synthesis (no grading/routing)."""
    t0 = time.perf_counter()
    docs = retriever.search_vector(query, top_k=2)
    ret_ms = round((time.perf_counter() - t0) * 1000, 2)
    traces = [NodeTrace(node="naive_vector_retrieve", model="local", latency_ms=ret_ms, detail=f"top_k={len(docs)}")]

    ctx = _format_context(docs)
    out = router.invoke_text(
        tier="frontier",
        system_prompt=(
            "Answer the user question concisely using the context below. "
            "Cite sources inline using [DOC_ID] when relevant."
        ),
        user_prompt=f"Question: {query}\n\nContext:\n{ctx}",
        task_tag="synthesize_naive",
    )
    traces.append(
        NodeTrace(
            node="synthesize_naive",
            model=out["model"],
            latency_ms=out["latency_ms"],
            input_tokens=out["input_tokens"],
            output_tokens=out["output_tokens"],
            estimated_cost_usd=out["cost_usd"],
            cache_hit=out["cache_hit"],
        )
    )
    valid_ids = {d.doc_id for d in docs}
    answer = out["text"]
    abstained = any(k in answer.lower() for k in ("insufficient evidence", "cannot answer", "not provided", "do not have", "don't have", "no information"))
    return RAGResult(
        query=query,
        mode="naive",
        answer=answer,
        citations=_extract_citations(answer, valid_ids),
        abstained=abstained,
        grounded=not (abstained is False and not valid_ids),
        route_selected="local_kb",
        graded_docs=[GradedDocument(doc=d, relevant=True, reason="ungraded (naive)") for d in docs],
        traces=traces,
        total_latency_ms=round(sum(t.latency_ms for t in traces), 2),
        total_input_tokens=sum(t.input_tokens for t in traces),
        total_output_tokens=sum(t.output_tokens for t in traces),
        total_cost_usd=round(sum(t.estimated_cost_usd for t in traces), 6),
        cache_hits=sum(1 for t in traces if t.cache_hit),
    )


def run_hybrid_rag(
    query: str,
    *,
    retriever: HybridRetriever,
    router: CostAwareLLMRouter,
) -> RAGResult:
    """Baseline B: Hybrid BM25 + Vector RRF + Rerank -> direct synthesis (no CRAG grading or external tools)."""
    t0 = time.perf_counter()
    docs = retriever.search_hybrid_rrf(query, top_k=3)
    ret_ms = round((time.perf_counter() - t0) * 1000, 2)
    traces = [NodeTrace(node="hybrid_rrf_retrieve", model="local", latency_ms=ret_ms, detail=f"top_k={len(docs)}")]

    ctx = _format_context(docs)
    out = router.invoke_text(
        tier="frontier",
        system_prompt=(
            "Answer the user question concisely using ONLY the provided context. "
            "Cite sources inline using [DOC_ID]. If the context does not contain the answer, say 'Insufficient evidence'."
        ),
        user_prompt=f"Question: {query}\n\nContext:\n{ctx}",
        task_tag="synthesize_hybrid",
    )
    traces.append(
        NodeTrace(
            node="synthesize_hybrid",
            model=out["model"],
            latency_ms=out["latency_ms"],
            input_tokens=out["input_tokens"],
            output_tokens=out["output_tokens"],
            estimated_cost_usd=out["cost_usd"],
            cache_hit=out["cache_hit"],
        )
    )
    valid_ids = {d.doc_id for d in docs}
    answer = out["text"]
    abstained = any(k in answer.lower() for k in ("insufficient evidence", "cannot answer", "not provided", "do not have", "don't have", "no information"))
    return RAGResult(
        query=query,
        mode="hybrid",
        answer=answer,
        citations=_extract_citations(answer, valid_ids),
        abstained=abstained,
        grounded=True,
        route_selected="local_kb",
        graded_docs=[GradedDocument(doc=d, relevant=True, reason="hybrid RRF top-3") for d in docs],
        traces=traces,
        total_latency_ms=round(sum(t.latency_ms for t in traces), 2),
        total_input_tokens=sum(t.input_tokens for t in traces),
        total_output_tokens=sum(t.output_tokens for t in traces),
        total_cost_usd=round(sum(t.estimated_cost_usd for t in traces), 6),
        cache_hits=sum(1 for t in traces if t.cache_hit),
    )


def run_corrective_agentic_rag(
    query: str,
    *,
    retriever: HybridRetriever,
    router: CostAwareLLMRouter,
    cache: SQLiteRAGCache | None = None,
    max_rewrites: int = 1,
    offline_external: bool = False,
) -> RAGResult:
    """Full LangGraph StateGraph Corrective Multi-Source Agentic RAG with Cost-Aware Model Routing."""

    def route_query_node(state: RAGGraphState) -> dict[str, Any]:
        q_low = state["current_query"].lower()
        # Deterministic explicit-source guard + fast LLM router
        if "arxiv" in q_low:
            route = "arxiv"
            trace = NodeTrace(node="route_query", model="local-rule", latency_ms=0.1, cache_hit=True, detail="route=arxiv (explicit)")
            return {"route": route, "traces": [*state["traces"], trace]}
        if "wikipedia" in q_low:
            route = "wikipedia"
            trace = NodeTrace(node="route_query", model="local-rule", latency_ms=0.1, cache_hit=True, detail="route=wikipedia (explicit)")
            return {"route": route, "traces": [*state["traces"], trace]}

        out = router.invoke_text(
            tier="fast",
            system_prompt=(
                "You are a RAG query router. Default to 'local_kb' for all technical, AI/ML, distributed systems, "
                "databases, security, and internal company questions. Only choose 'arxiv' or 'wikipedia' if the user "
                "explicitly requests an external academic paper or Wikipedia article.\n"
                'Respond ONLY with JSON: {"route": "local_kb"|"arxiv"|"wikipedia", "reason": "..."}'
            ),
            user_prompt=f"Question: {state['current_query']}",
            task_tag="route",
        )
        parsed = parse_json_block(out["text"])
        route = parsed.get("route", "local_kb")
        if route not in ("local_kb", "arxiv", "wikipedia"):
            route = "local_kb"
        trace = NodeTrace(
            node="route_query",
            model=out["model"],
            latency_ms=out["latency_ms"],
            input_tokens=out["input_tokens"],
            output_tokens=out["output_tokens"],
            estimated_cost_usd=out["cost_usd"],
            cache_hit=out["cache_hit"],
            detail=f"route={route}",
        )
        return {"route": route, "traces": [*state["traces"], trace]}

    def retrieve_node(state: RAGGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        route = state["route"]
        q = state["current_query"]
        cache_hit = False
        if route == "arxiv":
            docs, cache_hit = search_arxiv(q, cache=cache, top_k=2, offline=offline_external)
        elif route == "wikipedia":
            docs, cache_hit = search_wikipedia(q, cache=cache, top_k=2, offline=offline_external)
        else:
            docs = retriever.search_hybrid_rrf(q, top_k=4)
            cache_hit = True
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        trace = NodeTrace(
            node=f"retrieve:{route}",
            model="local",
            latency_ms=elapsed,
            cache_hit=cache_hit,
            detail=f"retrieved={len(docs)} chunks",
        )
        return {"retrieved_docs": docs, "traces": [*state["traces"], trace]}

    def grade_documents_node(state: RAGGraphState) -> dict[str, Any]:
        docs = state["retrieved_docs"]
        if not docs:
            return {"graded_docs": []}

        ctx = _format_context(docs)
        out = router.invoke_text(
            tier="fast",
            system_prompt=(
                "You are a strict Corrective RAG document relevance grader. "
                "Given the question and retrieved chunks, return ONLY the DOC_IDs that contain direct, factual "
                "evidence to answer the question. If none of the chunks actually answer the question "
                "(e.g. unrelated topic, missing entity, or confidential secret not in text), return an empty list.\n"
                'Respond ONLY with JSON: {"relevant_ids": ["KB-01"], "reason": "short explanation"}'
            ),
            user_prompt=f"Question: {state['original_query']}\n\nRetrieved Chunks:\n{ctx}",
            task_tag="grade",
        )
        parsed = parse_json_block(out["text"])
        rel_ids = set(parsed.get("relevant_ids", []) or [])
        reason = str(parsed.get("reason", ""))
        graded = [
            GradedDocument(
                doc=d,
                relevant=(d.doc_id in rel_ids),
                reason=reason if d.doc_id in rel_ids else "Filtered as irrelevant by CRAG grader",
            )
            for d in docs
        ]
        trace = NodeTrace(
            node="grade_documents",
            model=out["model"],
            latency_ms=out["latency_ms"],
            input_tokens=out["input_tokens"],
            output_tokens=out["output_tokens"],
            estimated_cost_usd=out["cost_usd"],
            cache_hit=out["cache_hit"],
            detail=f"relevant={sum(1 for g in graded if g.relevant)}/{len(graded)}",
        )
        return {"graded_docs": graded, "traces": [*state["traces"], trace]}

    def rewrite_query_node(state: RAGGraphState) -> dict[str, Any]:
        out = router.invoke_text(
            tier="fast",
            system_prompt=(
                "Rewrite the search query into concise technical keywords to improve retrieval recall. "
                'Respond ONLY with JSON: {"rewritten_query": "..."}'
            ),
            user_prompt=f"Original question: {state['original_query']}",
            task_tag="rewrite",
        )
        parsed = parse_json_block(out["text"])
        new_q = str(parsed.get("rewritten_query") or state["original_query"]).strip()
        # Fallback to local_kb if an external source returned no relevant chunks and wasn't explicitly demanded
        next_route = state["route"]
        q_low = state["original_query"].lower()
        if next_route != "local_kb" and next_route not in q_low:
            next_route = "local_kb"
        trace = NodeTrace(
            node="rewrite_query",
            model=out["model"],
            latency_ms=out["latency_ms"],
            input_tokens=out["input_tokens"],
            output_tokens=out["output_tokens"],
            estimated_cost_usd=out["cost_usd"],
            cache_hit=out["cache_hit"],
            detail=f"rewritten='{new_q[:55]}' (route={next_route})",
        )
        return {
            "current_query": new_q,
            "route": next_route,
            "rewrites": state["rewrites"] + 1,
            "rewritten_queries": [*state["rewritten_queries"], new_q],
            "traces": [*state["traces"], trace],
        }

    def abstain_node(state: RAGGraphState) -> dict[str, Any]:
        msg = (
            "Insufficient evidence: none of the retrieved sources contain verified facts to answer "
            "this question, so I am abstaining rather than fabricating an answer."
        )
        trace = NodeTrace(
            node="abstain_guardrail",
            model="local",
            latency_ms=0.1,
            detail="0 relevant chunks after bounded retrieval; abstained safely",
        )
        return {
            "answer": msg,
            "citations": [],
            "abstained": True,
            "grounded": True,
            "grounding_reason": "Abstained safely due to zero relevant evidence.",
            "traces": [*state["traces"], trace],
        }

    def synthesize_node(state: RAGGraphState) -> dict[str, Any]:
        rel_docs = [g.doc for g in state["graded_docs"] if g.relevant]
        ctx = _format_context(rel_docs)
        out = router.invoke_text(
            tier="frontier",
            system_prompt=(
                "You are a grounded AI engineering assistant. Answer the question concisely using ONLY "
                "the verified context chunks below. Cite every factual statement inline with [DOC_ID]. "
                "Do not add external speculation."
            ),
            user_prompt=f"Question: {state['original_query']}\n\nVerified Context:\n{ctx}",
            task_tag="synthesize_agentic",
        )
        valid_ids = {d.doc_id for d in rel_docs}
        cites = _extract_citations(out["text"], valid_ids)
        trace = NodeTrace(
            node="synthesize_answer",
            model=out["model"],
            latency_ms=out["latency_ms"],
            input_tokens=out["input_tokens"],
            output_tokens=out["output_tokens"],
            estimated_cost_usd=out["cost_usd"],
            cache_hit=out["cache_hit"],
            detail=f"citations={cites}",
        )
        return {
            "answer": out["text"],
            "citations": cites,
            "abstained": False,
            "traces": [*state["traces"], trace],
        }

    def verify_grounding_node(state: RAGGraphState) -> dict[str, Any]:
        rel_docs = [g.doc for g in state["graded_docs"] if g.relevant]
        ctx = _format_context(rel_docs)
        out = router.invoke_text(
            tier="fast",
            system_prompt=(
                "Verify whether the draft answer is factually grounded in the verified context. "
                "Accurate paraphrasing, concise summaries, and correcting false premises using the context ARE grounded. "
                "Return grounded=false ONLY if the answer fabricates unsupported numbers, invents entities, or contradicts the context.\n"
                'Respond ONLY with JSON: {"grounded": true|false, "reason": "short explanation"}'
            ),
            user_prompt=f"Verified Context:\n{ctx}\n\nDraft Answer:\n{state['answer']}",
            task_tag="verify",
        )
        parsed = parse_json_block(out["text"])
        grounded = bool(parsed.get("grounded", True))
        reason = str(parsed.get("reason", "Verified against cited context."))
        trace = NodeTrace(
            node="verify_grounding",
            model=out["model"],
            latency_ms=out["latency_ms"],
            input_tokens=out["input_tokens"],
            output_tokens=out["output_tokens"],
            estimated_cost_usd=out["cost_usd"],
            cache_hit=out["cache_hit"],
            detail=f"grounded={grounded}",
        )
        return {
            "grounded": grounded,
            "grounding_reason": reason,
            "traces": [*state["traces"], trace],
        }

    def decide_after_grading(state: RAGGraphState) -> str:
        has_relevant = any(g.relevant for g in state["graded_docs"])
        if has_relevant:
            return "synthesize"
        if state["rewrites"] < state["max_rewrites"]:
            return "rewrite"
        return "abstain"

    graph = StateGraph(RAGGraphState)
    graph.add_node("route_query", route_query_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("abstain", abstain_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("verify_grounding", verify_grounding_node)

    graph.set_entry_point("route_query")
    graph.add_edge("route_query", "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {"synthesize": "synthesize", "rewrite": "rewrite_query", "abstain": "abstain"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("abstain", END)
    graph.add_edge("synthesize", "verify_grounding")
    graph.add_edge("verify_grounding", END)

    compiled = graph.compile()
    init_state: RAGGraphState = {
        "original_query": query,
        "current_query": query,
        "route": "local_kb",
        "retrieved_docs": [],
        "graded_docs": [],
        "rewrites": 0,
        "max_rewrites": max_rewrites,
        "rewritten_queries": [],
        "answer": "",
        "citations": [],
        "abstained": False,
        "grounded": True,
        "grounding_reason": "",
        "traces": [],
    }
    final = compiled.invoke(init_state)
    traces = final["traces"]

    return RAGResult(
        query=query,
        mode="agentic",
        answer=final["answer"],
        citations=final["citations"],
        abstained=final["abstained"],
        grounded=final["grounded"],
        grounding_reason=final["grounding_reason"],
        route_selected=final["route"],
        rewrites=final["rewrites"],
        rewritten_queries=final["rewritten_queries"],
        graded_docs=final["graded_docs"],
        traces=traces,
        total_latency_ms=round(sum(t.latency_ms for t in traces), 2),
        total_input_tokens=sum(t.input_tokens for t in traces),
        total_output_tokens=sum(t.output_tokens for t in traces),
        total_cost_usd=round(sum(t.estimated_cost_usd for t in traces), 6),
        cache_hits=sum(1 for t in traces if t.cache_hit),
    )
