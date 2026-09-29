"""FastAPI server & interactive Agentic RAG Studio UI (Query Playground + 3-Way Ablation Dashboard)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from agentic_rag_engine.cache import SQLiteRAGCache
from agentic_rag_engine.config import get_cache_path, get_model_profile
from agentic_rag_engine.graph import (
    run_corrective_agentic_rag,
    run_hybrid_rag,
    run_naive_rag,
)
from agentic_rag_engine.llm_router import CostAwareLLMRouter
from agentic_rag_engine.retriever import HybridRetriever

app = FastAPI(title="Agentic RAG Studio", version="0.1.0")

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "knowledge_corpus.json"
QUESTIONS_PATH = REPO_ROOT / "data" / "eval_questions.json"
REPORTS_DIR = REPO_ROOT / "reports"

RETRIEVER = HybridRetriever.from_json(CORPUS_PATH)


class QueryRequest(BaseModel):
    question: str
    rag_mode: str = "agentic"  # "naive" | "hybrid" | "agentic"
    exec_mode: str = "live"    # "live" (cached) | "mock"


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    live_path = REPORTS_DIR / "live_ablation.json"
    mock_path = REPORTS_DIR / "mock_ablation.json"
    live_report = json.loads(live_path.read_text(encoding="utf-8")) if live_path.exists() else None
    mock_report = json.loads(mock_path.read_text(encoding="utf-8")) if mock_path.exists() else None
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    cache = SQLiteRAGCache(get_cache_path())
    return {
        "live": live_report,
        "mock": mock_report,
        "questions": questions,
        "cache": cache.stats(),
    }


@app.post("/api/query")
def run_query_api(req: QueryRequest) -> dict[str, Any]:
    cache = SQLiteRAGCache(get_cache_path())
    if req.exec_mode == "mock":
        router = CostAwareLLMRouter(primary=None, secondary=None, mock_mode=True)
    else:
        router = CostAwareLLMRouter(
            primary=get_model_profile("primary"),
            secondary=get_model_profile("secondary"),
            cache=cache,
            mock_mode=False,
        )

    if req.rag_mode == "naive":
        res = run_naive_rag(req.question, retriever=RETRIEVER, router=router)
    elif req.rag_mode == "hybrid":
        res = run_hybrid_rag(req.question, retriever=RETRIEVER, router=router)
    else:
        res = run_corrective_agentic_rag(
            req.question,
            retriever=RETRIEVER,
            router=router,
            cache=cache,
            max_rewrites=1,
            offline_external=(req.exec_mode == "mock"),
        )
    return {"result": res.model_dump(), "cache": cache.stats()}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return UI_HTML


UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agentic RAG Studio — Corrective Multi-Source LangGraph</title>
  <style>
    :root {
      --bg: #f8fafc; --surface: #ffffff; --surface-2: #f1f5f9; --border: #e2e8f0;
      --text: #0f172a; --muted: #64748b; --accent: #0284c7; --purple: #7c3aed;
      --green: #059669; --amber: #d97706; --red: #dc2626;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
      background: linear-gradient(180deg, #f0f9ff 0%, var(--bg) 240px);
      color: var(--text); min-height: 100vh;
    }
    header {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
      padding: 16px 28px; border-bottom: 1px solid var(--border); background: rgba(255,255,255,0.92);
      backdrop-filter: blur(10px); position: sticky; top: 0; z-index: 20;
    }
    .brand h1 { margin: 0; font-size: 20px; color: #0f172a; }
    .brand p { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
    .pill {
      padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
      background: #f1f5f9; color: #334155; border: 1px solid var(--border);
    }
    .pill.green { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
    main { max-width: 1420px; margin: 0 auto; padding: 22px 28px 48px; }
    .tabs { display: flex; gap: 8px; margin-bottom: 18px; }
    button {
      background: var(--surface); color: var(--text); border: 1px solid var(--border);
      padding: 8px 14px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
      box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }
    button:hover { border-color: var(--accent); background: #f8fafc; }
    button.active { border-color: var(--accent); background: #e0f2fe; color: #0369a1; }
    button.primary { background: linear-gradient(135deg, #0284c7, #6366f1); color: #ffffff; border: none; }
    button.primary:hover { filter: brightness(1.06); }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
      box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }
    .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }
    .kpi-val { font-size: 26px; font-weight: 700; margin: 6px 0 2px; color: #0f172a; }
    .kpi-sub { font-size: 12px; color: var(--muted); }
    .section-title { font-size: 13px; color: #0369a1; text-transform: uppercase; letter-spacing: 0.08em; margin: 22px 0 10px; font-weight: 700; }
    table {
      width: 100%; border-collapse: collapse; background: var(--surface);
      border: 1px solid var(--border); border-radius: 12px; overflow: hidden; font-size: 13px;
      box-shadow: 0 1px 3px rgba(15,23,42,0.05);
    }
    th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { background: var(--surface-2); color: #475569; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
    tr:last-child td { border-bottom: none; }
    tbody tr.clickable { cursor: pointer; }
    tbody tr.clickable:hover { background: #f8fafc; }
    tbody tr.selected { background: #e0f2fe !important; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
    .badge.pass { background: #dcfce7; color: #15803d; }
    .badge.fail { background: #fee2e2; color: #b91c1c; }
    .badge.warn { background: #fef3c7; color: #b45309; }
    .badge.info { background: #e0f2fe; color: #0369a1; }
    .two-col { display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; align-items: start; }
    @media (max-width: 1050px) { .two-col { grid-template-columns: 1fr; } }
    .box { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 12px; margin-bottom: 10px; white-space: pre-wrap; color: #1e293b; }
    .node-step { border-left: 3px solid var(--accent); padding: 7px 10px; margin-bottom: 8px; background: #f8fafc; border: 1px solid var(--border); border-left-width: 3px; border-radius: 0 8px 8px 0; font-size: 12px; }
    .node-step.frontier { border-left-color: var(--purple); }
    .node-step.abstain { border-left-color: var(--amber); }
    .chunk { border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; background: #ffffff; font-size: 12px; }
    .chunk.rel { border-left: 3px solid var(--green); background: #f0fdf4; }
    .chunk.irrel { border-left: 3px solid var(--red); background: #fef2f2; opacity: 0.85; }
    .play-bar { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; }
    input[type="text"], select {
      background: var(--surface); color: var(--text); border: 1px solid #cbd5e1;
      border-radius: 8px; padding: 8px 12px; font-size: 13px;
    }
    input[type="text"] { flex: 1; min-width: 280px; }
    .muted { color: var(--muted); font-size: 12px; }
    code { background: #f1f5f9; color: #0f172a; padding: 1px 5px; border-radius: 4px; font-size: 11px; border: 1px solid #e2e8f0; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Agentic RAG Studio</h1>
      <p>LangGraph Corrective Multi-Source RAG &bull; Hybrid BM25+Vector RRF &bull; Cost-Aware Routing (DeepSeek v4 Pro + GPT-6 Luna)</p>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span id="cachePill" class="pill green">SQLite Cache: loading...</span>
    </div>
  </header>

  <main>
    <div class="tabs">
      <button id="tabAblation" class="active" onclick="showTab('ablation')">3-Way Ablation Benchmark (Naive vs Hybrid vs Agentic CRAG)</button>
      <button id="tabPlayground" onclick="showTab('playground')">Interactive Live Query Playground (Cached)</button>
    </div>

    <!-- TAB 1: ABLATION BENCHMARK -->
    <section id="secAblation">
      <div id="kpiGrid" class="kpi-grid"></div>

      <div class="section-title">3-Way Ablation Comparison (50-Question CRAG / RGB / RAGTruth / HotpotQA Suite)</div>
      <table>
        <thead>
          <tr>
            <th>RAG Mode</th><th>Pass Rate</th><th>Fact Recall</th><th>Citation Precision</th>
            <th>Abstention Acc. (Traps)</th><th>Grounding</th><th>Avg Rewrites</th><th>p95 Latency</th><th>Est. Cost</th>
          </tr>
        </thead>
        <tbody id="summaryBody"></tbody>
      </table>

      <div class="section-title">Per-Question Diff &amp; LangGraph Trace Inspector (Click any row)</div>
      <div class="play-bar">
        <select id="fMode" onchange="renderRows()">
          <option value="">All Modes</option>
          <option value="agentic">agentic (Corrective CRAG)</option>
          <option value="hybrid">hybrid (BM25 + Vector RRF)</option>
          <option value="naive">naive (Vector Baseline)</option>
        </select>
        <select id="fCat" onchange="renderRows()">
          <option value="">All Categories (50)</option>
          <option value="single_hop_technical">single_hop_technical (10)</option>
          <option value="multi_hop_hotpot">multi_hop_hotpot (10)</option>
          <option value="comparison_crag">comparison_crag (6)</option>
          <option value="noise_and_counterfactual_rgb">noise_and_counterfactual_rgb (6)</option>
          <option value="false_premise_crag">false_premise_crag (5)</option>
          <option value="external_multisource">external_multisource (5)</option>
          <option value="negative_rejection_rgb">negative_rejection_rgb (8)</option>
        </select>
      </div>
      <div class="two-col">
        <table>
          <thead>
            <tr><th>ID</th><th>Mode</th><th>Category</th><th>Route</th><th>Rewrites</th><th>Abstained</th><th>Latency</th><th>Status</th></tr>
          </thead>
          <tbody id="rowsBody"></tbody>
        </table>
        <div id="inspector" class="card" style="position:sticky;top:82px;max-height:calc(100vh - 104px);overflow-y:auto;">
          <div class="muted">Click any benchmark row to inspect its LangGraph node path, graded chunks, citations, and routed model costs.</div>
        </div>
      </div>
    </section>

    <!-- TAB 2: INTERACTIVE QUERY PLAYGROUND -->
    <section id="secPlayground" class="hidden">
      <div class="card" style="margin-bottom:16px;">
        <div class="kpi-label" style="margin-bottom:8px;">Run Query Against Cached Multi-Source Engine</div>
        <div class="play-bar">
          <select id="presetSelect" onchange="pickPreset()"><option value="">Select a cached benchmark question...</option></select>
          <select id="playRagMode">
            <option value="agentic">Corrective Agentic RAG (LangGraph + Routing)</option>
            <option value="hybrid">Hybrid BM25+Vector RRF RAG</option>
            <option value="naive">Naive Vector RAG</option>
          </select>
          <button class="primary" onclick="runPlayground()">&#9654; Run Query</button>
        </div>
        <div class="play-bar" style="margin-bottom:0;">
          <input id="playInput" type="text" placeholder="Ask about LangGraph, MCP, RRF, arXiv RAG paper, Wikipedia Transformer, or test an unanswerable trap..." />
        </div>
      </div>
      <div id="playOutput" class="card">
        <div class="muted">Pick a preset question or type a query and click <strong>Run Query</strong> to watch the LangGraph pipeline execute.</div>
      </div>
    </section>
  </main>

  <script>
    let DATA = null;
    let ACTIVE_REPORT = null;
    let SEL_IDX = null;

    function esc(s) {
      return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    function showTab(tab) {
      document.getElementById('secAblation').classList.toggle('hidden', tab !== 'ablation');
      document.getElementById('secPlayground').classList.toggle('hidden', tab !== 'playground');
      document.getElementById('tabAblation').classList.toggle('active', tab === 'ablation');
      document.getElementById('tabPlayground').classList.toggle('active', tab === 'playground');
    }

    async function loadOverview() {
      const res = await fetch('/api/overview');
      DATA = await res.json();
      const c = DATA.cache || {};
      document.getElementById('cachePill').textContent = `SQLite Cache: ${c.llm_cached_entries || 0} LLM | ${c.search_cached_entries || 0} Search`;
      ACTIVE_REPORT = DATA.live || DATA.mock;

      const sel = document.getElementById('presetSelect');
      (DATA.questions || []).forEach(q => {
        const opt = document.createElement('option');
        opt.value = q.question;
        opt.textContent = `[${q.id} · ${q.category}] ${q.question.slice(0, 82)}`;
        sel.appendChild(opt);
      });
      if (DATA.questions && DATA.questions.length) {
        document.getElementById('playInput').value = DATA.questions[0].question;
      }

      if (ACTIVE_REPORT) {
        renderKPIs(ACTIVE_REPORT);
        renderSummary(ACTIVE_REPORT);
        renderRows();
      }
    }

    function pickPreset() {
      const v = document.getElementById('presetSelect').value;
      if (v) document.getElementById('playInput').value = v;
    }

    function renderKPIs(rep) {
      const byMode = Object.fromEntries(rep.summaries.map(s => [s.mode, s]));
      const ag = byMode.agentic || rep.summaries[0];
      const nv = byMode.naive || ag;
      const cards = [
        { label: 'Agentic CRAG Pass Rate', val: `${(ag.pass_rate*100).toFixed(1)}%`, sub: `${ag.passed_questions}/${ag.total_questions} vs Naive ${(nv.pass_rate*100).toFixed(1)}%` },
        { label: 'Abstention Accuracy (Traps)', val: `${(ag.abstention_accuracy*100).toFixed(1)}%`, sub: `vs Naive ${(nv.abstention_accuracy*100).toFixed(1)}% (hallucination traps)` },
        { label: 'Citation Precision', val: `${(ag.avg_citation_precision*100).toFixed(1)}%`, sub: `Grounding rate ${(ag.grounding_rate*100).toFixed(1)}%` },
        { label: 'Cost-Aware Routing', val: `$${ag.total_cost_usd.toFixed(4)}`, sub: `${rep.secondary_model} control + ${rep.primary_model} synthesis` },
      ];
      document.getElementById('kpiGrid').innerHTML = cards.map(c => `
        <div class="card">
          <div class="kpi-label">${esc(c.label)}</div>
          <div class="kpi-val">${esc(c.val)}</div>
          <div class="kpi-sub">${esc(c.sub)}</div>
        </div>
      `).join('');
    }

    function renderSummary(rep) {
      document.getElementById('summaryBody').innerHTML = rep.summaries.map(s => {
        const cls = s.pass_rate >= 0.9 ? 'pass' : (s.pass_rate >= 0.7 ? 'warn' : 'fail');
        return `
          <tr>
            <td><strong>${esc(s.mode)}</strong></td>
            <td><span class="badge ${cls}">${(s.pass_rate*100).toFixed(1)}% (${s.passed_questions}/${s.total_questions})</span></td>
            <td>${(s.avg_fact_recall*100).toFixed(1)}%</td>
            <td>${(s.avg_citation_precision*100).toFixed(1)}%</td>
            <td>${(s.abstention_accuracy*100).toFixed(1)}%</td>
            <td>${(s.grounding_rate*100).toFixed(1)}%</td>
            <td>${s.avg_rewrites.toFixed(2)}</td>
            <td>${s.p95_latency_ms.toFixed(0)} ms</td>
            <td>$${s.total_cost_usd.toFixed(4)}</td>
          </tr>
        `;
      }).join('');
    }

    function renderRows() {
      const fMode = document.getElementById('fMode').value;
      const fCat = document.getElementById('fCat').value;
      let firstIdx = null;
      const html = [];
      (ACTIVE_REPORT.results || []).forEach((r, idx) => {
        if (fMode && r.mode !== fMode) return;
        if (fCat && r.category !== fCat) return;
        if (firstIdx === null) firstIdx = idx;
        html.push(`
          <tr class="clickable ${SEL_IDX === idx ? 'selected' : ''}" onclick="inspectRow(${idx})">
            <td><code>${esc(r.question_id)}</code></td>
            <td><span class="pill">${esc(r.mode)}</span></td>
            <td>${esc(r.category)}</td>
            <td><code>${esc(r.route_selected)}</code></td>
            <td>${r.rewrites}</td>
            <td>${r.abstained ? '<span class="badge warn">ABSTAINED</span>' : '<span class="muted">no</span>'}</td>
            <td>${r.latency_ms.toFixed(0)} ms</td>
            <td><span class="badge ${r.passed ? 'pass' : 'fail'}">${r.passed ? 'PASS' : 'FAIL'}</span></td>
          </tr>
        `);
      });
      document.getElementById('rowsBody').innerHTML = html.join('');
      if (SEL_IDX === null && firstIdx !== null) inspectRow(firstIdx);
    }

    function renderResultDetail(r) {
      const tracesHtml = (r.traces || []).map(t => {
        const cls = t.node.includes('synthesize') ? 'frontier' : (t.node.includes('abstain') ? 'abstain' : '');
        return `
          <div class="node-step ${cls}">
            <strong>${esc(t.node)}</strong> &bull; <code>${esc(t.model)}</code> &bull; ${t.latency_ms.toFixed(1)} ms
            ${t.estimated_cost_usd ? `&bull; $${t.estimated_cost_usd.toFixed(5)}` : ''}
            ${t.cache_hit ? '<span class="badge pass" style="margin-left:6px">CACHE</span>' : ''}
            ${t.detail ? `<div class="muted">${esc(t.detail)}</div>` : ''}
          </div>
        `;
      }).join('');

      const docsHtml = (r.graded_docs || []).map(g => `
        <div class="chunk ${g.relevant ? 'rel' : 'irrel'}">
          <strong>[${esc(g.doc.doc_id)}] ${esc(g.doc.title)}</strong>
          <span class="badge ${g.relevant ? 'pass' : 'fail'}" style="margin-left:6px">${g.relevant ? 'RELEVANT' : 'FILTERED'}</span>
          <span class="muted">(${esc(g.doc.source)} &bull; score=${g.doc.score})</span>
          <div class="muted" style="margin-top:4px">${esc(g.doc.content.slice(0, 200))}...</div>
        </div>
      `).join('') || '<div class="muted">No retrieved chunks.</div>';

      return `
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
          <span class="badge info">${esc(r.mode)}</span>
          <span class="pill">Route: ${esc(r.route_selected)}</span>
          <span class="pill">Citations: ${esc((r.citations || []).join(', ') || 'none')}</span>
          <span class="pill">Cost: $${(r.cost_usd ?? r.total_cost_usd ?? 0).toFixed(5)}</span>
        </div>
        <div class="kpi-label" style="margin-bottom:4px">Question</div>
        <div class="box">${esc(r.question || r.query)}</div>
        <div class="kpi-label" style="margin-bottom:4px">Grounded Answer</div>
        <div class="box">${esc(r.answer)}</div>
        <div class="kpi-label" style="margin:10px 0 6px">LangGraph Node Execution &amp; Model Routing</div>
        ${tracesHtml}
        <div class="kpi-label" style="margin:10px 0 6px">Retrieved &amp; CRAG-Graded Chunks</div>
        ${docsHtml}
      `;
    }

    function inspectRow(idx) {
      SEL_IDX = idx;
      const r = ACTIVE_REPORT.results[idx];
      document.getElementById('inspector').innerHTML = renderResultDetail(r);
      document.querySelectorAll('#rowsBody tr').forEach(tr => tr.classList.remove('selected'));
      const match = document.querySelector(`#rowsBody tr[onclick="inspectRow(${idx})"]`);
      if (match) match.classList.add('selected');
    }

    async function runPlayground() {
      const q = document.getElementById('playInput').value.trim();
      if (!q) return;
      const rag_mode = document.getElementById('playRagMode').value;
      document.getElementById('playOutput').innerHTML = '<div class="muted">Executing LangGraph pipeline...</div>';
      const res = await fetch('/api/query', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ question: q, rag_mode, exec_mode: 'live' })
      });
      const out = await res.json();
      const c = out.cache || {};
      document.getElementById('cachePill').textContent = `SQLite Cache: ${c.llm_cached_entries || 0} LLM | ${c.search_cached_entries || 0} Search`;
      document.getElementById('playOutput').innerHTML = renderResultDetail(out.result);
    }

    loadOverview();
  </script>
</body>
</html>
"""
