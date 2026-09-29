"""FastAPI endpoint tests for Agentic RAG Studio UI & API (0 API calls)."""

from fastapi.testclient import TestClient

from agentic_rag_engine.server import app

client = TestClient(app)


def test_index_returns_light_themed_html() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Agentic RAG Studio" in resp.text
    assert "#f8fafc" in resp.text


def test_overview_endpoint_returns_reports_and_questions() -> None:
    resp = client.get("/api/overview")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["questions"]) == 50
    assert data["live"] is not None
    assert "cache" in data


def test_query_endpoint_mock_agentic_and_abstention() -> None:
    r_ok = client.post(
        "/api/query",
        json={"question": "How does RRF combine BM25 and vector rankings?", "rag_mode": "agentic", "exec_mode": "mock"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()["result"]
    assert body["mode"] == "agentic"
    assert body["abstained"] is False
    assert len(body["citations"]) >= 1

    r_abs = client.post(
        "/api/query",
        json={"question": "What was Hyperion Quantum Robotics Q4 2027 revenue?", "rag_mode": "agentic", "exec_mode": "mock"},
    )
    assert r_abs.status_code == 200
    assert r_abs.json()["result"]["abstained"] is True
