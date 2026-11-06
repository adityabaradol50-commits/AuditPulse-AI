from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "AuditPulse AI Backend"


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "Welcome to AuditPulse AI API" in data["message"]


def test_audit_api_endpoint_pr_flow():
    response = client.post(
        "/api/audit",
        json={"query": "Audit PR https://github.com/AuditPulse-AI/core/pull/1"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["node_history"] == ["router_node", "static_analysis_node", "synthesis_node"]
    assert "Security Review" in data["report"]


def test_audit_api_endpoint_query_flow():
    response = client.post(
        "/api/audit",
        json={"query": "Explain reentrancy checks"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["node_history"] == ["router_node", "retriever_node", "synthesis_node"]
    assert len(data["retrieved_docs"]) >= 1
