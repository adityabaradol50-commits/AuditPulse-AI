"""Unit and Integration Tests for SQLite Audit Persistence & History API."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app.db import (
    compute_audit_metrics,
    get_audit,
    init_db,
    list_audits,
    save_audit,
    set_db_path,
)
from app.integrations.github import GitHubClient, PRInfo
from app.main import app


@pytest.fixture(autouse=True)
def _isolated_sqlite_db(tmp_path: Path):
    """Isolate every test in an ephemeral SQLite database under tmp_path."""
    db_file = tmp_path / "test_audits.db"
    set_db_path(db_file)
    init_db(db_file)
    yield db_file
    set_db_path(None)


def test_save_list_and_get_audit():
    """Verify save_audit, list_audits ordering, and get_audit retrieval."""
    id1 = save_audit(
        source="ui",
        query_or_pr="Explain reentrancy",
        health_score=100,
        critical_count=0,
        medium_count=0,
        low_count=0,
        markdown_report="# Report 1",
    )
    id2 = save_audit(
        source="webhook",
        query_or_pr="https://github.com/org/repo/pull/42",
        health_score=65,
        critical_count=1,
        medium_count=1,
        low_count=0,
        markdown_report="# Report 2",
    )

    assert id2 > id1

    audits = list_audits(limit=10)
    assert len(audits) == 2
    # Newest first
    assert audits[0]["id"] == id2
    assert audits[0]["source"] == "webhook"
    assert audits[0]["critical_count"] == 1
    assert audits[1]["id"] == id1

    detail = get_audit(id2)
    assert detail is not None
    assert detail["markdown_report"] == "# Report 2"
    assert detail["health_score"] == 65
    assert get_audit(999999) is None


def test_compute_audit_metrics():
    """Verify severity metric extraction and health score calculation."""
    clean = compute_audit_metrics(None)
    assert clean == {
        "health_score": 100,
        "critical_count": 0,
        "medium_count": 0,
        "low_count": 0,
    }

    with_issues = compute_audit_metrics(
        {"summary": {"critical": 1, "high": 0, "medium": 1, "low": 0}}
    )
    assert with_issues["critical_count"] == 1
    assert with_issues["medium_count"] == 1
    assert with_issues["health_score"] == 65


def test_audits_rest_endpoints():
    """Test GET /api/v1/audits and GET /api/v1/audits/{audit_id}."""
    client = TestClient(app)

    empty_resp = client.get("/api/v1/audits")
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"audits": [], "count": 0}

    audit_id = save_audit(
        source="ui",
        query_or_pr="https://github.com/AuditPulse-AI/contracts/pull/7",
        health_score=65,
        critical_count=1,
        medium_count=1,
        low_count=0,
        markdown_report="# Security Review\nCritical issue found.",
    )

    list_resp = client.get("/api/v1/audits")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["count"] == 1
    assert list_data["audits"][0]["id"] == audit_id

    detail_resp = client.get(f"/api/v1/audits/{audit_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == audit_id
    assert "Critical issue found." in detail["markdown_report"]

    missing_resp = client.get("/api/v1/audits/99999")
    assert missing_resp.status_code == 404


@pytest.mark.anyio
async def test_sse_stream_persists_completed_audit():
    """Verify POST /api/v1/agent/stream saves the finished audit to SQLite."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        async with client.stream(
            "POST",
            "/api/v1/agent/stream",
            json={"query": "Audit https://github.com/AuditPulse-AI/contracts/pull/42"},
        ) as response:
            assert response.status_code == 200
            events = []
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    payload = line[6:].strip()
                    if payload != "[DONE]":
                        events.append(json.loads(payload))

    final_ev = events[-1]
    assert final_ev["is_complete"] is True
    assert isinstance(final_ev["audit_id"], int)

    stored = list_audits()
    assert len(stored) == 1
    assert stored[0]["source"] == "ui"
    assert stored[0]["id"] == final_ev["audit_id"]
    assert stored[0]["critical_count"] >= 1


@pytest.mark.anyio
async def test_webhook_audit_persists_to_sqlite():
    """Verify GitHub webhook execution saves completed audit with source='webhook'."""
    from app.api.webhooks import _run_audit_and_comment

    pr_info = PRInfo(
        owner="AuditPulse-AI",
        repo="contracts",
        pull_number=101,
        title="feat: vault changes",
        head_sha="deadbeef",
        html_url="https://github.com/AuditPulse-AI/contracts/pull/101",
        action="opened",
    )
    gh_client = GitHubClient(webhook_secret="", api_token="fake")
    gh_client.post_review = AsyncMock(return_value={"id": 10})  # type: ignore[method-assign]

    res = await _run_audit_and_comment(pr_info, gh_client)
    assert isinstance(res["audit_id"], int)

    stored = get_audit(res["audit_id"])
    assert stored is not None
    assert stored["source"] == "webhook"
    assert "pull/101" in stored["query_or_pr"]
    assert stored["critical_count"] >= 1


def test_postgres_url_detection_and_operations(monkeypatch):
    """Verify DATABASE_URL PostgreSQL routing with mocked SQLAlchemy engine."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from app import db

    # Clear SQLite override so DATABASE_URL is consulted
    set_db_path(None)
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@localhost:5432/auditpulse")

    assert db.get_database_url() == "postgresql://user:pass@localhost:5432/auditpulse"
    assert db.is_postgres_configured() is True

    executed_sql: list[str] = []

    class FakeResult:
        def __init__(self, scalar_val=None, rows=None):
            self._scalar = scalar_val
            self._rows = rows or []

        def scalar(self):
            return self._scalar

        def mappings(self):
            return self

        def __iter__(self):
            return iter(self._rows)

        def first(self):
            return self._rows[0] if self._rows else None

    class FakeConn:
        def execute(self, stmt, params=None):
            sql_text = str(stmt)
            executed_sql.append(sql_text)
            if "INSERT INTO audits" in sql_text:
                return FakeResult(scalar_val=42)
            if "WHERE id = :audit_id" in sql_text:
                return FakeResult(
                    rows=[
                        {
                            "id": 42,
                            "source": "webhook",
                            "query_or_pr": "https://github.com/org/repo/pull/9",
                            "health_score": 75,
                            "critical_count": 1,
                            "medium_count": 0,
                            "low_count": 0,
                            "markdown_report": "# PG Report",
                            "created_at": "2026-12-22T00:00:00+00:00",
                        }
                    ]
                )
            if "SELECT" in sql_text:
                return FakeResult(
                    rows=[
                        {
                            "id": 42,
                            "source": "webhook",
                            "query_or_pr": "https://github.com/org/repo/pull/9",
                            "health_score": 75,
                            "critical_count": 1,
                            "medium_count": 0,
                            "low_count": 0,
                            "created_at": "2026-12-22T00:00:00+00:00",
                        }
                    ]
                )
            return FakeResult()

    fake_engine = MagicMock()

    @contextmanager
    def _begin():
        yield FakeConn()

    @contextmanager
    def _connect():
        yield FakeConn()

    fake_engine.begin = _begin
    fake_engine.connect = _connect
    monkeypatch.setattr(db, "_get_pg_engine", lambda url: fake_engine)

    inserted_id = save_audit(
        source="webhook",
        query_or_pr="https://github.com/org/repo/pull/9",
        health_score=75,
        critical_count=1,
        medium_count=0,
        low_count=0,
        markdown_report="# PG Report",
    )
    assert inserted_id == 42

    listed = list_audits(limit=5)
    assert len(listed) == 1
    assert listed[0]["id"] == 42

    fetched = get_audit(42)
    assert fetched is not None
    assert fetched["markdown_report"] == "# PG Report"
    assert any("SERIAL PRIMARY KEY" in s for s in executed_sql)
    assert any("RETURNING id" in s for s in executed_sql)

