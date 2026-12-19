"""Lightweight SQLite persistence layer for AuditPulse AI audit history."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "auditpulse.db"
_DB_PATH_OVERRIDE: Optional[Path] = None


def get_db_path() -> Path:
    """Resolve the active SQLite database path."""
    if _DB_PATH_OVERRIDE is not None:
        return _DB_PATH_OVERRIDE
    env_path = os.getenv("AUDIT_DB_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return _DEFAULT_DB_PATH


def set_db_path(path: Optional[Path | str]) -> None:
    """Override the SQLite database path (primarily for isolated tests)."""
    global _DB_PATH_OVERRIDE
    _DB_PATH_OVERRIDE = Path(path) if path is not None else None


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Create the audits table if it does not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                query_or_pr TEXT NOT NULL,
                health_score INTEGER NOT NULL,
                critical_count INTEGER NOT NULL DEFAULT 0,
                medium_count INTEGER NOT NULL DEFAULT 0,
                low_count INTEGER NOT NULL DEFAULT 0,
                markdown_report TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def compute_audit_metrics(
    static_results: Optional[Dict[str, Any]],
) -> Dict[str, int]:
    """Derive severity counts and overall health score from static analysis output."""
    if not static_results:
        return {
            "health_score": 100,
            "critical_count": 0,
            "medium_count": 0,
            "low_count": 0,
        }

    summary = static_results.get("summary") or {}
    critical = int(summary.get("critical", 0) or 0)
    high = int(summary.get("high", 0) or 0)
    medium = int(summary.get("medium", 0) or 0)
    low = int(summary.get("low", 0) or 0)

    health_score = max(0, 100 - critical * 25 - high * 15 - medium * 10 - low * 5)
    return {
        "health_score": health_score,
        "critical_count": critical,
        "medium_count": medium,
        "low_count": low,
    }


def save_audit(
    source: str,
    query_or_pr: str,
    health_score: int,
    critical_count: int,
    medium_count: int,
    low_count: int,
    markdown_report: str,
    created_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Persist a completed audit record and return its integer ID."""
    init_db(db_path)
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO audits (
                source,
                query_or_pr,
                health_score,
                critical_count,
                medium_count,
                low_count,
                markdown_report,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                query_or_pr,
                int(health_score),
                int(critical_count),
                int(medium_count),
                int(low_count),
                markdown_report,
                timestamp,
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_audits(
    limit: int = 20,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return recent audits ordered from newest to oldest."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                source,
                query_or_pr,
                health_score,
                critical_count,
                medium_count,
                low_count,
                created_at
            FROM audits
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            (int(limit), int(offset)),
        ).fetchall()
    return [dict(row) for row in rows]


def get_audit(
    audit_id: int,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch a single audit record including its full markdown report."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                id,
                source,
                query_or_pr,
                health_score,
                critical_count,
                medium_count,
                low_count,
                markdown_report,
                created_at
            FROM audits
            WHERE id = ?
            """,
            (int(audit_id),),
        ).fetchone()
    return dict(row) if row is not None else None
