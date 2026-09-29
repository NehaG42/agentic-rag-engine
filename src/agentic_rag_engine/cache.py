"""Unified SQLite disk cache for LLM responses and external arXiv/Wikipedia search results."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class SQLiteRAGCache:
    """Zero-waste deterministic cache for both LLM calls and external retrieval APIs."""

    def __init__(self, db_path: str | Path = ".cache/rag_cache.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.llm_hits = 0
        self.llm_misses = 0
        self.search_hits = 0
        self.search_misses = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30.0)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS search_cache (
                    cache_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def hash_payload(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_llm(self, key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM llm_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            self.llm_misses += 1
            return None
        self.llm_hits += 1
        return json.loads(row[0])

    def set_llm(self, key: str, model: str, payload: dict[str, Any]) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (cache_key, model, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (key, model, json.dumps(payload, default=str), now),
            )
            conn.commit()

    def get_search(self, key: str) -> list[dict[str, Any]] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM search_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if row is None:
            self.search_misses += 1
            return None
        self.search_hits += 1
        return json.loads(row[0])

    def set_search(self, key: str, source: str, docs: list[dict[str, Any]]) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO search_cache (cache_key, source, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (key, source, json.dumps(docs, default=str), now),
            )
            conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            llm_total = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
            search_total = conn.execute("SELECT COUNT(*) FROM search_cache").fetchone()[0]
            by_model = dict(
                conn.execute("SELECT model, COUNT(*) FROM llm_cache GROUP BY model").fetchall()
            )
        return {
            "db_path": str(self.db_path),
            "llm_cached_entries": llm_total,
            "search_cached_entries": search_total,
            "entries_by_model": by_model,
            "session_llm_hits": self.llm_hits,
            "session_llm_misses": self.llm_misses,
            "session_search_hits": self.search_hits,
            "session_search_misses": self.search_misses,
        }
