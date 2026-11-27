"""Local, event-based analytics for AIha SmartSearch demo.

Only searches initiated in this demo are counted. These are not Softline website metrics.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_LOG_DB = Path(os.getenv('SMARTSEARCH_LOG_DB', str(Path(__file__).resolve().parent / 'data' / 'search_events.sqlite')))


def _connect(path: Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA busy_timeout=10000')
    conn.execute('''CREATE TABLE IF NOT EXISTS search_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S', 'now')),
        query TEXT NOT NULL,
        interpreted_query TEXT NOT NULL,
        segment TEXT NOT NULL,
        provider TEXT NOT NULL,
        primary_count INTEGER NOT NULL,
        alternative_count INTEGER NOT NULL,
        related_count INTEGER NOT NULL,
        elapsed_seconds REAL NOT NULL,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        completion_tokens INTEGER NOT NULL DEFAULT 0,
        total_tokens INTEGER NOT NULL DEFAULT 0,
        llm_fallback INTEGER NOT NULL DEFAULT 0
    )''')
    return conn


def log_search(result: Any, provider: str, path: Path = DEFAULT_LOG_DB) -> None:
    """Persist one actual completed search. Never store keys or model responses."""
    usage = result.usage or {}
    with _connect(path) as conn:
        conn.execute('''INSERT INTO search_events (
            query, interpreted_query, segment, provider,
            primary_count, alternative_count, related_count,
            elapsed_seconds, prompt_tokens, completion_tokens, total_tokens, llm_fallback
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', (
            result.query[:300], result.interpreted_query[:300], result.segment, provider,
            len(result.products), len(result.alternatives), len(result.related),
            result.elapsed_seconds,
            int(usage.get('prompt_tokens') or 0),
            int(usage.get('completion_tokens') or 0),
            int(usage.get('total_tokens') or 0),
            int(any(x.get('action') == 'llm_fallback' for x in result.steps)),
        ))


def _query(path: Path, sql: str, args: tuple = ()) -> list[dict]:
    with _connect(path) as conn:
        return [dict(r) for r in conn.execute(sql, args)]


def get_metrics(path: Path = DEFAULT_LOG_DB) -> dict:
    """Aggregates of this demo's searches, not store conversions or production traffic."""
    row = _query(path, '''SELECT
        COUNT(*) AS searches,
        COALESCE(SUM(CASE WHEN primary_count + alternative_count + related_count = 0 THEN 1 ELSE 0 END),0) AS zero_result,
        COALESCE(SUM(CASE WHEN primary_count = 0 THEN 1 ELSE 0 END),0) AS no_primary,
        COALESCE(ROUND(AVG(elapsed_seconds),2),0) AS avg_seconds,
        COALESCE(SUM(total_tokens),0) AS tokens,
        COALESCE(SUM(llm_fallback),0) AS llm_fallbacks
        FROM search_events''')[0]
    return row


def top_queries(path: Path = DEFAULT_LOG_DB, limit: int = 10) -> list[dict]:
    return _query(path, '''SELECT query, COUNT(*) AS searches,
       SUM(CASE WHEN primary_count = 0 THEN 1 ELSE 0 END) AS no_primary
       FROM search_events GROUP BY query
       ORDER BY searches DESC, query ASC LIMIT ?''', (limit,))


def unmet_queries(path: Path = DEFAULT_LOG_DB, limit: int = 15) -> list[dict]:
    return _query(path, '''SELECT query, COUNT(*) AS attempts,
       MAX(created_at) AS last_searched
       FROM search_events WHERE primary_count = 0
       GROUP BY query ORDER BY attempts DESC, last_searched DESC LIMIT ?''', (limit,))


def recent_events(path: Path = DEFAULT_LOG_DB, limit: int = 30) -> list[dict]:
    return _query(path, '''SELECT created_at, query, segment, provider,
       primary_count, alternative_count, related_count,
       elapsed_seconds, total_tokens, llm_fallback
       FROM search_events ORDER BY id DESC LIMIT ?''', (limit,))


def provider_summary(path: Path = DEFAULT_LOG_DB) -> list[dict]:
    """Public-safe aggregate metrics. Never exposes a buyer's query."""
    return _query(path, """SELECT provider, COUNT(*) AS searches,
        SUM(CASE WHEN primary_count = 0 THEN 1 ELSE 0 END) AS without_primary,
        COALESCE(ROUND(AVG(elapsed_seconds), 2), 0) AS avg_seconds,
        COALESCE(SUM(llm_fallback), 0) AS fallbacks
        FROM search_events GROUP BY provider ORDER BY searches DESC, provider ASC""")
