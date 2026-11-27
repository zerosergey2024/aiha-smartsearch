"""Atomically reserve a fixed number of DeepSeek calls in existing budget DB.

Both LLM interpretation and LLM reranking consume an admission; a quality
request reserves two units before either call. The original quota.py remains
unchanged and shares the same SQLite budget table.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from quota import DEFAULT_QUOTA_DB


def reserve_paid_calls(count: int = 2, *, limit: int | None = None,
                       path: Path = DEFAULT_QUOTA_DB, day: str | None = None) -> bool:
    if not 1 <= count <= 10:
        raise ValueError('count должен быть в диапазоне 1–10')
    if limit is None:
        limit = int(os.getenv('SMARTSEARCH_DAILY_LLM_LIMIT', '40'))
    if limit < count:
        return False
    if day is None:
        day = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=15, isolation_level=None) as conn:
        conn.execute('PRAGMA busy_timeout=15000')
        conn.execute('''CREATE TABLE IF NOT EXISTS daily_budget
                     (day TEXT PRIMARY KEY, admitted INTEGER NOT NULL)''')
        conn.execute('BEGIN IMMEDIATE')
        try:
            row = conn.execute('SELECT admitted FROM daily_budget WHERE day=?',
                               (day,)).fetchone()
            already = int(row[0]) if row else 0
            if already + count > limit:
                conn.execute('COMMIT')
                return False
            conn.execute('''INSERT INTO daily_budget(day, admitted) VALUES(?, ?)
                 ON CONFLICT(day) DO UPDATE SET admitted=admitted+excluded.admitted''',
                 (day, count))
            conn.execute('COMMIT')
            return True
        except BaseException:
            conn.execute('ROLLBACK')
            raise
