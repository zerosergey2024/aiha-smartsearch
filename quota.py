"""Atomic, global daily admission limit for paid DeepSeek demo requests.

Counts admissions, not API retries or tokens. Purpose: prevent unlimited
public consumption of the developer's API budget. Does not replace provider
budget controls, auth, or WAF.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_QUOTA_DB = Path(__file__).resolve().parent / "data" / "llm_quota.sqlite"


def reserve_llm_call(limit: int | None = None, path: Path = DEFAULT_QUOTA_DB,
                     day: str | None = None) -> bool:
    if limit is None:
        limit = int(os.getenv("SMARTSEARCH_DAILY_LLM_LIMIT", "40"))
    if limit <= 0:
        return False
    if day is None:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=15, isolation_level=None) as conn:
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("CREATE TABLE IF NOT EXISTS daily_budget (day TEXT PRIMARY KEY, admitted INTEGER NOT NULL)")
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute("SELECT admitted FROM daily_budget WHERE day=?", (day,)).fetchone()
            if row and row[0] >= limit:
                conn.execute("COMMIT")
                return False
            conn.execute("INSERT INTO daily_budget(day, admitted) VALUES(?, 1) "
                         "ON CONFLICT(day) DO UPDATE SET admitted=admitted+1", (day,))
            conn.execute("COMMIT")
            return True
        except BaseException:
            conn.execute("ROLLBACK")
            raise
