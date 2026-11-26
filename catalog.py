"""AIha SmartSearch — импорт YML-feed Softline в SQLite с индексом FTS5.

Команды:
    python catalog.py build --source "data/Mindbox.yml.gz.xml"
    python catalog.py stats
    python catalog.py search "astra linux"

Требование: lxml (`python -m pip install lxml`).
Этот модуль реализует только импорт и первичный текстовый поиск,
не гибридное ранжирование и не агентную логику.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from lxml import etree

DEFAULT_DB = Path(__file__).parent / "data" / "catalog.sqlite"
BATCH_SIZE = 2000

SCHEMA = """
CREATE TABLE categories (
    id TEXT PRIMARY KEY,
    parent_id TEXT,
    name TEXT NOT NULL,
    full_path TEXT NOT NULL
);
CREATE TABLE offers (
    offer_id TEXT PRIMARY KEY,
    group_id TEXT,
    name TEXT NOT NULL,
    vendor TEXT NOT NULL,
    description TEXT NOT NULL,
    category_id TEXT,
    category_name TEXT NOT NULL,
    category_path TEXT NOT NULL,
    url TEXT NOT NULL,
    picture TEXT NOT NULL,
    price REAL,
    oldprice REAL,
    available INTEGER NOT NULL,
    params_json TEXT NOT NULL
);
CREATE VIRTUAL TABLE offers_fts USING fts5(
    name, vendor, category_name, description,
    content='offers', content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);
CREATE INDEX idx_offers_group ON offers(group_id);
CREATE INDEX idx_offers_category ON offers(category_id);
CREATE INDEX idx_offers_available ON offers(available);
"""

IMPORTANT_PARAMS = frozenset({
    "Тип продукта", "Тип лицензии", "Тип организации", "Пользователь",
    "Срок действия", "Версия", "Модель лицензирования", "Способ доставки",
    "Совместимая архитектура/платформа", "Количество лицензий",
})


def category_full_path(category_id: str, categories: dict[str, tuple[str, str | None]]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    current: str | None = category_id
    while current and current in categories and current not in seen:
        seen.add(current)
        name, parent = categories[current]
        if name:
            parts.append(name)
        current = parent
    return " / ".join(reversed(parts))


def parse_number(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value.strip().replace(",", "."))
    except (ValueError, AttributeError):
        return None


def collect_offer(elem: Any, categories: dict[str, tuple[str, str | None]]) -> tuple[Any, ...]:
    fields: dict[str, str] = {}
    params: dict[str, list[str]] = {}
    for child in elem:
        if child.tag == "param":
            param_name = (child.get("name") or "").strip()
            param_value = (child.text or "").strip()
            if param_name in IMPORTANT_PARAMS and param_value:
                params.setdefault(param_name, []).append(param_value)
        elif isinstance(child.tag, str):
            fields[child.tag] = (child.text or "").strip()
    category_id = fields.get("categoryId", "")
    category_name = categories.get(category_id, ("", None))[0]
    group_id = elem.get("group_id") or fields.get("group_id") or None
    return (
        elem.get("id", ""), group_id, fields.get("name", ""),
        fields.get("vendor", ""), fields.get("description", ""),
        category_id, category_name, category_full_path(category_id, categories),
        fields.get("url", ""), fields.get("picture", ""),
        parse_number(fields.get("price")), parse_number(fields.get("oldprice")),
        1 if elem.get("available") == "true" else 0,
        json.dumps(params, ensure_ascii=False),
    )


def build(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"YML-файл не найден: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_suffix(".building.sqlite")
    if staging.exists():
        staging.unlink()
    conn = sqlite3.connect(staging)
    started = time.monotonic()
    n = 0
    categories: dict[str, tuple[str, str | None]] = {}
    try:
        conn.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; " + SCHEMA)
        cursor = conn.cursor()
        batch: list[tuple[Any, ...]] = []
        context = etree.iterparse(
            str(source), events=("end",), tag=("category", "offer"),
            load_dtd=False, no_network=True, resolve_entities=False,
            huge_tree=True,
        )
        for _event, elem in context:
            if elem.tag == "category":
                cid = elem.get("id")
                if cid:
                    categories[cid] = ((elem.text or "").strip(), elem.get("parentId"))
            elif elem.tag == "offer":
                row = collect_offer(elem, categories)
                if row[0] and row[2]:
                    batch.append(row)
                    n += 1
                if len(batch) >= BATCH_SIZE:
                    cursor.executemany(
                        "INSERT OR REPLACE INTO offers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        batch,
                    )
                    batch.clear()
                if n and n % 30000 == 0:
                    print(f"Обработано предложений: {n:,}", flush=True)
            elem.clear()
            parent = elem.getparent()
            if parent is not None:
                while elem.getprevious() is not None:
                    del parent[0]
        if batch:
            cursor.executemany("INSERT OR REPLACE INTO offers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
        cursor.executemany(
            "INSERT INTO categories VALUES (?,?,?,?)",
            [(cid, parent, name, category_full_path(cid, categories))
             for cid, (name, parent) in categories.items()],
        )
        conn.commit()
        print("Создаётся текстовый индекс FTS5...", flush=True)
        cursor.execute("INSERT INTO offers_fts(offers_fts) VALUES ('rebuild')")
        conn.commit()
        cursor.execute("ANALYZE")
        conn.commit()
        print(f"Готово: {n:,} предложений, {len(categories):,} категорий; "
              f"время {time.monotonic()-started:.1f} с", flush=True)
    except Exception:
        conn.close()
        if staging.exists():
            staging.unlink()
        raise
    else:
        conn.close()
        staging.replace(target)
        print(f"Каталог: {target} ({target.stat().st_size/1024**2:.1f} МБ)")


def stats(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        rows = conn.execute("""
            SELECT count(*),sum(available),sum(price=0),
              count(distinct group_id),count(distinct name)
            FROM offers
        """).fetchone()
        cats = conn.execute("SELECT count(*) FROM categories").fetchone()[0]
    print(f"Предложений: {rows[0]:,}; available=true: {rows[1]:,}; "
          f"цена=0: {rows[2]:,}; групп: {rows[3]:,}; "
          f"названий: {rows[4]:,}; категорий: {cats:,}")


def search(path: Path, query: str, top_k: int = 8) -> None:
    # Безопасный синтаксис FTS: обычные слова, а не произвольные FTS5-операторы.
    tokens = re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE)
    if not tokens:
        print("Введите поисковый запрос")
        return
    match = " OR ".join('"' + token.replace('"', '') + '"*' for token in tokens[:10])
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        candidates = conn.execute("""
            SELECT o.offer_id,o.group_id,o.name,o.category_name,o.url,
                   o.price,o.available, f.rank
            FROM offers_fts AS f JOIN offers AS o ON o.rowid=f.rowid
            WHERE offers_fts MATCH ?
            ORDER BY f.rank ASC
            LIMIT 300
        """, (match,)).fetchall()
    grouped: list[sqlite3.Row] = []
    seen: set[str] = set()
    # Отдаём предпочтение доступным предложениям, не скрывая недоступные совсем.
    for row in sorted(candidates, key=lambda r: (not r["available"], r["rank"])):
        key = row["group_id"] or row["offer_id"]
        if key in seen:
            continue
        seen.add(key)
        grouped.append(row)
        if len(grouped) >= top_k:
            break
    for i, item in enumerate(grouped, 1):
        print(f"{i}. {item['name']}\n   {item['category_name']} | "
              f"available={bool(item['available'])} | "
              f"цена={item['price']}\n   {item['url']}")
    if not grouped:
        print("Совпадения FTS не найдены; потребуется нечёткий / семантический поиск.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Импорт и проверка каталога Softline")
    parser.add_argument("action", choices=("build", "stats", "search"))
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    if args.action == "build":
        if args.source is None:
            parser.error("Для build необходим --source PATH")
        build(args.source, args.db)
    elif args.action == "stats":
        stats(args.db)
    else:
        search(args.db, args.query, args.top)


if __name__ == "__main__":
    main()
