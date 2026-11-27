"""Standalone CPU E5 family index for AIha SmartSearch (pilot, no public-app changes).

Build: python semantic_index.py build --db data/catalog.sqlite --index data/e5_families.npz
Inspect: python semantic_index.py stats --index data/e5_families.npz --db data/catalog.sqlite

E5 convention is respected: 'passage: ...' for catalog records, 'query: ...'
for search strings.  Model is local-only; no catalog data is sent anywhere.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from search import DEFAULT_DB

DEFAULT_INDEX = Path(__file__).parent / 'data' / 'e5_families.npz'
MODEL_NAME = 'intfloat/multilingual-e5-small'
VERSION = 1


def load_encoder(model_name: str = MODEL_NAME):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError('Установите локально: python -m pip install sentence-transformers') from exc
    try:
        return SentenceTransformer(model_name, device='cpu', local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f'Модель {model_name} не найдена в локальном кеше. '
            'Проверьте установленную E5-small; автоматическая загрузка отключена.'
        ) from exc


def family_key(offer_id: str, group_id: str | None) -> str:
    return 'g:' + str(group_id) if group_id else 'o:' + str(offer_id)


def source_signature(db: Path) -> dict:
    st = db.stat()
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def _ancillary(name: str) -> bool:
    return bool(re.search(
        r'\b(?:курс|курсы|обучение|тренинг|вебинар|адаптер|коннектор|'
        r'техподдержка|сертификат техподдержки|продление|renewal|'
        r'поддержка(?:\s+лицензии)?|upgrade|update|add[- ]?on)\b', name, re.I))


def collect_families(db: Path) -> list[dict]:
    """One or several representative titles per YML product family.

    This is based on actual group_id, not a fragile product-name heuristic.
    Ungrouped offers are separate families. Licensing variants remain in SQLite.
    """
    fam: dict[str, dict] = {}
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        for offer_id, group_id, name, category, vendor, available in conn.execute('''
            SELECT offer_id, group_id, name, category_name, vendor, available FROM offers
            ORDER BY group_id, available DESC, offer_id
        '''):
            key = family_key(str(offer_id), group_id)
            if key not in fam:
                fam[key] = {
                    'key': key, 'category': category, 'vendor': vendor,
                    'titles': [], 'reference_offer': str(offer_id),
                    'nonancillary_count': 0,
                }
            obj = fam[key]
            if not _ancillary(name):
                obj['nonancillary_count'] += 1
                if len(obj['titles']) < 2 and name[:120] not in {x[:120] for x in obj['titles']}:
                    obj['titles'].append(name[:170])
            elif not obj['titles']:
                obj['titles'].append(name[:170])
            if obj['reference_offer'] == str(offer_id):
                continue
            if available and obj['nonancillary_count'] == 1:
                obj['reference_offer'] = str(offer_id)
    return list(fam.values())


def passage_text(row: dict) -> str:
    titles = row['titles'][:2]
    return f"passage: Товар: {'; '.join(titles)}. Категория: {row['category']}. Производитель: {row['vendor']}."


def _encode(model: Any, texts: list[str], batch_size: int) -> np.ndarray:
    chunks = []
    start = time.monotonic()
    for i in range(0, len(texts), batch_size):
        data = model.encode(texts[i:i+batch_size], normalize_embeddings=True,
                            batch_size=min(16, batch_size), show_progress_bar=False)
        array = np.asarray(data, dtype=np.float32)
        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError('Модель вернула некорректные векторы')
        chunks.append(array)
        if (i // batch_size + 1) % max(1, (500 // batch_size)) == 0:
            print(f'E5: {min(len(texts), i + batch_size):,} / {len(texts):,}; '
                  f'прошло {time.monotonic()-start:.0f} c', flush=True)
    if not chunks:
        raise ValueError('В каталоге нет записей для индекса')
    return np.concatenate(chunks, axis=0)


def build_index(db: Path = DEFAULT_DB, index: Path = DEFAULT_INDEX,
                *, model: Any = None, model_name: str = MODEL_NAME,
                batch_size: int = 32, limit: int | None = None) -> dict:
    db, index = Path(db), Path(index)
    if not db.is_file():
        raise FileNotFoundError(db)
    if batch_size < 1:
        raise ValueError('batch_size должен быть >=1')
    rows = collect_families(db)
    print(f'Каталог: {len(rows):,} товарных семейств', flush=True)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit должен быть >=1')
        rows = rows[:limit]
    categories = sorted(set(r['category'] for r in rows))
    model = model or load_encoder(model_name)
    vectors = _encode(model, [passage_text(r) for r in rows], batch_size)
    category_vectors = _encode(model, [f'passage: Товарная категория: {c}.' for c in categories],
                               batch_size)
    if vectors.shape[1] != category_vectors.shape[1]:
        raise ValueError('Несовместимая размерность эмбеддингов')
    manifest = {
        'version': VERSION, 'model': model_name, 'db_signature': source_signature(db),
        'family_count': len(rows), 'category_count': len(categories),
        'dimension': int(vectors.shape[1]), 'partial_index': limit is not None,
    }
    index.parent.mkdir(parents=True, exist_ok=True)
    temporary = index.with_suffix('.tmp.npz')
    np.savez_compressed(
        temporary, vectors=vectors, category_vectors=category_vectors,
        rows_json=np.array(json.dumps(rows, ensure_ascii=False)),
        categories_json=np.array(json.dumps(categories, ensure_ascii=False)),
        manifest_json=np.array(json.dumps(manifest, ensure_ascii=False)),
    )
    temporary.replace(index)
    manifest['index_mb'] = round(index.stat().st_size/1024**2, 2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def load_index(index: Path = DEFAULT_INDEX, db: Path | None = DEFAULT_DB,
               *, require_complete: bool = True) -> dict:
    index = Path(index)
    if not index.is_file():
        raise FileNotFoundError('Индекс E5 ещё не создан. Запустите semantic_index.py build')
    with np.load(index, allow_pickle=False) as data:
        manifest = json.loads(data['manifest_json'].item())
        rows = json.loads(data['rows_json'].item())
        categories = json.loads(data['categories_json'].item())
        vectors = np.asarray(data['vectors'], dtype=np.float32)
        category_vectors = np.asarray(data['category_vectors'], dtype=np.float32)
    if manifest.get('version') != VERSION:
        raise ValueError('Версия индекса не поддерживается, пересоздайте индекс')
    if require_complete and manifest.get('partial_index'):
        raise ValueError('Демонстрационный частичный индекс нельзя использовать для оценки качества')
    if len(rows) != len(vectors) or len(categories) != len(category_vectors):
        raise ValueError('Нарушена целостность индекса')
    if vectors.shape[1] != category_vectors.shape[1]:
        raise ValueError('Несовместимая размерность в индексе')
    if db is not None and source_signature(Path(db)) != manifest.get('db_signature'):
        raise ValueError('Каталог изменился после построения индекса E5. Пересоздайте индекс')
    return {
        'manifest': manifest, 'rows': rows, 'categories': categories,
        'vectors': vectors, 'category_vectors': category_vectors,
    }


def main():
    p = argparse.ArgumentParser(description='E5: автономный индекс товарных семейств')
    p.add_argument('action', choices=['build', 'stats'])
    p.add_argument('--db', type=Path, default=DEFAULT_DB)
    p.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()
    if args.action == 'build':
        build_index(args.db, args.index, batch_size=args.batch_size)
    else:
        print(json.dumps(load_index(args.index, args.db)['manifest'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
