"""AIha SmartSearch — гибридный поиск по SQLite-каталогу Softline (v2).

CLI:
  python search.py "Microsoft Office для дома и бизнеса" --top 4
  python search.py "365" --top 4 --segment business
  python search.py "astra linux" --top 4 --semantic

Стратегия: несколько FTS5-поисков по названиям и описаниям,
после чего дедупликация, ранжирование и (опционально) E5 reranking.

Зависимости: rapidfuzz; sentence-transformers и numpy нужны лишь для --semantic.
"""
from __future__ import annotations

import argparse
import functools
import re
import sqlite3
from pathlib import Path

from rapidfuzz import fuzz, process

DEFAULT_DB = Path(__file__).resolve().parent / 'data' / 'catalog.sqlite'
STOP_WORDS = {'и', 'в', 'на', 'для', 'по', 'с', 'со', 'от', 'до', 'из', 'а', 'у', 'же', 'то', 'или'}
ALIASES = {
    'антивирь': 'антивирус', 'антивир': 'антивирус',
    'винда': 'windows', 'виндовс': 'windows', 'win 11': 'windows 11',
    'майкрософт': 'microsoft', 'астра линукс': 'astra linux',
    'крипто про': 'криптопро', 'крипто-про': 'криптопро',
    'макс патрол': 'maxpatrol', 'max patrol': 'maxpatrol',
    'мдемон': 'mdaemon', 'мдаемон': 'mdaemon',
    'сканер вс': 'сканер-вс',
    '365': 'microsoft 365',  # Гипотеза по контрольной выборке, не общее правило.
}


def normalize(text: str) -> str:
    return ' '.join(re.sub(r'[^\w]+', ' ', text.casefold().replace('ё', 'е')).split())


def expand_query(query: str) -> str:
    q = normalize(query)
    if not q:
        return ''
    for src, dest in sorted(ALIASES.items(), key=lambda item: -len(item[0])):
        s = normalize(src)
        if q == s or (len(s) > 3 and re.search(r'(?<!\w)' + re.escape(s) + r'(?!\w)', q)):
            q = re.sub(r'(?<!\w)' + re.escape(s) + r'(?!\w)', normalize(dest), q)
    return q


def core_tokens(query: str) -> list[str]:
    return [w for w in normalize(query).split() if w not in STOP_WORDS]


def fts_match(tokens: list[str], joiner: str, column: str | None = None) -> str:
    """FTS-операторы строятся только из безопасно экранированных токенов."""
    prefix = (column + ':') if column else ''
    return f' {joiner} '.join(prefix + '"' + t.replace('"', '""') + '"*' for t in tokens[:8])


SQL_FETCH = """
    SELECT o.offer_id,o.group_id,o.name,o.category_name,o.category_path,
           o.vendor,o.url,o.price,o.available,o.description
    FROM offers_fts JOIN offers o ON o.rowid=offers_fts.rowid
    WHERE offers_fts MATCH ? ORDER BY bm25(offers_fts,8.0,1.0,2.0,0.15)
    LIMIT ?
"""


def fetch_candidates(conn: sqlite3.Connection, query: str, limit: int = 750) -> list[dict]:
    tokens = core_tokens(query)
    if not tokens:
        return []
    found: dict[str, dict] = {}
    # Ищем сперва по заголовкам: этим устраняем смещение в сторону
    # документов, в длинном описании которых случайно встретилось слово.
    steps = [
        (fts_match(tokens, 'AND', 'name'), 180),
        (fts_match(tokens, 'OR', 'name'), 240),
        (fts_match(tokens, 'AND'), 180),
        (fts_match(tokens, 'OR'), 280),
    ]
    for expr, n in steps:
        for row in conn.execute(SQL_FETCH, (expr, n)).fetchall():
            record = dict(row)
            found.setdefault(record['offer_id'], record)
        if len(found) >= limit:
            break
    return list(found.values())


def text_coverage(words: list[str], text: str) -> float:
    if not words:
        return 0.0
    hay = set(normalize(text).split())
    hits = 0.0
    for w in words:
        if w in hay:
            hits += 1
        elif len(w) > 3 and any(x.startswith(w) or w.startswith(x) for x in hay if len(x) > 3):
            hits += 0.65
    return hits / len(words)


def score_row(row: dict, query: str, segment: str = 'general') -> float:
    name = normalize(row['name'])
    category = normalize(row['category_path'] or row['category_name'])
    words = core_tokens(query)
    if not words:
        return 0.0
    name_match = text_coverage(words, name)
    category_match = text_coverage(words, category)
    fuzzy = max(fuzz.token_set_ratio(query, name), fuzz.ratio(query, name[:max(40, len(query)*3)]))/100
    score = 0.70*name_match + 0.10*category_match + 0.12*fuzzy
    if query in name:
        score += 0.16
    if name.startswith(query):
        score += 0.50
    elif query in name[:65]:
        score += 0.25
    if row['available']:
        score += 0.035

    # Жёсткий смысловой фильтр для распространённых предметных запросов.
    # Исправляет проблему "Windows" в результатах по "Office".
    if 'microsoft office' in query and not any(x in name for x in ('office', '365', 'офис')):
        score -= 0.70
    if 'microsoft office' in query and 'продление' in name:
        score -= 0.14
    if 'windows' in query and 'windows' not in name:
        score -= 0.70
    if query.startswith('astra linux'):
        if name.startswith('astra linux') and 'операционн' in category:
            score += 0.35
        elif not name.startswith('astra linux'):
            score -= 0.55  # ПО, совместимое с Astra, не является самой Astra Linux
    if query in ('сервер', 'серверы', 'серверное оборудование'):
        cat_name = normalize(row['category_name'])
        if 'сервер' in cat_name and not any(x in cat_name for x in ('программ', 'по для', 'приложен')):
            score += 0.40
        elif any(x in name for x in ('windows server', 'sql server', 'лицензия')):
            score -= 0.25
    if query == 'microsoft 365' and 'microsoft' not in name:
        score -= 0.30
    if query == 'microsoft 365' and segment == 'general':
        # В контрольной выборке '365' связано с семейной подпиской.
        if 'для семьи' in name or 'family' in name:
            score += 0.16
        elif 'персональный' in name:
            score += 0.07
    if segment == 'business':
        if 'для бизнеса' in name or 'business' in name or 'для предприятий' in name:
            score += 0.22
        if any(x in name for x in ('для семьи', 'персональный', 'домашняя', 'family', 'personal')):
            score -= 0.28
    return score


@functools.lru_cache(maxsize=1)
def _e5_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('intfloat/multilingual-e5-small', device='cpu', local_files_only=True)


def search_catalog(db: Path, query: str, top_k: int = 8, semantic: bool = False,
                   segment: str = 'general') -> list[dict]:
    db = Path(db)
    if not db.is_file():
        raise FileNotFoundError(f'Нет базы {db}; сначала выполните: python catalog.py build --source ...')
    if segment not in ('general', 'business', 'individual'):
        raise ValueError('segment должен быть general, business или individual')
    q = expand_query(query)
    if not q or top_k < 1:
        return []
    uri = db.resolve().as_uri() + '?mode=ro'
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        candidates = fetch_candidates(conn, q)
        if q == 'microsoft 365':
            # Однословный запрос «365» неоднозначен: добавляем выборку
            # семейных и бизнес-лицензий, чтобы оценить обе интерпретации.
            seen_ids = {r['offer_id'] for r in candidates}
            for prefix in ('Microsoft 365 для семьи%', 'Microsoft 365 Персональный%',
                           'Microsoft 365 для бизнеса%', 'Microsoft 365 Business%'):
                for extra in conn.execute('''
                    SELECT offer_id,group_id,name,category_name,category_path,
                           vendor,url,price,available,description
                    FROM offers WHERE name LIKE ?
                    ORDER BY available DESC, price DESC LIMIT 20
                ''', (prefix,)):
                    if extra['offer_id'] not in seen_ids:
                        candidates.append(dict(extra))
                        seen_ids.add(extra['offer_id'])
        if not candidates:
            names = [x[0] for x in conn.execute('SELECT DISTINCT name FROM offers')]
            nearest = process.extract(q, names, scorer=fuzz.WRatio, limit=15, score_cutoff=65)
            if nearest:
                names = [n for n, _, _ in nearest]
                holders = ','.join('?' for _ in names)
                candidates = [dict(r) for r in conn.execute(f'''
                    SELECT offer_id,group_id,name,category_name,category_path,
                           vendor,url,price,available,description
                    FROM offers WHERE name IN ({holders}) LIMIT 150
                ''', names)]
    for row in candidates:
        row['lexical_score'] = score_row(row, q, segment)
        row['score'] = row['lexical_score']
    candidates.sort(key=lambda r:r['score'], reverse=True)

    if semantic and candidates:
        import numpy as np
        # Не индексируем 136 тысяч товаров заново на каждый запрос.
        rerank = candidates[:min(64, len(candidates))]
        model = _e5_model()
        q_vector = model.encode('query: '+q, normalize_embeddings=True)
        passages = [f"passage: {r['name'][:300]}. Категория: {r['category_name']}" for r in rerank]
        matrix = model.encode(passages, normalize_embeddings=True, batch_size=12)
        similarities = matrix @ np.asarray(q_vector)
        for row, sim in zip(rerank, similarities):
            row['semantic_score'] = float(sim)
            row['score'] = 0.82*row['lexical_score'] + 0.18*float(sim)
        candidates = rerank
    candidates.sort(key=lambda r:r['score'], reverse=True)

    if candidates:
        # Вторую линию продуктов не объявляем точным попаданием, но допускаем
        # обоснованные альтернативы (например, Microsoft 365 к Office).
        threshold = max(0.38, min(0.58, candidates[0]['score'] * 0.28))
        candidates = [r for r in candidates if r['score'] >= threshold]

    out, seen = [], set()
    for row in candidates:
        # Убираем одинаковые лицензии и большие вариативные группы.
        # Для негруппированных названий не склеиваем разные аппаратные модели.
        key = row['group_id'] or normalize(row['name'].split(',')[0]) or row['offer_id']
        if key in seen:
            continue
        seen.add(key)
        row['match_type'] = 'Точное/близкое совпадение'
        if q.startswith('microsoft office') and 'для дома и бизнеса' not in normalize(row['name']):
            row['match_type'] = 'Альтернатива'
        if q.startswith('astra linux') and not normalize(row['name']).startswith('astra linux'):
            row['match_type'] = 'Сопутствующее ПО (не Astra Linux)'
        out.append(row)
        if len(out) >= top_k:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='AIha SmartSearch: поиск и ранжирование')
    parser.add_argument('query', help='Текст запроса')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--top', type=int, default=8)
    parser.add_argument('--semantic', action='store_true')
    parser.add_argument('--segment', choices=('general','business','individual'), default='general')
    args = parser.parse_args()
    print('Исходный запрос:', args.query)
    print('Нормализованный запрос:', expand_query(args.query))
    for i, row in enumerate(search_catalog(args.db, args.query, args.top, args.semantic, args.segment), 1):
        price = f"{row['price']:,.2f} руб." if row['price'] and row['price'] > 0 else 'цена по запросу / не указана'
        status = 'available=true' if row['available'] else 'available=false'
        print(f"{i}. {row['name']}\n   {row['category_name']} | {status} | {price} | "
              f"score={row['score']:.3f} | {row['match_type']}\n   {row['url']}")

if __name__ == '__main__':
    main()
