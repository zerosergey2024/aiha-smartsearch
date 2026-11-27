"""Compare current FTS5 with standalone E5 retrieval on 9 deterministic intents.

Not a statistical evaluation of arbitrary-language LLM accuracy. The labels
are provisional regex proxies; manual relevance judging remains necessary.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from time import perf_counter

from consultant import compile_consultation
from intent import IntentResult
from quality_benchmark import CASES
from search import DEFAULT_DB
from semantic_index import DEFAULT_INDEX, load_index, load_encoder
from semantic_pilot import discover_semantic, discover_hybrid


def evaluate(db: Path = DEFAULT_DB, index: Path = DEFAULT_INDEX, *, mode='hybrid') -> dict:
    state = load_index(index, db)
    encoder = load_encoder(state['manifest']['model'])
    rows = []
    for case in CASES:
        intent = IntentResult(
            original_query=case.name, segment='business', intent_summary=case.name,
            category=case.category, product_type=case.product_type, brand='',
            constraints=list(case.constraints), search_queries=list(case.queries),
        )
        t0 = perf_counter()
        discover = discover_hybrid if mode == 'hybrid' else discover_semantic
        got = discover(intent, db=db, index=index, top=10, encoder=encoder, index_data=state)
        compiled = compile_consultation(got, db=db)
        items = compiled['main_results'][:4]
        title = sum(bool(re.search(case.title_pattern, x['name'], re.I)) for x in items)
        category = sum(bool(re.search(case.category_pattern, x['category'], re.I)) for x in items)
        rows.append({
            'case': case.name, 'found': len(items),
            'title_precision_at_4': round(title/4, 3),
            'category_precision_at_4': round(category/4, 3),
            'seconds': round(perf_counter()-t0, 3),
            'titles': [x['name'][:120] for x in items],
            'categories': [x['category'] for x in items],
        })
    return {
        'mode': mode, 'total_cases': len(rows),
        'mean_title_precision_at_4': round(mean(x['title_precision_at_4'] for x in rows), 3),
        'mean_category_precision_at_4': round(mean(x['category_precision_at_4'] for x in rows), 3),
        'cases_with_4': sum(x['found'] >=4 for x in rows),
        'cases': rows,
        'notes': 'Формальные критерии названий/категорий; не подтверждают реальную пригодность и работу LLM.',
    }


def main():
    p = argparse.ArgumentParser(description='Сравнение девяти задач: E5 и FTS5')
    p.add_argument('--db', type=Path, default=DEFAULT_DB)
    p.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    p.add_argument('--mode', choices=['hybrid','semantic'], default='hybrid')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = evaluate(args.db, args.index, mode=args.mode)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
