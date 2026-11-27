"""Short, transparent Phi-4 Mini relevance experiment on selected known intents.

This is not a ground-truth accuracy measure: Phi's labels are model opinions
that must be manually reviewed against the catalog and buyer needs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from intent import IntentResult
from quality_benchmark import CASES
from semantic_index import DEFAULT_INDEX, load_encoder, load_index
from semantic_pilot import discover_hybrid
from llm_rerank_pilot import MODEL, rerank_discovery
from search import DEFAULT_DB

DEFAULT_CASES = ('Документооборот', 'Офисный пакет', 'Управление задачами')


def evaluate(db: Path, index: Path, *, names: tuple[str, ...], model: str=MODEL) -> dict:
    found = [c for c in CASES if c.name in names]
    if len(found) != len(set(names)):
        missing = sorted(set(names) - {x.name for x in found})
        raise ValueError(f'Нет сценариев: {missing}')
    idx = load_index(index, db)
    encoder = load_encoder(idx['manifest']['model'])
    cases = []
    for case in found:
        intent = IntentResult(original_query=case.name, segment='business',
                              intent_summary=case.name, category=case.category,
                              product_type=case.product_type, brand='',
                              constraints=list(case.constraints), search_queries=list(case.queries))
        started = perf_counter()
        discovery = discover_hybrid(intent, db=db, index=index, top=12,
                                    encoder=encoder, index_data=idx)
        scored = rerank_discovery(intent, discovery, db=db, model=model)
        def view(items):
            return [{'id': x['offer_id'], 'title': x['name'],
                     'fit': x['llm_fit'], 'why': x['llm_reason']} for x in items]
        cases.append({
            'case': case.name,
            'candidate_pool': scored['initial_count'],
            'assessed_count': scored['assessed_count'],
            'coverage': scored['coverage'],
            'complete': scored['complete'],
            'missing_ids': scored['missing_ids'],
            'warning': scored['warning'],
            'primary': view(scored['primary']),
            'related': view(scored['related']),
            'rejected': view(scored['rejected']),
            'unassessed': view(scored['unassessed']),
            'usage': scored['usage'],
            'total_seconds': round(perf_counter()-started, 2),
        })
    return {
        'mode': 'FTS5+E5 → Phi-4 Mini rerank',
        'case_count': len(cases),
        'cases': cases,
        'note': ('Оценки Phi-4 Mini не являются эталонной разметкой и не доказывают '
                 'совместимость, лицензирование и функциональность. Первичный поиск '
                 'выполняется по заранее сформированным эталонным намерениям, без LLM-интерпретации.'),
    }


def main():
    p = argparse.ArgumentParser(description='Проверить Phi-4 Mini rerank на трёх проблемных категориях')
    p.add_argument('--db', type=Path, default=DEFAULT_DB)
    p.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    p.add_argument('--case', action='append', dest='cases')
    p.add_argument('--model', default=MODEL)
    p.add_argument('--output', type=Path, default=Path('data/e5_quality_phi4_rerank.json'))
    args = p.parse_args()
    result = evaluate(args.db, args.index, names=tuple(args.cases or DEFAULT_CASES), model=args.model)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
