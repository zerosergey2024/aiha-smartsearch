"""Three fixed intent cases for apples-to-apples evaluation of Phi-4 and DeepSeek.

IMPORTANT: The same FTS5+E5 candidates are sent to both LLMs.  The intent
interpretation is fixed so this benchmark only measures reranking quality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from intent import IntentResult
from quality_benchmark import CASES
from quality_reranker import rerank_quality, choose_for_display
from semantic_index import DEFAULT_INDEX, load_encoder, load_index
from semantic_pilot import discover_hybrid
from search import DEFAULT_DB

DEFAULT_CASES = ('Управление задачами', 'CRM без слова в запросе', 'Документооборот')


def evaluate(db: Path, index: Path, *, names: tuple[str, ...]=DEFAULT_CASES,
             provider: str='ollama', model: str|None=None, pool: int=6,
             encoder=None, index_data=None, grader=None) -> dict:
    selected = [c for c in CASES if c.name in names]
    if len(selected) != len(set(names)):
        missing = sorted(set(names) - {x.name for x in selected})
        raise ValueError('Неизвестные сценарии: ' + ', '.join(missing))
    index_data = index_data if index_data is not None else load_index(index, db)
    encoder = encoder if encoder is not None else load_encoder(index_data['manifest']['model'])
    reports = []
    for case in selected:
        start = perf_counter()
        intent = IntentResult(original_query=case.name, segment='business',
                              intent_summary=case.name, category=case.category,
                              product_type=case.product_type, brand='',
                              constraints=list(case.constraints), search_queries=list(case.queries))
        discovery = discover_hybrid(intent, db=db, index=index, top=pool,
                                    encoder=encoder, index_data=index_data)
        decision = rerank_quality(intent, discovery, db=db, provider=provider,
                                  model=model, max_candidates=pool, grader=grader)
        def view(rows):
            return [{'id':x['offer_id'], 'title':x['name'],
                     'functional_fit':x.get('functional_fit'),
                     'role':x.get('llm_role'),
                     'evidence_quote':x.get('evidence_quote',''),
                     'evidence_verified':x.get('evidence_verified'),
                     'commercial_checks':x.get('commercial_checks',{}),
                     'why':x.get('llm_reason',''),
                     'review_reason':x.get('review_reason','')}
                    for x in rows]
        reports.append({'case':case.name,
                        'baseline':view(discovery['candidates']),
                        'model_primary':view(decision.get('primary',[])),
                        'model_related':view(decision.get('related',[])),
                        'model_rejected':view(decision.get('rejected',[])),
                        'manual_review':view(decision.get('manual_review',[])),
                        'display':view(choose_for_display(decision)),
                        'fallback':decision['fallback'],
                        'complete':decision.get('complete',False),
                        'coverage':decision.get('coverage',0),
                        'warning':decision.get('reason',''),
                        'usage':decision.get('usage',{}),
                        'total_seconds':round(perf_counter()-start,2)})
    return {'provider':provider, 'total_cases':len(reports), 'cases':reports,
            'note':'Это аудит ранжирования, не доказательство пригодности лицензий; требуется ручная проверка назначения.'}


def main():
    p = argparse.ArgumentParser(description='FTS5+E5 → LLM purpose-first: задачи, CRM, СЭД')
    p.add_argument('--db',type=Path,default=DEFAULT_DB)
    p.add_argument('--index',type=Path,default=DEFAULT_INDEX)
    p.add_argument('--provider',choices=['ollama','deepseek'],default='ollama')
    p.add_argument('--model')
    p.add_argument('--case',dest='cases',action='append')
    p.add_argument('--pool',type=int,default=6)
    p.add_argument('--output',type=Path,default=Path('data/e5_quality_axes.json'))
    args=p.parse_args()
    if not 2 <= args.pool <= 12:
        p.error('--pool должен быть 2–12')
    report=evaluate(args.db,args.index,names=tuple(args.cases or DEFAULT_CASES),
                    provider=args.provider,model=args.model,pool=args.pool)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
