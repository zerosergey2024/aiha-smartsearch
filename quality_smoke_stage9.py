"""One-command smoke test of the actual integrated buyer search pipeline.

Uses the exact same quality_runtime.run_quality_turn as the Streamlit 8503 app.
No API keys are logged. A clean FTS5+E5 fallback is available with --provider none.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from quality_runtime import legacy_result_as_quality, run_quality_turn, total_token_usage
from search import DEFAULT_DB
from semantic_index import DEFAULT_INDEX, load_encoder, load_index

SCENARIOS = {
    'Управление задачами': (
        'Нужна программа для распределения задач между сотрудниками, '
        'контроля сроков и статусов выполнения. Руководитель должен видеть, '
        'кто за что отвечает и какие задачи просрочены.'),
    'CRM': (
        'У нас 8 менеджеров. Заявки клиентов теряются в почте и Excel. '
        'Нужно видеть, кто работает с клиентом, историю переписки и этапы продаж. '
        'Нужен доступ через браузер, без установки на компьютеры.'),
    'Документооборот': (
        'Нужна система для электронного согласования договоров, контроля '
        'маршрутов подписания и хранения служебных документов.'),
}


def run_checks(*, names: list[str], provider: str, mode: str,
               db: Path, index: Path, top: int = 6) -> dict:
    if not db.is_file():
        raise FileNotFoundError(f'Нет SQLite-каталога: {db}')
    encoder = idx = None
    if index.is_file():
        try:
            idx = load_index(index, db)
            encoder = load_encoder(idx['manifest']['model'])
        except (ValueError, RuntimeError, FileNotFoundError, OSError):
            # Runtime will transparently report why it used lexical fallback.
            encoder = idx = None
    reports=[]
    for name in names:
        query = SCENARIOS[name]
        if provider == 'none':
            res = legacy_result_as_quality(query, segment='business', db=db,
                                           index=index, encoder=encoder, index_data=idx)
        else:
            res = run_quality_turn(query, provider=provider, segment='business',
                                   search_mode=mode, db=db, index=index,
                                   top=top, encoder=encoder, index_data=idx)
        comparison = res.get('consultation', {})
        q = res.get('quality', {})
        reports.append({
            'case':name, 'user_query': query,
            'understood':res.get('intent', {}).get('intent_summary',''),
            'constraints':res.get('intent', {}).get('constraints', []),
            'retrieval_mode':q.get('retrieval_mode'),
            'rerank_fallback':q.get('rerank_fallback'),
            'reason':q.get('reason'),
            'excluded_by_purpose_gate':q.get('purpose_gate_excluded',0),
            'candidate_pool':q.get('source_candidate_count'),
            'main': [{'offer_id':p.get('offer_id'), 'name':p.get('name'),
                      'source':p.get('source'), 'url':p.get('url')}
                     for p in comparison.get('main_results', [])],
            'recommendation':comparison.get('recommendation',''),
            'addons':[{'offer_id':p.get('offer_id'), 'name':p.get('name')}
                      for p in comparison.get('related', [])],
            'tokens': total_token_usage(res),
            'elapsed_seconds':res.get('elapsed_seconds'),
        })
    return {'version':'stage9', 'provider':provider, 'mode':mode,
            'cases':reports, 'index_available':index.is_file(),
            'note':'Выборка для функционального тестирования, а не измерение общей точности каталога.'}


def main():
    p=argparse.ArgumentParser(description='Полная проверка AIha SmartSearch Stage 9')
    p.add_argument('--provider', choices=['ollama','deepseek','none'],default='none')
    p.add_argument('--mode', choices=['quality','hybrid'],default='quality')
    p.add_argument('--case',choices=[*SCENARIOS,'все'],default='Управление задачами')
    p.add_argument('--db',type=Path,default=DEFAULT_DB)
    p.add_argument('--index',type=Path,default=DEFAULT_INDEX)
    p.add_argument('--top',type=int,default=6)
    p.add_argument('--output',type=Path,default=Path('data/stage9_smoke.json'))
    args=p.parse_args()
    names=list(SCENARIOS) if args.case=='все' else [args.case]
    result=run_checks(names=names,provider=args.provider,mode=args.mode,
                      db=args.db,index=args.index,top=args.top)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
