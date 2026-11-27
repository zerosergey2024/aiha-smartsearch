"""Integration regression without needing Ollama or DeepSeek network calls."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from intent import IntentResult
from quality_runtime import run_quality_turn, total_token_usage
from quality_quota import reserve_paid_calls
from quota import reserve_llm_call


def intent_stub():
    return IntentResult(original_query='Хочу программу для задач', segment='business',
                        intent_summary='Управление задачами команды',
                        category='Программное обеспечение для управления проектами',
                        product_type='Программа управления задачами', brand='',
                        constraints=[], search_queries=['управление задачами'])


def discovery_stub():
    return {'intent': intent_stub().to_dict(), 'candidates': [
        {'offer_id':'a', 'name':'Задачи основное ПО', 'category':'ПО', 'url':'https://store.softline.ru/a', 'checks':{}},
        {'offer_id':'b', 'name':'Календарь расширение', 'category':'ПО', 'url':'https://store.softline.ru/b', 'checks':{}},
        {'offer_id':'c', 'name':'Ещё основное ПО', 'category':'ПО', 'url':'https://store.softline.ru/c', 'checks':{}},
        {'offer_id':'d', 'name':'Учебный курс', 'category':'ПО', 'url':'https://store.softline.ru/d', 'checks':{}},
    ], 'categories_examined':[], 'query_attempts':[]}


def compiled(discovery, **kwargs):
    # Mirror selection in the UI and prove related cannot be promoted.
    candidates = discovery.get('candidates', [])
    return {'main_results': candidates, 'comparison': candidates[:3],
            'recommendation': 'Первый товар', 'clarification_question': '',
            'recommended_product_url': candidates[0]['url'] if candidates else '',
            'related': []}


def run_with_patches(tmp_path, *, search_mode='quality', decision=None, index_exists=True):
    db = tmp_path / 'catalog.sqlite'
    db.write_bytes(b'fake db (mocked downstream)')
    index = tmp_path / 'e5_families.npz'
    if index_exists:
        index.write_bytes(b'fake index (mocked downstream)')
    intent = intent_stub()
    discovery = discovery_stub()
    result = decision or {'fallback':False, 'complete':True, 'coverage':1.0,
                          'usage':{'prompt_tokens':12,'completion_tokens':8,'total_tokens':20},
                          'primary':[discovery['candidates'][2], discovery['candidates'][0]],
                          'related':[discovery['candidates'][1]], 'rejected':[discovery['candidates'][3]],
                          'manual_review':[], 'reason':'Все оценены'}
    with (patch('quality_runtime.interpret_buyer', return_value=intent) as parser,
          patch('quality_runtime.discover_hybrid', return_value=discovery) as hybrid,
          patch('quality_runtime.discover_candidates', return_value=discovery) as lexical,
          patch('quality_runtime.rerank_quality', return_value=result) as rerank,
          patch('quality_runtime.compile_consultation', side_effect=compiled) as compiler,
          patch('quality_runtime.suggest_addons', return_value=[]) as addons):
        output = run_quality_turn('Хочу программу для задач', provider='ollama',
                                  search_mode=search_mode, db=db, index=index)
        return output, parser.call_args, hybrid.call_count, lexical.call_count, rerank.call_count


def test_accepted_llm_excludes_adjacent_and_rejected(tmp_path):
    output, _, hybrid, lexical, rerank = run_with_patches(tmp_path)
    ids = [row['offer_id'] for row in output['consultation']['main_results']]
    assert ids == ['c', 'a']
    assert output['quality']['coverage'] == 1.0
    assert output['quality']['rerank_fallback'] is False
    assert hybrid == 1 and lexical == 0 and rerank == 1


def test_incomplete_rerank_preserves_original_baseline(tmp_path):
    d = discovery_stub()
    failure = {'fallback':True,'complete':False,'coverage':.25,'usage':{},
               'baseline':d['candidates'],'primary':[d['candidates'][2]],
               'related':[], 'rejected':[], 'manual_review':[d['candidates'][0]],
               'reason':'Оценки неполны'}
    output, _, _, _, _ = run_with_patches(tmp_path, decision=failure)
    ids = [row['offer_id'] for row in output['consultation']['main_results']]
    assert ids == ['a','b','c','d']
    assert output['quality']['rerank_fallback'] is True
    assert output['quality']['manual_review_count'] == 1


def test_hybrid_skips_extra_llm(tmp_path):
    output, _, hybrid, lexical, rerank = run_with_patches(tmp_path, search_mode='hybrid')
    assert [row['offer_id'] for row in output['consultation']['main_results']] == ['a','b','c','d']
    assert hybrid == 1 and lexical == 0 and rerank == 0


def test_missing_index_produces_honest_lexical_mode(tmp_path):
    output, _, hybrid, lexical, rerank = run_with_patches(tmp_path, search_mode='hybrid', index_exists=False)
    assert 'отсутствует' in output['quality']['retrieval_mode']
    assert hybrid == 0 and lexical == 1 and rerank == 0


def test_query_limit_and_mode_validated(tmp_path):
    with pytest.raises(ValueError):
        run_quality_turn('', db=tmp_path / 'catalog.sqlite')
    with pytest.raises(ValueError):
        run_quality_turn('test', search_mode='impossible')


def test_sum_intent_and_rerank_tokens():
    result = {'intent':{'usage':{'prompt_tokens':100, 'completion_tokens':30,'total_tokens':130}},
              'quality':{'usage':{'prompt_tokens':500,'completion_tokens':90,'total_tokens':590}}}
    assert total_token_usage(result) == {'prompt_tokens':600,'completion_tokens':120,'total_tokens':720}


def test_quota_two_calls_atomic_and_shared_with_legacy(tmp_path):
    path = tmp_path / 'q.sqlite'
    assert reserve_paid_calls(2,limit=4,path=path,day='2026-11-27') is True
    assert reserve_llm_call(limit=4,path=path,day='2026-11-27') is True
    assert reserve_paid_calls(2,limit=4,path=path,day='2026-11-27') is False
    assert reserve_llm_call(limit=4,path=path,day='2026-11-27') is True
    assert reserve_llm_call(limit=4,path=path,day='2026-11-27') is False


def test_quota_invalid_count(tmp_path):
    with pytest.raises(ValueError):
        reserve_paid_calls(0,path=tmp_path / 'q.sqlite')


def test_complete_rejection_does_not_promote_baseline_products(tmp_path):
    d = discovery_stub()
    rejected = {'fallback': False, 'complete': True, 'coverage': 1.0,
                'usage': {}, 'baseline': d['candidates'], 'primary': [],
                'related': [d['candidates'][1]],
                'rejected': [d['candidates'][0], d['candidates'][2], d['candidates'][3]],
                'manual_review': [], 'reason': 'Нет основных товаров'}
    output, _, _, _, _ = run_with_patches(tmp_path, decision=rejected)
    assert output['consultation']['main_results'] == []
    assert output['quality']['rerank_fallback'] is False
