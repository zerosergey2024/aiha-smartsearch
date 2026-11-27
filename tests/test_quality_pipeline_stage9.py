"""Stage 9: single verified retrieval/fallback pipeline with real Softline SKUs."""
from pathlib import Path
from unittest.mock import patch

import pytest
from intent import IntentResult
from quality_runtime import _fallback_intent, _gate_discovery, run_quality_turn, legacy_result_as_quality
from semantic_pilot import _focus_terms, _primary_candidate, discover_hybrid

DB = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
QUERY = ('Нужна программа для распределения задач между сотрудниками, '
         'контроля сроков и статусов выполнения. Руководитель должен видеть, '
         'кто за что отвечает и какие задачи просрочены.')


def stage8_intent():
    return IntentResult(
        original_query=QUERY, segment='business',
        intent_summary='Нужна программа управления проектами B2B',
        category='программное обеспечение управления проектами',
        product_type='Управление проектами', brand='',
        constraints=['разделение задач', 'контроль сроков', 'статусы выполнения'],
        search_queries=['программное обеспечение управления проектами',
                        'управление проектами для бизнеса'])


def candidate(sku, name, category, source='семантический E5'):
    return {'offer_id':str(sku), 'name':name, 'category':category,
            'source':source, 'url': 'https://store.softline.ru/example',
            'price_rub': None, 'checks': {}}


BAD_COURSE = candidate('a', 'CRMM Тариф Create Version, на 1 год',
    'Программное обеспечение для управления проектами', 'поиск по категории')
BAD_PLM = candidate('b',
    'APPIUS-PLM Управление проектно-сметной документацией (клиентская лицензия), на 5 рабочих мест',
    'Программы для машиностроения')
WEEEK = candidate('448892', 'ООО «ВИИИК» Weeek (задачи за 1 пользователя на 1 месяц), Lite',
    'Программное обеспечение для управления бизнесом', 'FTS5: назначение товара')


def test_original_need_overrides_generic_llm_category_for_tasks():
    intent=stage8_intent()
    assert 'задач' in _focus_terms(intent)
    assert not _primary_candidate(BAD_COURSE['name'], BAD_COURSE['category'], intent)
    assert not _primary_candidate(BAD_PLM['name'], BAD_PLM['category'], intent)
    assert _primary_candidate(WEEEK['name'], WEEEK['category'], intent)


def test_same_gate_on_hybrid_and_rerank_fallback():
    intent=stage8_intent()
    disc={'intent':intent.to_dict(), 'candidates':[BAD_COURSE, BAD_PLM, WEEEK],
          'categories_examined':[], 'query_attempts':[]}
    safe, n=_gate_discovery(intent,disc)
    assert n == 2
    assert [x['offer_id'] for x in safe['candidates']] == ['448892']
    assert 'candidates' in disc and len(disc['candidates']) == 3, 'Не меняем исходные данные'


@pytest.mark.skipif(not DB.exists(), reason='Нужна база Softline')
def test_rerank_fallback_does_not_resurrect_rejected_items():
    intent=stage8_intent()
    disc={'intent':intent.to_dict(), 'candidates':[BAD_COURSE, BAD_PLM, WEEEK],
          'categories_examined':[], 'query_attempts':[]}
    failed={'fallback':True,'complete':False,'coverage':.33,'usage':{},
            'baseline':disc['candidates'],'primary':[BAD_COURSE],
            'related':[], 'rejected':[], 'manual_review':[BAD_PLM],
            'reason':'Неполная оценка'}
    with (patch('quality_runtime.interpret_buyer',return_value=intent),
          patch('quality_runtime.discover_hybrid',return_value=disc),
          patch('quality_runtime.rerank_quality',return_value=failed)):
        out=run_quality_turn(QUERY,provider='ollama',search_mode='quality',
                             db=DB,index=DB,top=6)
    ids=[x['offer_id'] for x in out['consultation']['main_results']]
    assert ids == ['448892']
    assert out['quality']['rerank_fallback'] is True
    assert out['quality']['purpose_gate_excluded'] >= 2
    assert 'задач' in out['consultation']['main_results'][0]['name'].casefold()


@pytest.mark.skipif(not DB.exists(), reason='Нужна база Softline')
def test_plain_hybrid_has_identical_product_gate():
    intent=stage8_intent()
    disc={'intent':intent.to_dict(), 'candidates':[BAD_COURSE, BAD_PLM, WEEEK],
          'categories_examined':[], 'query_attempts':[]}
    with (patch('quality_runtime.interpret_buyer',return_value=intent),
          patch('quality_runtime.discover_hybrid',return_value=disc)):
        out=run_quality_turn(QUERY,provider='ollama',search_mode='hybrid',
                             db=DB,index=DB,top=6)
    assert [x['offer_id'] for x in out['consultation']['main_results']] == ['448892']


@pytest.mark.skipif(not DB.exists(), reason='Нужна база Softline')
def test_no_llm_fallback_uses_hybrid_and_same_gate():
    disc={'candidates':[BAD_COURSE, BAD_PLM, WEEEK],
          'categories_examined':[], 'query_attempts':[]}
    with (patch('quality_runtime.discover_hybrid',return_value=disc),
          patch('quality_runtime.discover_candidates',side_effect=AssertionError('do not use lexical'))):
        result=legacy_result_as_quality(QUERY,segment='business',db=DB,index=DB)
    assert result['quality']['rerank_fallback'] is True
    assert result['quality']['search_mode'] == 'hybrid'
    assert [x['offer_id'] for x in result['consultation']['main_results']] == ['448892']
    assert result['intent']['provider'] == 'fallback'


def test_single_buyer_input_in_streamlit_app():
    app=(Path(__file__).resolve().parents[1] / 'app_quality.py').read_text(encoding='utf-8')
    assert app.count('st.chat_input(') == 1
    assert 'quality_search_form' not in app
    assert 'st.text_input(' not in app


def test_fallback_does_not_claim_model_classification():
    intent=_fallback_intent(QUERY,segment='business')
    assert intent.provider == 'fallback'
    assert intent.original_query == QUERY
    assert not intent.category


def test_real_fts_can_rescue_hidden_weeeek_variant():
    if not DB.exists():
        pytest.skip('Требуется база Softline')
    from semantic_pilot import _title_focus_candidates
    rows=_title_focus_candidates(stage8_intent(),DB,top=10)
    assert any(r['offer_id']=='448892' for r in rows)
    assert all('PLM' not in r['name'] for r in rows)


def test_functional_rescue_precedes_generic_paraphrases(monkeypatch):
    import semantic_pilot
    intent=stage8_intent()
    wrong={'intent':intent.to_dict(), 'candidates':[BAD_COURSE,BAD_PLM],
           'categories_examined':[], 'query_attempts':[]}
    sem={'intent':intent.to_dict(),'candidates':[BAD_PLM],
         'categories_examined':[], 'query_attempts':[], 'disclaimer':''}
    monkeypatch.setattr(semantic_pilot,'discover_candidates',lambda *a, **k:wrong)
    monkeypatch.setattr(semantic_pilot,'discover_semantic',lambda *a, **k:sem)
    if not DB.exists():
        pytest.skip('Требуется база Softline')
    result=discover_hybrid(intent,db=DB,index=DB,top=6)
    ids=[p['offer_id'] for p in result['candidates']]
    assert ids and ids[0]=='448892'
    assert 'a' not in ids and 'b' not in ids


def test_stage9_cli_cases_and_inputs():
    from quality_smoke_stage9 import SCENARIOS
    assert set(SCENARIOS) == {'Управление задачами','CRM','Документооборот'}
    assert 'задач' in SCENARIOS['Управление задачами']
    assert '8 менеджеров' in SCENARIOS['CRM']
    assert 'договоров' in SCENARIOS['Документооборот']
