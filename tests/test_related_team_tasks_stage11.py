"""Purpose-specific cross-sell must remain independently catalog-backed.

No network/LLM calls. It checks the actual SQL catalog and UI contract.
"""
from pathlib import Path
from unittest.mock import patch
import sqlite3

import pytest
from consultant_addons import AdjacentNeed, _candidate_rank, _adjacent_needs, suggest_addons
from intent import IntentResult
from quality_runtime import run_quality_turn

DB = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
QUERY = ('Нужна программа для распределения задач между сотрудниками, '
         'контроля сроков и статусов выполнения. Руководитель должен видеть, '
         'кто за что отвечает и какие задачи просрочены.')


def intent():
    return {
        'original_query': QUERY, 'intent_summary':'Нужна программа управления проектами B2B',
        'category':'программное обеспечение управления проектами',
        'product_type':'Управление проектами',
    }


def main():
    return [{'offer_id':'448892', 'name':'ООО «ВИИИК» Weeek (задачи за 1 пользователя на 1 месяц), Lite'}]


def test_team_tasks_infers_two_optional_adjacent_business_needs():
    assert [p.need for p in _adjacent_needs(intent())] == [
        'База знаний и рабочие инструкции', 'Видеовстречи и планёрки команды']


def test_no_cross_sell_for_lone_person_or_irrelevant_category():
    assert _adjacent_needs({'original_query':'Мне нужен список задач',
                            'category':'программы для задач'}) == ()
    assert _adjacent_needs({'original_query':'Нашему отделу нужны антивирусы',
                            'category':'антивирусное ПО'})[0].need == 'Резервное копирование рабочих файлов'
    assert _adjacent_needs({'original_query':'Нашему отделу нужны CAD-чертежи',
                            'category':'системы проектирования'}) == ()


def test_required_title_anchor_prevents_fake_category_based_addon():
    plan=AdjacentNeed(category='Программное обеспечение для управления бизнесом',
                      need='База знаний', reason='опционально',
                      require_title_any=('база знаний',))
    assert _candidate_rank('ERP-система для отдела продаж', plan) < -3
    assert _candidate_rank('Платформа (база знаний) на 1 месяц', plan) >= 0


@pytest.mark.skipif(not DB.exists(), reason='Нужен Softline SQLite')
def test_team_tasks_catalog_has_two_real_independent_addons():
    items=suggest_addons(intent(), main(), db=DB, limit=2)
    assert len(items) == 2
    assert [i['need'] for i in items] == [
        'База знаний и рабочие инструкции', 'Видеовстречи и планёрки команды']
    assert 'база знаний' in items[0]['name'].casefold()
    assert 'телемост' in items[1]['name'].casefold()
    assert {i['offer_id'] for i in items}.isdisjoint({'448892'})
    with sqlite3.connect(DB) as db:
        for item in items:
            record=db.execute('SELECT name,category_name,price,available,url FROM offers WHERE offer_id=?',
                              (item['offer_id'],)).fetchone()
            assert record == (item['name'], item['category'],item['price_rub'],1,item['url'])
            assert item['url'].startswith('https://store.softline.ru/')
            assert 'совместим' in item['disclaimer'].casefold()
            assert 'часто покуп' not in item['reason'].casefold()
    assert items[0]['offer_id'] == '420942'  # same family, distinct knowledge-base SKU, Lite


@pytest.mark.skipif(not DB.exists(), reason='Нужен Softline SQLite')
def test_limit_and_no_primary_guard():
    assert suggest_addons(intent(), main(), db=DB, limit=1)[0]['need'] == 'База знаний и рабочие инструкции'
    assert suggest_addons(intent(), [], db=DB) == []
    assert suggest_addons({'category':'Unknown'}, main(), db=DB) == []


@pytest.mark.skipif(not DB.exists(), reason='Нужен Softline SQLite')
def test_hybrid_fallback_keeps_primary_and_adds_separate_offers():
    parsed = IntentResult(original_query=QUERY,segment='business',
                          intent_summary='Нужна программа управления проектами B2B',
                          category='программное обеспечение управления проектами',
                          product_type='Управление проектами',brand='', constraints=[],
                          search_queries=['управление задачами'])
    basic = {'offer_id':'448892', 'name':main()[0]['name'],
             'source':'FTS5: назначение товара',
             'category':'Программное обеспечение для управления бизнесом'}
    pool={'intent':parsed.to_dict(), 'candidates':[basic],
          'categories_examined':[], 'query_attempts':[]}
    decision={'fallback':True,'complete':False,'coverage':0.0,
              'usage':{},'baseline':[basic], 'primary':[], 'related':[], 'rejected':[],
              'manual_review':[basic], 'reason':'Неполная оценка'}
    with (patch('quality_runtime.interpret_buyer',return_value=parsed),
          patch('quality_runtime.discover_hybrid',return_value=pool),
          patch('quality_runtime.rerank_quality',return_value=decision)):
        out=run_quality_turn(QUERY,provider='ollama',search_mode='quality',
                             db=DB,index=DB,top=6)
    assert [p['offer_id'] for p in out['consultation']['main_results']] == ['448892']
    assert len(out['consultation']['related']) == 2
    assert out['quality']['rerank_fallback'] is True
    assert '420942' in {x['offer_id'] for x in out['consultation']['related']}


def test_streamlit_shows_related_without_second_input_field():
    src=(Path(__file__).resolve().parents[1]/'app_quality.py').read_text('utf-8')
    assert "st.subheader('Дополнить покупку')" in src
    assert "st.caption(str(item['disclaimer']))" in src
    assert "st.caption(str(related['disclaimer']))" in src
    assert src.count('st.chat_input(') == 1
