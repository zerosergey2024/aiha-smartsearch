"""Independent cross-category smoke tests: no CRM demo-specific product mapping."""
from pathlib import Path
from intent import IntentResult, _normalize_output
from intent_search import _cat_score, discover_candidates
from consultant import compile_consultation

DB = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'


def _crm():
    return IntentResult(
        original_query='Хочу видеть сделки и переписку 8 менеджеров',
        segment='business', intent_summary='Управление взаимоотношениями с клиентами',
        category='Система управления взаимоотношениями с клиентами (CRM)',
        product_type='CRM система', brand='',
        constraints=['8 менеджеров', 'Доступ через браузер без установки программы'],
        search_queries=['CRM для управления продажами', 'CRM с интеграцией почты и Excel'],
        clarification_question='Нужна ли CRM?',
    )


def test_domain_term_outranks_management_common_words():
    intent = _crm()
    assert _cat_score('CRM/ERP-системы', intent) > 1.0
    assert _cat_score('Системы управления базами данных (Импортозамещение)', intent) < 0.6
    assert _cat_score('Российская виртуализация (Импортозамещение)', intent) < 0.6


def test_buyer_facts_kept_without_llm_inference():
    raw = {'intent_summary': 'Управление клиентами',
           'category': 'CRM', 'product_type': 'CRM',
           'constraints': [], 'search_queries': ['CRM']}
    got = _normalize_output(raw, 'Доступ через браузер, без установки',
                            'business', 'ollama', 'phi4-mini', {},
                            history=['У нас 8 менеджеров. Заявки теряются.'])
    assert any('8 пользователей' in x for x in got.constraints)
    assert any('браузер' in x for x in got.constraints)


def test_catalog_only_relevant_product_category_and_titles():
    if not DB.exists():
        import pytest
        pytest.skip('Нет локальной базы feed')
    result = discover_candidates(_crm(), db=DB, top=8)
    assert result['categories_examined']
    assert result['categories_examined'][0]['name'] == 'CRM/ERP-системы'
    assert len(result['candidates']) >= 3
    assert all('crm' in x['name'].lower() for x in result['candidates'])
    assert all('виртуализац' not in x['category'].lower() for x in result['candidates'])
    assert all('субд' not in x['category'].lower() for x in result['candidates'])


def test_consultant_never_recommends_foreign_category():
    if not DB.exists():
        import pytest
        pytest.skip('Нет локальной базы feed')
    disc = discover_candidates(_crm(), db=DB, top=8)
    import sqlite3
    with sqlite3.connect(DB) as conn:
        wrong_id = conn.execute("SELECT offer_id FROM offers WHERE category_name LIKE '%виртуализац%' LIMIT 1").fetchone()[0]
    bad = {'offer_id': wrong_id, 'name': 'товар чужой категории'}
    # The consultant must reject a foreign product even when injected.
    disc['candidates'] = [bad] + disc['candidates']
    res = compile_consultation(disc, db=DB)
    assert res['comparison']
    assert all('crm' in x['name'].lower() for x in res['main_results'])
    assert all('Пользователи' in x['checks'] for x in res['comparison'])
    assert all('Доступ через браузер' in x['checks'] for x in res['comparison'])
    assert not any('доступ через браузер' in x['advantage'].lower()
                   for x in res['comparison'])


def test_no_match_does_not_invent_products():
    if not DB.exists():
        import pytest
        pytest.skip('Нет локальной базы feed')
    intent = IntentResult(original_query='нужна система класса XYZQZ', segment='business',
                          intent_summary='неизвестное ПО', category='XYZQZ', product_type='XYZQZ', brand='',
                          search_queries=['XYZQZ'])
    disc = discover_candidates(intent, db=DB, top=4)
    assert disc['candidates'] == []
    res = compile_consultation(disc, db=DB)
    assert res['main_results'] == []
    assert res['recommended_product_url'] == ''
