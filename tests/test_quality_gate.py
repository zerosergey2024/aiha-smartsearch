"""Independent retrieval and quality-audit regression tests."""
from pathlib import Path
from intent import IntentResult
from intent_search import _cat_score, discover_candidates
from quality_benchmark import CASES, evaluate

DB = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'


def intent(category, ptype, query='задача покупателя', *searches):
    return IntentResult(original_query=query, segment='business',
                        intent_summary=query, category=category,
                        product_type=ptype, brand='',
                        constraints=[], search_queries=list(searches))


def test_important_categories_do_not_share_an_unrelated_prefix():
    i = intent('Электронный документооборот', 'Система электронного документооборота')
    assert _cat_score('Программы для документооборота', i) > .6
    assert _cat_score('Электропилы', i) < .6


def test_hardware_does_not_promote_server_software():
    i = intent('Серверное оборудование', 'Физический сервер')
    assert _cat_score('Rack-серверы', i) >= .6
    assert _cat_score('Серверное ПО', i) < .6


def test_crm_domain_outweighs_generic_management():
    i = intent('Система управления взаимоотношениями с клиентами (CRM)', 'CRM система',
               'учёт сделок и клиентов', 'CRM учёт сделок')
    assert _cat_score('CRM/ERP-системы', i) > _cat_score('Системы управления базами данных', i)


def test_no_tools_for_electronic_workflow():
    if not DB.exists():
        import pytest
        pytest.skip('Требуется исходный каталог Softline')
    i = intent('Электронный документооборот', 'СЭД, система электронного документооборота',
               'вести электронный документооборот', 'система документооборота')
    out = discover_candidates(i, db=DB, top=8)
    assert not any('электропил' in x['category'].casefold() for x in out['candidates'])
    assert not any('бензопил' in x['name'].casefold() for x in out['candidates'])


def test_office_should_not_be_replaced_with_visio():
    if not DB.exists():
        import pytest
        pytest.skip('Требуется каталог')
    i = intent('Офисные пакеты программ', 'Офисный пакет',
               'Нужно работать с таблицами и текстом', 'офисный пакет для бизнеса')
    out = discover_candidates(i, db=DB, top=8)
    assert not any('visio' in x['name'].casefold() for x in out['candidates'])


def test_benchmark_is_independent_from_llm():
    assert len(CASES) >= 8
    assert all(c.title_pattern and c.category_pattern for c in CASES)
