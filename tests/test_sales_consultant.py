"""Sales CTA and grounded, separate cross-sell checks (offline)."""
from pathlib import Path
import sqlite3
import pytest
from consultant_addons import suggest_addons
from consultant import compile_consultation
from intent_search import discover_candidates
from intent import IntentResult

DB = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'


def _intent(central: bool = False):
    constraints = ['15 компьютеров', 'Windows', '1 год']
    if central:
        constraints += ['Требуется централизованное управление']
    return IntentResult(
        original_query='Защитить 15 рабочих компьютеров', segment='business',
        intent_summary='Защита рабочих компьютеров от вирусов',
        category='Антивирусное ПО', product_type='Антивирус для рабочих станций', brand='',
        constraints=constraints,
        search_queries=['Антивирусное ПО для рабочих станций', 'антивирус для организаций'],
        clarification_question='Нужна централизованная консоль?',
    )


def test_unknown_topic_does_not_invent_addons():
    assert suggest_addons({'category': 'странный неизвестный вид ПО'}, [{'offer_id':'a'}], db=DB) == []


def test_crosssell_requires_a_primary_product():
    assert suggest_addons({'category':'Антивирусное ПО'}, [], db=DB) == []


def test_invalid_limit_rejected():
    with pytest.raises(ValueError):
        suggest_addons({}, [{'offer_id':'x'}], limit=8)


def test_catalog_grounded_antivirus_addon():
    if not DB.exists():
        pytest.skip('Требуется локальная SQLite-база')
    i = _intent()
    discovery = discover_candidates(i, db=DB, top=8)
    consult = compile_consultation(discovery, db=DB)
    add = suggest_addons(i.to_dict(), consult['main_results'], db=DB)
    assert add
    main_ids = {r['offer_id'] for r in consult['main_results']}
    for r in add:
        assert r['offer_id'] not in main_ids
        assert r['url'].startswith('https://store.softline.ru/')
        assert r['price_rub'] > 0
        assert r['available_in_feed']
        assert 'часто покупают вместе' not in r['reason'].casefold()
        with sqlite3.connect(DB) as cn:
            record = cn.execute('select name, category_name from offers where offer_id=?', (r['offer_id'],)).fetchone()
        assert record == (r['name'], r['category'])
    assert add[0]['category'] == 'Программное обеспечение для резервного копирования'


def test_recommendation_has_purchase_step_and_truthful_management_caveat():
    if not DB.exists():
        pytest.skip('Требуется локальная SQLite-база')
    discovery = discover_candidates(_intent(True), db=DB, top=8)
    consult = compile_consultation(discovery, db=DB)
    if not consult['comparison']:
        pytest.skip('Каталог не вернул подходящих предложений')
    assert 'рекомендую' in consult['recommendation'].casefold()
    assert 'Откройте карточку товара' in consult['recommendation']
    assert 'Окончательный выбор' not in consult['recommendation']
    assert consult['recommended_product_url'] == consult['comparison'][0]['url']
    assert 'центр управления' in consult['recommendation'].casefold() or 'консоль' in consult['recommendation'].casefold()
