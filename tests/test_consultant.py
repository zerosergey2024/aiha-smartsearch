import json
import sqlite3
from pathlib import Path

import pytest
from consultant import _extract_item_evidence, _comparison, compile_consultation
from intent_search import discover_candidates
from intent import IntentResult


def _intent():
    return IntentResult(
        original_query='У всех Windows, лицензия нужна на год', segment='business',
        intent_summary='Защита рабочих компьютеров от вирусов', category='Антивирусное ПО',
        product_type='Антивирусное ПО для рабочих станций', brand='',
        constraints=['15 компьютеров','Windows','1 год'],
        search_queries=['Антивирусное ПО для Windows рабочих станций',
                        'Годовая лицензия антивируса для 15 компьютеров Windows'],
        clarification_question='Нужна ли централизованная защита для этих рабочих станций?',
    )


def test_pro32_confirmed_from_literal_description():
    e = _extract_item_evidence('PRO32 Office Security Base лицензия на 1 год и на 15 устройств',
                               'Срок действия: 12 мес. • Платформа: Windows • К-во узлов 15 шт.',
                               {'Срок действия':['12 мес.']})
    assert e['devices'] == 15
    assert e['months'] == 12
    assert e['windows_client_mentioned']
    checks,matched,issues = _comparison(e, {'devices':15,'months':12,'os':'Windows'})
    assert len(matched) == 3
    assert not issues


def test_windows_server_only_is_not_desktop_compatibility():
    e = _extract_item_evidence('Dr Web 15 ПК на 1 год',
                               'Платформа: Windows Server 2019/MS Windows Server 2016', {})
    checks,matched,issues = _comparison(e, {'os':'Windows'})
    assert 'не подтверждена' in checks['Платформа']
    assert not matched


def test_kaspersky_variable_qty_is_not_assumed_15():
    e = _extract_item_evidence('Kaspersky Endpoint Security Cloud лицензия на 1 год по количеству рабочих станций',
                               'Срок действия: 12 мес. • Платформа: Windows 10 Pro', {})
    checks,matched,issues = _comparison(e, {'devices':15,'months':12,'os':'Windows'})
    assert 'не подтверждено' in checks['Количество']
    assert len(matched) == 2


def test_conflicting_quantity():
    e = _extract_item_evidence('Антивирус на 5 ПК на 1 год', 'Платформа: Windows',{})
    checks,matched,issues = _comparison(e, {'devices':15})
    assert 'несоответствие' in checks['Количество']


def test_real_catalog_grounded_comparison():
    db = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
    if not db.is_file():
        pytest.skip('Загрузите каталог организаторов')
    disc = discover_candidates(_intent(), db, top=8)
    cons = compile_consultation(disc, db)
    assert len(cons['comparison']) <= 3
    assert len({c['vendor'] for c in cons['comparison']}) == len(cons['comparison'])
    assert cons['clarification_question'].endswith('?')
    assert 'единицы лицензирования' in cons['price_disclaimer']
    # Uninvented stock: every SKU in the comparison is in the DB.
    with sqlite3.connect(db) as cn:
        assert all(cn.execute('select 1 from offers where offer_id=?',(c['offer_id'],)).fetchone()
                   for c in cons['comparison'])
    pro32 = next(c for c in cons['comparison'] if c['offer_id']=='446658')
    assert pro32['matched_count'] == 3
    assert 'Windows' in pro32['checks']['Платформа']
    assert 'PRO32' in cons['recommendation']
