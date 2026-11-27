"""Regression tests for the three observed UI defects, all offline."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from intent import interpret_buyer, _normalize_output
from consultant import compile_consultation, _extract_item_evidence, _comparison
from intent_search import discover_candidates


RAW = dict(
    intent_summary='Защита рабочих компьютеров от вирусов',
    category='Антивирусное ПО',
    product_type='Антивирусное ПО для рабочих станций', brand='',
    constraints=['Windows'],
    search_queries=['Антивирусное ПО для Windows рабочих станций',
                    'Годовая лицензия антивируса для 15 компьютеров Windows',
                    'Корпоративный антивирус с централизованным управлением'],
    clarification_question='Нужна централизованная защита?',
)
HISTORY = ['Нужно защитить 15 рабочих компьютеров от вирусов',
           'У всех Windows, лицензия нужна на год']


def _intent(question='Нужна централизованная защита?'):
    return _normalize_output(RAW, 'Да, нужно централизованное управление.',
                             'business', 'ollama', 'phi4-mini', {},
                             HISTORY, question)


def test_undeclared_llm_requirement_is_recovered_from_buyer_answer():
    with patch('intent._request_ollama', return_value=(json.dumps(RAW, ensure_ascii=False), {})):
        got = interpret_buyer('Да, нужно централизованное управление.',
                              provider='ollama', segment='business',
                              history=HISTORY, last_question='Нужна централизованная защита?')
    assert {'15 компьютеров','Windows','1 год','Требуется централизованное управление'} <= set(got.constraints)


def test_one_word_yes_works_only_if_central_question_is_last():
    yes = _normalize_output(RAW, 'Да', 'business', 'ollama', 'phi4-mini',
                            {}, HISTORY, 'Нужна централизованная защита?')
    assert 'Требуется централизованное управление' in yes.constraints
    no = _normalize_output(RAW, 'Нет', 'business', 'ollama', 'phi4-mini',
                           {}, HISTORY, 'Нужна централизованная защита?')
    assert 'Централизованное управление не требуется' in no.constraints
    unrelated = _normalize_output({**RAW,'constraints': []}, 'На год',
                                  'business', 'ollama', 'phi4-mini', {},
                                  ['Да'], 'Нужна централизованная защита?')
    assert not any('централизован' in c.casefold() for c in unrelated.constraints)


def test_five_workstations_is_an_explicit_mismatch():
    info = _extract_item_evidence('Dr.Web CureNet! на 1 год 5 рабочих станций',
                                  'Платформа: Windows 10', {})
    assert info['devices'] == 5
    checks, matches, issues = _comparison(info, {'devices':15})
    assert 'несоответствие' in checks['Количество']


def test_a_management_mention_is_not_feature_confirmation():
    evidence = _extract_item_evidence('Антивирус + Центр управления на 15 ПК на 1 год',
                                      'Срок действия: 12 мес. • Платформа: Windows Server 2019', {})
    checks, matches, issues = _comparison(evidence, {
        'devices':15, 'months':12, 'os':'Windows', 'central_management':True})
    assert 'упомянут' in checks['Централизованное управление']
    assert 'упоминание центра' not in ' '.join(matches)
    assert 'проверить возможности' in ' '.join(issues)


def test_real_catalog_main_and_comparison_agree_without_mismatch():
    db = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
    if not db.is_file():
        pytest.skip('Требуется локальная база catalog.sqlite')
    discovery = discover_candidates(_intent(), db=db, top=8)
    result = compile_consultation(discovery, db=db)
    main_ids = {x['offer_id'] for x in result['main_results']}
    comp_ids = {x['offer_id'] for x in result['comparison']}
    assert comp_ids <= main_ids
    assert 2 <= len(comp_ids) <= 3
    assert len(main_ids) == 4
    assert all(not x['contradictions'] for x in result['comparison'])
    assert not any('5 рабочих станций' in x['name'] for x in result['main_results'])
    assert 'Откройте карточку товара' in result['recommendation']
    assert 'Окончательный выбор' not in result['recommendation']
    assert all('Централизованное управление' in x['checks'] for x in result['comparison'])


def test_cure_net_injected_into_discovery_is_not_displayed():
    db = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
    if not db.is_file():
        pytest.skip('Требуется локальная база catalog.sqlite')
    disc = discover_candidates(_intent(), db=db, top=8)
    item = {
        'offer_id':'', 'name':'Dr.Web CureNet! Неисключительное право на использование на 1 год 5 рабочих станций',
        'retrieval_score':200.0,
    }
    import sqlite3
    with sqlite3.connect(db) as cn:
        for (offer_id, name) in cn.execute("SELECT offer_id,name FROM offers WHERE name LIKE '%CureNet%' AND name LIKE '%5 рабочих станций%' LIMIT 1"):
            item['offer_id']=offer_id
            item['name']=name
    if not item['offer_id']:
        pytest.skip('CureNet отсутствует в базе')
    disc['candidates'].insert(0,item)
    ans = compile_consultation(disc,db=db)
    assert item['offer_id'] not in {x['offer_id'] for x in ans['main_results']}
