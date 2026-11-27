"""Regressions for real chat history, independent of the customer examples."""
import json
from pathlib import Path
from unittest.mock import patch

from consultant import _comparison, _extract_item_evidence, _requested, compile_consultation
from consultant_flow import history_from_turns, last_agent_question, run_consultant_turn
from intent import interpret_buyer, _explicit_facts, IntentResult
from intent_search import discover_candidates

DB = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
RAW = {
    'intent_summary':'Защита рабочих компьютеров от вирусов',
    'category':'Антивирусное ПО',
    'product_type':'Антивирус для организаций',
    'brand':'',
    'constraints': [],
    'search_queries':['корпоративный антивирус для рабочих станций'],
    'clarification_question':'Нужна ли локальная консоль?'
}

def test_last_question_uses_real_app_nested_response():
    turns = [
        {'query':'Нужно защитить 15 компьютеров', 'result':{'consultation':{'clarification_question':'Нужна централизованная защита?'}}}
    ]
    assert last_agent_question(turns) == 'Нужна централизованная защита?'


def test_first_need_retained_in_short_llm_context_after_many_turns():
    turns = [{'query':txt} for txt in [
        'Нужно защитить 15 рабочих компьютеров от вирусов',
        'Да, централизованное управление нужно',
        'Локальную консоль',
        'Онлайн-ресурсы для управления программным обеспечением',
        'Windows',
        'Нужна поддержка для конкретной версии Windows',
    ]]
    h = history_from_turns(turns)
    assert len(h) == 4
    assert h[0].startswith('Нужно защитить 15')
    assert h[-1] == turns[-1]['query']


def test_explicit_requirements_long_history_and_change_of_device_count():
    msgs = ['Нужно защитить 15 рабочих компьютеров от вирусов',
            'У всех Windows, лицензия нужна на год',
            'Да, нужно централизованное управление', 'Локальную консоль',
            'Онлайн-ресурсы для управления программным обеспечением']
    facts = _explicit_facts(msgs)
    assert facts['device_count'] == '15 компьютеров'
    assert facts['term'] == '1 год'
    assert facts['console_mode'] == 'Нужна локальная консоль управления'
    assert facts['remote_management'] == 'Нужен онлайн-доступ к управлению'
    assert facts['central_management'] == 'Требуется централизованное управление'
    assert _explicit_facts(msgs+['Теперь 20 компьютеров'])['device_count'] == '20 компьютеров'


def test_ollama_cannot_lose_facts_when_full_history_supplied():
    msgs = ['Нужно защитить 15 рабочих компьютеров от вирусов',
            'У всех Windows, лицензия нужна на год',
            'Да, нужно централизованное управление',
            'Локальную консоль',
            'Онлайн-ресурсы для управления программным обеспечением']
    with patch('intent._request_ollama', return_value=(json.dumps(RAW, ensure_ascii=False), {})):
        got = interpret_buyer('Нужна поддержка для конкретной версии Windows',
                              provider='ollama', segment='business',
                              history=msgs[-4:], full_history=msgs)
    constraints = set(got.constraints)
    assert {'15 компьютеров','Windows','1 год',
            'Требуется централизованное управление',
            'Нужна локальная консоль управления',
            'Нужен онлайн-доступ к управлению'} <= constraints


def test_console_ambiguities_are_not_promoted_to_confirmed_features():
    req = _requested(['15 компьютеров','Windows','1 год',
                      'Требуется централизованное управление',
                      'Нужна локальная консоль управления',
                      'Нужен онлайн-доступ к управлению'])
    ev = _extract_item_evidence('Антивирус + Центр управления на 15 ПК на 1 год',
                                 'Платформа: Windows',{})
    checks,matched,issues = _comparison(ev, req)
    assert 'не подтверждено' in checks['Локальная консоль'].lower()
    assert 'не подтверждён' in checks['Онлайн-доступ'].lower()
    assert 'упомянут' in checks['Централизованное управление']


def test_year_term_excludes_two_year_offer_when_buyer_asked_one_year():
    intent = IntentResult(original_query='нужна защита 15 ПК на год',
        segment='business', intent_summary='Антивирус для рабочих станций',
        category='Антивирусное ПО', product_type='Антивирусное ПО для рабочих станций', brand='',
        constraints=['15 компьютеров','Windows','1 год','Требуется централизованное управление'],
        search_queries=['корпоративный антивирус'],
        clarification_question='Нужна централизованная защита?')
    result=compile_consultation(discover_candidates(intent, db=DB, top=8), db=DB)
    assert all('на 2 года' not in p['name'].lower() for p in result['main_results'])


def test_long_chat_has_no_more_generic_questions(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import consultant_flow as flow
    db=tmp_path/'catalog.sqlite';db.touch()
    sample_intent=SimpleNamespace(to_dict=lambda:{'intent_summary':'Антивирус', 'constraints':['15 компьютеров']})
    monkeypatch.setattr(flow,'interpret_buyer',lambda *a,**k: sample_intent)
    monkeypatch.setattr(flow,'discover_candidates',lambda *a,**k:{})
    monkeypatch.setattr(flow,'compile_consultation',lambda *a,**k:{'clarification_question':'Нужна централизованная защита?','main_results':[]})
    turns=[{'query':q, 'result':{'consultation': {'clarification_question':'Какой срок?'}}}
           for q in ['защитить 15 компьютеров', 'на год', 'локальную консоль']]
    res=run_consultant_turn('онлайн-доступ', turns=turns, db=db)
    assert res['consultation']['clarification_question']==''
    res=run_consultant_turn('Нужна поддержка для конкретной версии Windows',turns=turns,db=db)
    assert res['consultation']['clarification_question'].startswith('Какая версия Windows')
