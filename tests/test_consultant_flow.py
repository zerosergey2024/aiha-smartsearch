from pathlib import Path
from types import SimpleNamespace

import consultant_flow


def test_history_contains_only_buyer_statements():
    turns = [
        {'query': 'Нужно защитить 15 компьютеров', 'result': {'clarification_question': 'У вас Windows?'}},
        {'query': 'У всех Windows', 'result': {'clarification_question': 'На какой срок?'}},
    ]
    assert consultant_flow.history_from_turns(turns) == [
        'Нужно защитить 15 компьютеров', 'У всех Windows'
    ]
    assert consultant_flow.last_agent_question(turns) == 'На какой срок?'


def test_history_does_not_promote_agent_question_to_buyer_fact():
    turns = [{'query': 'Нужна защита компьютеров',
              'result': {'clarification_question': 'Нужна ли лицензия на 100 ПК?'}}]
    assert '100' not in ' '.join(consultant_flow.history_from_turns(turns))
    assert '100' in consultant_flow.last_agent_question(turns)


def test_new_conversation_has_no_history_or_last_question(monkeypatch, tmp_path):
    db = tmp_path / 'catalog.sqlite'
    db.touch()
    calls = {}

    def fake_interpret(q, **kwargs):
        calls['interpret'] = kwargs
        return SimpleNamespace(to_dict=lambda: {'intent_summary': 'Антивирус'})

    def fake_discover(intent, **kwargs):
        calls['discovery'] = kwargs
        return {'intent': {}, 'candidates': []}

    def fake_compile(discovery, **kwargs):
        calls['compile'] = kwargs
        return {'comparison': []}

    monkeypatch.setattr(consultant_flow, 'interpret_buyer', fake_interpret)
    monkeypatch.setattr(consultant_flow, 'discover_candidates', fake_discover)
    monkeypatch.setattr(consultant_flow, 'compile_consultation', fake_compile)
    output = consultant_flow.run_consultant_turn('Нужно антивирусное ПО', db=db)
    assert calls['interpret']['history'] == []
    assert calls['interpret']['last_question'] == ''
    assert calls['discovery']['top'] == 8
    assert 'elapsed_seconds' in output


def test_follow_up_passes_question_separately(monkeypatch, tmp_path):
    db = tmp_path / 'catalog.sqlite'
    db.touch()
    calls = {}

    def fake_interpret(q, **kwargs):
        calls.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {'intent_summary': 'Антивирус'})

    monkeypatch.setattr(consultant_flow, 'interpret_buyer', fake_interpret)
    monkeypatch.setattr(consultant_flow, 'discover_candidates', lambda *args, **kwargs: {})
    monkeypatch.setattr(consultant_flow, 'compile_consultation', lambda *args, **kwargs: {})
    history = [{'query': 'Нужно защитить 15 компьютеров',
                'result': {'clarification_question': 'Нужна централизованная защита?'}}]
    consultant_flow.run_consultant_turn('Да, нужна', turns=history, db=db)
    assert calls['history'] == ['Нужно защитить 15 компьютеров']
    assert calls['last_question'] == 'Нужна централизованная защита?'


def test_invalid_query_rejected():
    import pytest
    with pytest.raises(ValueError):
        consultant_flow.run_consultant_turn(' ')


def test_last_question_in_model_payload_without_implicit_buyer_constraints(monkeypatch):
    import json
    import intent as intent_module
    captured = {}

    def fake_request(payload, model, base_url, timeout):
        captured.update(payload)
        content = {
            'intent_summary': 'Защита рабочих станций',
            'category': 'Антивирусы для организаций',
            'product_type': 'Антивирус для рабочих станций',
            'brand': '', 'constraints': [],
            'search_queries': ['антивирус для бизнеса'],
            'clarification_question': 'Нужна облачная консоль?'
        }
        return json.dumps(content, ensure_ascii=False), {
            'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150
        }

    monkeypatch.setattr(intent_module, '_request_ollama', fake_request)
    answer = intent_module.interpret_buyer(
        'Да, нужна', provider='ollama', segment='business',
        history=['Нужна защита рабочих компьютеров'],
        last_question='Нужно ли 100 лицензий на Windows?'
    )
    assert captured['last_assistant_question'] == 'Нужно ли 100 лицензий на Windows?'
    assert captured['previous_messages'] == ['Нужна защита рабочих компьютеров']
    # The assistant question cannot create a fake buyer constraint of 100 seats.
    assert not any('100' in c for c in answer.constraints)


def test_orchestration_returns_catalog_grounded_comparison(monkeypatch):
    from intent import IntentResult
    import pytest
    db = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
    if not db.is_file():
        pytest.skip('Не загружен каталог')
    intent = IntentResult(
        original_query='У всех Windows, лицензия нужна на год',
        segment='business', intent_summary='Защита от вирусов',
        category='Антивирусное ПО', product_type='Антивирусное ПО для рабочих станций',
        brand='', constraints=['15 компьютеров', 'Windows', '1 год'],
        search_queries=['Антивирусное ПО для Windows рабочих станций',
                        'Годовая лицензия антивируса для 15 компьютеров Windows'],
        clarification_question='Нужно централизованное управление?',
        provider='ollama', model='phi4-mini:latest',
        usage={'prompt_tokens':500,'completion_tokens':120,'total_tokens':620},
    )
    monkeypatch.setattr(consultant_flow, 'interpret_buyer', lambda *args, **kwargs: intent)
    result = consultant_flow.run_consultant_turn('У всех Windows, лицензия нужна на год', db=db)
    assert len(result['consultation']['main_results']) == 4
    assert len(result['consultation']['comparison']) == 3
    assert result['consultation']['clarification_question'] == 'Нужно централизованное управление?'
    assert all(item['url'].startswith('https://store.softline.ru/')
               for item in result['consultation']['comparison'])
    assert 'PRO32' in result['consultation']['recommendation']


def test_extra_management_requirement_is_checked_not_assumed():
    from consultant import _comparison, _extract_item_evidence, _requested
    requested = _requested(['15 компьютеров', 'Windows', '1 год',
                            'Требуется централизованное управление'])
    assert requested['central_management'] is True
    evidence = _extract_item_evidence(
        'PRO32 Office Security Base на 15 устройств на 1 год',
        'Платформа: Windows • К-во узлов 15 шт. • Срок действия: 12 мес.', {})
    checks,matched,issues = _comparison(evidence, requested)
    assert 'не подтверждено' in checks['Централизованное управление']
    assert len(matched) == 3
    assert issues
    doc = _extract_item_evidence('Dr.Web Антивирус + Центр Управления на 15 ПК на 1 год',
                                  'Платформа: Windows Server 2019', {})
    checks,matched,issues = _comparison(doc, requested)
    assert 'упомянут' in checks['Централизованное управление'].lower()
    assert 'не подтверждена' in checks['Платформа']
