"""Offline tests: do not contact Ollama or DeepSeek or spend API balance."""
import json
from unittest.mock import patch

import pytest
from intent import interpret_buyer, _normalize_output


SAMPLE = {
    'intent_summary': 'Защитить 15 рабочих компьютеров от вредоносного ПО',
    'category': 'Защита конечных устройств',
    'product_type': 'Корпоративный антивирус',
    'brand': '',
    'constraints': ['15 компьютеров', 'для организации'],
    'search_queries': ['антивирус для бизнеса', 'защита рабочих станций', 'endpoint protection'],
    'clarification_question': 'Какие операционные системы установлены на компьютерах?',
}


def test_ollama_generates_structured_intent_with_usage():
    with patch('intent._request_ollama', return_value=(json.dumps(SAMPLE), {
        'prompt_tokens': 200, 'completion_tokens': 100, 'total_tokens': 300,
    })) as called:
        result = interpret_buyer('Защитить 15 рабочих компьютеров', provider='ollama', segment='business')
    assert result.category == 'Защита конечных устройств'
    assert len(result.search_queries) == 3
    assert result.usage['total_tokens'] == 300
    assert called.call_count == 1


def test_deepseek_provider_requires_no_ollama():
    with patch('intent._request_deepseek', return_value=(json.dumps(SAMPLE), {
        'prompt_tokens': 40, 'completion_tokens': 30, 'total_tokens': 70,
    })):
        result = interpret_buyer('Антивирус на 15 ПК', provider='deepseek')
    assert result.provider == 'deepseek'
    assert result.usage['total_tokens'] == 70


def test_follow_up_context_passed_to_model():
    with patch('intent._request_ollama', return_value=(json.dumps(SAMPLE), {})) as called:
        interpret_buyer('Все Windows, лицензия на год', history=['Нужна защита 15 компьютеров'])
    assert called.call_args.args[0]['previous_messages'] == ['Нужна защита 15 компьютеров']
    assert called.call_args.args[0]['current_message'] == 'Все Windows, лицензия на год'


def test_two_retries_on_invalid_json():
    with patch('intent._request_ollama', side_effect=[('{invalid', {}), (json.dumps(SAMPLE), {})]) as called:
        result = interpret_buyer('Нужен антивирус')
    assert called.call_count == 2
    assert result.product_type == 'Корпоративный антивирус'


def test_invalid_structure_not_silently_accepted():
    with patch('intent._request_ollama', return_value=('{}', {})):
        with pytest.raises(ValueError, match='двух попыток'):
            interpret_buyer('Покупка ПО')


def test_one_question_and_dedup():
    payload = dict(SAMPLE, search_queries=['офисный пакет', 'офисный пакет', '  мойофис '],
                   clarification_question='Сколько пользователей? Какая ОС?')
    result = _normalize_output(payload, 'Офисный пакет', 'business', 'ollama', 'phi4-mini', {})
    assert result.search_queries == ['офисный пакет', 'мойофис']
    assert result.clarification_question == 'Сколько пользователей?'


@pytest.mark.parametrize('bad_query', ['', ' ' * 3, 'a' * 301])
def test_reject_unsafe_query_length(bad_query):
    with pytest.raises(ValueError):
        interpret_buyer(bad_query)

# Regression: the real Phi-4 Mini response omitted numeric user facts from
# `constraints`, even though the model used those facts in search phrasing.
def test_explicit_device_count_survives_model_omission():
    weak_llm = dict(SAMPLE, constraints=['Поддержка нескольких рабочих станций'])
    with patch('intent._request_ollama', return_value=(json.dumps(weak_llm), {})):
        result = interpret_buyer('Нужно защитить 15 рабочих компьютеров от вирусов',
                                 provider='ollama', segment='business')
    assert '15 компьютеров' in result.constraints
    assert 'Поддержка нескольких рабочих станций' not in result.constraints


def test_follow_up_preserves_quantity_os_and_term():
    weak_llm = dict(SAMPLE, constraints=['Windows'])
    with patch('intent._request_ollama', return_value=(json.dumps(weak_llm), {})):
        result = interpret_buyer(
            'У всех Windows, лицензия нужна на год', provider='ollama', segment='business',
            history=['Нужно защитить 15 рабочих компьютеров от вирусов'])
    assert {'15 компьютеров', 'Windows', '1 год'}.issubset(result.constraints)


def test_latest_explicit_count_overrides_earlier_value():
    weak_llm = dict(SAMPLE, constraints=['15 компьютеров'])
    with patch('intent._request_ollama', return_value=(json.dumps(weak_llm), {})):
        result = interpret_buyer(
            'Теперь нужно 20 компьютеров', provider='ollama',
            history=['Нужно защитить 15 компьютеров от вирусов'])
    assert '20 компьютеров' in result.constraints
    assert '15 компьютеров' not in result.constraints


def test_absent_parameters_are_not_invented():
    # The safety net should NOT insert a brand, seat count, OS or term for vague queries.
    raw = dict(SAMPLE, constraints=[])
    result = _normalize_output(raw, 'Посоветуйте программу для работы с PDF',
                               'general', 'ollama', 'phi4-mini', {})
    assert not result.constraints
