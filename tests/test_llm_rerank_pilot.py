"""LLM second-pass rerank: deterministic tests without Ollama or network."""
import sqlite3
from unittest.mock import patch

import pytest
from intent import IntentResult
from llm_rerank_pilot import _build_payload, apply_grades, rerank_discovery, _ollama_grade


def intent():
    return IntentResult(original_query='Нужно распределять задачи восьми сотрудников',
                        segment='business', intent_summary='Управление задачами команды',
                        category='ПО управления проектами', product_type='Таск-менеджер',
                        brand='', constraints=['8 сотрудников'],
                        search_queries=['управление задачами', 'планирование задач'])


@pytest.fixture
def catalog(tmp_path):
    db = tmp_path / 'catalog.sqlite'
    with sqlite3.connect(db) as c:
        c.execute('CREATE TABLE offers(offer_id TEXT, name TEXT, category_name TEXT, description TEXT)')
        c.executemany('INSERT INTO offers VALUES(?,?,?,?)', [
            ('12', 'Weeek Задачи', 'Управление бизнесом', 'планирование задач между сотрудниками'),
            ('17', 'Инженерный PLM', 'Машиностроение', 'техническая документация'),
            ('19', 'PDF редактор', 'Текстовые редакторы', 'создание PDF'),
        ])
    return db


def products():
    return [{'offer_id': id, 'name': 'name '+id, 'category': 'x', 'retrieval_score': 1.0}
            for id in ('12', '17', '19')]


def test_catalog_only_descriptions(catalog):
    payload = _build_payload(intent(), products(), catalog)
    assert payload['offers'][0]['name'] == 'Weeek Задачи'
    assert len(payload['offers']) == 3
    assert '8 сотрудников' in payload['constraints']


def test_no_invented_products_and_grade_sort():
    groups = apply_grades(products(), {'grades': [
        {'id':'17','fit':0,'reason':'Другая категория'},
        {'id':'12','fit':3,'reason':'Таск-менеджер'},
        {'id':'19','fit':2,'reason':'Потенциально подходит'},
        {'id':'000','fit':3,'reason':'Подставной товар'},
    ]})
    assert [r['offer_id'] for r in groups['primary']] == ['12', '19']
    assert [r['offer_id'] for r in groups['rejected']] == ['17']
    assert '000' not in {x['offer_id'] for v in groups.values() for x in v}


def test_missing_grades_never_assumed_relevant():
    groups = apply_grades(products(), {'grades': [{'id': '12', 'fit': 3}]})
    assert [x['offer_id'] for x in groups['primary']] == ['12']
    assert len(groups['unassessed']) == 2


def test_bad_grades_and_duplicates_ignored():
    groups = apply_grades(products(), {'grades': [
        {'id': '12', 'fit': True}, {'id': '17', 'fit': 8},
        {'id': '19', 'fit': 1}, {'id': '19', 'fit': 3},
    ]})
    assert not groups['primary']
    assert [x['offer_id'] for x in groups['related']] == ['19']


def test_dry_result_uses_one_grader_call(catalog):
    calls=[]
    def grader(payload):
        calls.append(payload)
        return {'grades': [{'id': '12', 'fit': 3, 'reason': 'Задачи'},
                           {'id': '17', 'fit': 0, 'reason': 'PLM'}]}, {'total_tokens': 100}
    got = rerank_discovery(intent(), {'candidates': products()}, db=catalog, grader=grader)
    assert len(calls) == 1
    assert len(got['primary']) == 1
    assert len(got['rejected']) == 1
    assert got['usage']['total_tokens'] == 100


def test_zero_candidates_never_call_model(catalog):
    def bad(_):
        raise AssertionError('grader must not run')
    got = rerank_discovery(intent(), {'candidates': []}, db=catalog, grader=bad)
    assert got['primary'] == []
    assert not got['usage']


def test_invalid_llm_json_is_transparent():
    class Resp:
        def raise_for_status(self): pass
        def json(self): return {'message': {'content': 'This is not JSON'}}
    with patch('llm_rerank_pilot.requests.post', return_value=Resp()) as post:
        with pytest.raises(ValueError, match='некорректный JSON'):
            _ollama_grade({'offers': []}, model='phi4-mini:latest', url='http://127.0.0.1:11434', timeout=60)
        assert post.call_count == 1
        assert post.call_args.kwargs['json']['stream'] is False
