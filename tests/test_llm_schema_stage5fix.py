"""Schema-constrained Ollama relevance grading; deterministic without Ollama."""
import json
from unittest.mock import patch

from llm_rerank_pilot import _response_schema, _ollama_grade, rerank_discovery
from intent import IntentResult


def _intent():
    return IntentResult(original_query='управление задачами команды', segment='business',
                        intent_summary='управление задачами команды', category='ПО для проектов',
                        product_type='таск-менеджер', brand='', constraints=[],
                        search_queries=['планировать задачи'])


def test_schema_requires_every_offer_id_once():
    schema = _response_schema(['448892', '473879', '520054'])
    detail = schema['properties']['grades']
    assert detail['type'] == 'object'
    assert set(detail['required']) == {'448892', '473879', '520054'}
    assert detail['additionalProperties'] is False
    assert detail['properties']['448892']['properties']['fit']['enum'] == [0,1,2,3]


def test_ollama_schema_and_full_canonical_response():
    grade_map = {'448892': {'fit': 3, 'reason': 'Основное решение'},
                 '473879': {'fit': 2, 'reason': 'Планирование проектов'},
                 '520054': {'fit': 1, 'reason': 'Узкий вариант'}}
    class Response:
        def raise_for_status(self): pass
        def json(self):
            return {'message': {'content': json.dumps({'grades': grade_map})},
                    'prompt_eval_count': 500, 'eval_count': 130, 'done_reason': 'stop'}
    payload = {'offers': [{'id': id} for id in grade_map]}
    with patch('llm_rerank_pilot.requests.post', return_value=Response()) as post:
        grades, usage = _ollama_grade(payload, model='phi4-mini:latest',
                                      url='http://127.0.0.1:11434', timeout=60)
    assert len(grades['grades']) == 3
    assert {g['id'] for g in grades['grades']} == set(grade_map)
    assert usage['done_reason'] == 'stop'
    sent = post.call_args.kwargs['json']
    assert sent['format']['properties']['grades']['required'] == list(grade_map)
    assert sent['stream'] is False
    assert sent['options']['temperature'] == 0


def test_old_array_response_supported():
    from llm_rerank_pilot import _normalize_grades
    legacy = {'grades': [{'id': '5', 'fit': 2, 'reason': 'Да'}]}
    assert _normalize_grades(legacy) == legacy


def test_incomplete_response_reported_without_fabrication(tmp_path):
    import sqlite3
    db = tmp_path / 'catalog.sqlite'
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE offers(offer_id TEXT, name TEXT, category_name TEXT, description TEXT)')
        con.executemany('INSERT INTO offers VALUES(?,?,?,?)', [
            ('1', 'Task A', 'Project', 'Tasks'),
            ('2', 'Task B', 'Project', 'Tasks'),
        ])
    discovery = {'candidates': [
        {'offer_id': '1', 'name': 'Task A'},
        {'offer_id': '2', 'name': 'Task B'},
    ]}
    def grader(_):
        return {'grades': {'1': {'fit': 3, 'reason': 'Задачи'}}}, {'total_tokens': 10}
    got = rerank_discovery(_intent(), discovery, db=db, grader=grader)
    assert got['assessed_count'] == 1
    assert got['coverage'] == 0.5
    assert got['complete'] is False
    assert got['missing_ids'] == ['2']
    assert len(got['unassessed']) == 1
    assert 'Непроверенные товары' in got['warning']
    assert len(got['primary']) == 1


def test_grade_not_lowered_solely_for_lite_title():
    from llm_rerank_pilot import SYSTEM_PROMPT
    assert 'Lite' in SYSTEM_PROMPT
    assert 'не делают' in SYSTEM_PROMPT
