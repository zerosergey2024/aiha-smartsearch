"""Deterministic tests of purpose/role separation and the safe fallback."""
import sqlite3
from unittest.mock import patch

import pytest
from intent import IntentResult
from quality_reranker import (response_schema, evaluate_grades, rerank_quality,
                              choose_for_display, _call_provider)


def intent():
    return IntentResult(original_query='Нужно распределять задачи восьми сотрудников',
        segment='business', intent_summary='Управление задачами команды',
        category='ПО для управления проектами', product_type='Таск-менеджер', brand='',
        constraints=['8 сотрудников'], search_queries=['управление задачами команды'])


def candidates():
    return [
        {'offer_id':'11', 'name':'Weeek (задачи за 1 пользователя), Lite',
         'category':'ПО для бизнеса', 'checks':{'8 сотрудников':'количество в названии не подтверждено'}},
        {'offer_id':'22', 'name':'Инженерный PLM', 'category':'Машиностроение', 'checks':{}},
        {'offer_id':'33', 'name':'PDF Editor', 'category':'Редакторы', 'checks':{}},
    ]


@pytest.fixture
def catalog(tmp_path):
    p=tmp_path/'catalog.sqlite'
    with sqlite3.connect(p) as cn:
        cn.execute('CREATE TABLE offers(offer_id TEXT, name TEXT, category_name TEXT, description TEXT)')
        cn.executemany('INSERT INTO offers VALUES(?,?,?,?)',[
            ('11','Weeek (задачи за 1 пользователя), Lite','ПО для бизнеса','управление задачами команды'),
            ('22','Инженерный PLM','Машиностроение','управление жизненным циклом изделия'),
            ('33','PDF Editor','Редакторы','редактирование PDF'),
        ])
    return p


def schema_grades():
    return {'grades':{
        '11':{'functional_fit':3,'role':'core','evidence_quote':'задачи за 1 пользователя',
              'reason':'планирование задач'},
        '22':{'functional_fit':0,'role':'unrelated','evidence_quote':'Инженерный PLM',
              'reason':'система управления жизненным циклом изделия'},
        '33':{'functional_fit':0,'role':'unrelated','evidence_quote':'редактирование PDF',
              'reason':'редактор PDF, не задачи'},
    }}


def test_schema_requires_every_id():
    obj=response_schema(['11','22','33'])
    assert obj['properties']['grades']['required']==['11','22','33']
    assert obj['properties']['grades']['properties']['11']['required']==[
        'functional_fit','role','evidence_quote','reason']


def test_weeeek_lite_stays_core_and_license_is_separate(catalog):
    from llm_rerank_pilot import _build_payload
    cs=candidates(); p=_build_payload(intent(),cs,catalog)
    groups=evaluate_grades(cs,p['offers'],schema_grades())
    assert [r['offer_id'] for r in groups['primary']]==['11']
    assert groups['primary'][0]['functional_fit']==3
    assert '8 сотрудников' in groups['primary'][0]['commercial_checks']
    assert [r['offer_id'] for r in groups['rejected']]==['22','33']


def test_invented_evidence_never_supports_primary(catalog):
    from llm_rerank_pilot import _build_payload
    cs=candidates();p=_build_payload(intent(),cs,catalog)
    grades=schema_grades();grades['grades']['11']['evidence_quote']='поддерживает онлайн-чат и мобильное приложение'
    groups=evaluate_grades(cs,p['offers'],grades)
    assert not groups['primary']
    assert [r['offer_id'] for r in groups['manual_review']]==['11']


def test_conflicting_role_and_missing_id_go_to_review(catalog):
    from llm_rerank_pilot import _build_payload
    cs=candidates();p=_build_payload(intent(),cs,catalog)
    grades=schema_grades();grades['grades'].pop('33');grades['grades']['11']['role']='adjacent'
    groups=evaluate_grades(cs,p['offers'],grades)
    assert {r['offer_id'] for r in groups['manual_review']}=={'11','33'}


def test_model_failure_returns_baseline_without_removing_products(catalog):
    cs=candidates()
    def fail(_): raise RuntimeError('сбой сервера')
    got=rerank_quality(intent(),{'candidates':cs},db=catalog,grader=fail)
    assert got['fallback'] is True
    assert [x['offer_id'] for x in choose_for_display(got)]==['11','22','33']


def test_complete_rerank_selects_core_only(catalog):
    cs=candidates()
    got=rerank_quality(intent(),{'candidates':cs},db=catalog,
                       grader=lambda payload:(schema_grades(), {'total_tokens':123}))
    assert got['coverage']==1
    assert got['complete'] is True
    assert got['fallback'] is False
    assert [x['offer_id'] for x in choose_for_display(got)]==['11']
    assert got['usage']['total_tokens']==123


def test_quote_cannot_be_sourced_from_category_only(catalog):
    from llm_rerank_pilot import _build_payload
    cs=candidates();p=_build_payload(intent(),cs,catalog)
    grades=schema_grades();grades['grades']['22']['evidence_quote']='Машиностроение'
    groups=evaluate_grades(cs,p['offers'],grades)
    assert [x['offer_id'] for x in groups['manual_review']]==['22']


def test_injected_fake_id_is_never_returned(catalog):
    cs=candidates(); grades=schema_grades()
    grades['grades']['fake']={'functional_fit':3,'role':'core',
                              'evidence_quote':'Всё', 'reason':'fake'}
    got=rerank_quality(intent(),{'candidates':cs},db=catalog,
                       grader=lambda _:(grades, {}))
    assert 'fake' not in {x['offer_id'] for label in ('primary','related','rejected','manual_review')
                          for x in got[label]}


def test_ollama_structured_prompt_uses_one_request():
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'message':{'content':'{"grades":{}}'},
                                 'prompt_eval_count':100,'eval_count':50}
    with patch('quality_reranker.requests.post',return_value=Response()) as post:
        out,usage=_call_provider({'offers':[{'id':'11','name':'Weeek'}]})
    assert out=={'grades':{}}
    assert usage['total_tokens']==150
    assert post.call_args.kwargs['json']['format']['properties']['grades']['required']==['11']


def test_hard_commercial_mismatch_never_auto_primary(catalog):
    cs=candidates()
    cs[0]['checks']={'1 год':'возможное противоречие: указан срок 2 года'}
    got=rerank_quality(intent(),{'candidates':cs},db=catalog,
                       grader=lambda _:(schema_grades(), {}))
    assert got['fallback'] is True
    assert [x['offer_id'] for x in got['manual_review']]==['11']

def test_model_cannot_demote_purpose_by_seat_count_only(catalog):
    cs=candidates(); grade=schema_grades()
    grade['grades']['11'].update({'functional_fit':1,'role':'adjacent',
                                  'reason':'Ограничено одним пользователем'})
    got=rerank_quality(intent(), {'candidates':cs}, db=catalog,
                       grader=lambda _:(grade, {}))
    assert got['fallback'] is True
    assert [r['offer_id'] for r in got['manual_review']]==['11']
    assert [r['offer_id'] for r in choose_for_display(got)]==['11','22','33']


def test_three_benchmark_scenarios_are_available():
    from quality_benchmark_axes import DEFAULT_CASES
    from quality_benchmark import CASES
    available={c.name for c in CASES}
    assert set(DEFAULT_CASES) <= available
    assert len(DEFAULT_CASES)==3

def test_deepseek_requires_key_without_network(monkeypatch):
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    with patch('quality_reranker.requests.post') as post:
        with pytest.raises(RuntimeError, match='DEEPSEEK_API_KEY'):
            _call_provider({'offers':[{'id':'11','name':'Weeek'}]}, provider='deepseek')
        post.assert_not_called()


def test_deepseek_json_reply_and_usage(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'FAKE_TEST_KEY')
    class Response:
        def raise_for_status(self): pass
        def json(self): return {'choices':[{'message':{'content':'{"grades":{}}'}}],
                                 'usage':{'prompt_tokens':200,'completion_tokens':30}}
    with patch('quality_reranker.requests.post', return_value=Response()) as post:
        raw, usage = _call_provider({'offers':[{'id':'11','name':'Weeek'}]}, provider='deepseek')
    assert raw == {'grades':{}}
    assert usage['provider']=='deepseek'
    assert usage['total_tokens']==230
    assert post.call_args.kwargs['json']['response_format']=={'type':'json_object'}

@pytest.mark.parametrize('need, good_name, good_desc, wrong_name, wrong_desc', [
    ('Управление задачами команды', 'Weeek — задачи на 1 пользователя',
     'планирование задач сотрудников', 'Инженерный PLM', 'проектно-сметная документация'),
    ('CRM для менеджеров', 'ELMA365 CRM', 'работа с клиентами и продажами',
     'ROSA Virtualization', 'виртуализация серверов'),
    ('Электронный документооборот', 'ЭТЛАС — электронный документооборот',
     'основная лицензия СЭД', 'OCR Plug-in', 'сканирование изображений'),
])
def test_three_functional_classes_with_same_contract(tmp_path, need, good_name, good_desc,
                                                     wrong_name, wrong_desc):
    db=tmp_path/'catalog.sqlite'
    with sqlite3.connect(db) as cn:
        cn.execute('CREATE TABLE offers(offer_id TEXT, name TEXT, category_name TEXT, description TEXT)')
        cn.executemany('INSERT INTO offers VALUES(?,?,?,?)', [
            ('1',good_name,'ПО',good_desc), ('2',wrong_name,'ПО',wrong_desc),
        ])
    it=IntentResult(original_query=need,segment='business',intent_summary=need,
                    category='ПО',product_type=need,brand='',constraints=['8 сотрудников'],
                    search_queries=[need])
    candidates=[{'offer_id':'1','name':good_name,'category':'ПО','checks':{}},
                {'offer_id':'2','name':wrong_name,'category':'ПО','checks':{}}]
    grades={'grades':{
        '1':{'functional_fit':3,'role':'core','evidence_quote':good_name,
             'reason':'Основное функциональное назначение'},
        '2':{'functional_fit':0,'role':'unrelated','evidence_quote':wrong_name,
             'reason':'Посторонний товарный класс'},
    }}
    got=rerank_quality(it,{'candidates':candidates},db=db,
                       grader=lambda _:(grades, {'total_tokens':25}))
    assert got['complete'] is True
    assert [x['offer_id'] for x in got['primary']]==['1']
    assert [x['offer_id'] for x in got['rejected']]==['2']
    assert [x['offer_id'] for x in choose_for_display(got)]==['1']
