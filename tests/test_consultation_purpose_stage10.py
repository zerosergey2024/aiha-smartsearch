"""Stage 10: customer purpose is primary evidence, no false feature assertions."""
from pathlib import Path
from consultant import compile_consultation, _evidence_advantage, _next_buyer_question
from intent import IntentResult

DB = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
TASK_QUERY = ('Нужна программа для распределения задач между сотрудниками, '
              'контроля сроков и статусов выполнения. Руководитель должен видеть, '
              'кто за что отвечает и какие задачи просрочены.')


def _intent():
    return IntentResult(
        original_query=TASK_QUERY, segment='business',
        intent_summary='Нужна программа управления проектами B2B',
        category='программное обеспечение управления проектами',
        product_type='Управление проектами', brand='',
        constraints=['разделение задач','контроль сроков','статусы выполнения','глобальный вид'],
        search_queries=['программное обеспечение управления проектами'],
        clarification_question='Нужна ли централизованная система управления для этих задач?')


def _item(id_, name, category):
    return {'offer_id': id_, 'name':name, 'category': category,
            'source':'FTS5: назначение товара', 'retrieval_score':1.0}


def _consultation():
    import sqlite3
    items=[]
    with sqlite3.connect(DB) as cn:
        for id_ in ('448892','473879','520091'):
            name, category=cn.execute('select name, category_name from offers where offer_id=?',(id_,)).fetchone()
            items.append(_item(id_,name,category))
    return compile_consultation({'intent':_intent().to_dict(), 'candidates':items}, db=DB)


def test_functional_purpose_outranks_unrequested_windows_or_term():
    msg=_evidence_advantage(
        {'devices':None,'months':1,'windows_client_mentioned':True},
        {}, 'Программное обеспечение для управления бизнесом',
        'Weeek (задачи за 1 пользователя на 1 месяц), Lite',
        functional_anchor='задачи', buyer_need=TASK_QUERY)
    assert 'задач' in msg.casefold()
    assert 'Windows' not in msg
    assert 'контроля просрочек' in msg
    assert 'обеспечивает' not in msg


def test_task_workflow_question_asks_user_count_not_centralization():
    q=_next_buyer_question('Нужна ли централизованная система управления?',{},_intent().to_dict())
    assert 'Сколько сотрудников' in q


def test_task_advice_is_specific_and_not_about_incidental_os_or_term():
    if not DB.exists(): return
    result=_consultation()
    assert result['comparison']
    assert result['comparison'][0]['offer_id']=='448892'
    assert 'задач' in result['comparison'][0]['advantage'].casefold()
    assert 'Windows' not in result['comparison'][0]['advantage']
    assert 'Сколько сотрудников' in result['clarification_question']
    assert 'задач' in result['recommendation'].casefold()
    assert result['recommended_product_url'].startswith('https://store.softline.ru/')


def test_related_project_product_not_marked_as_proven_task_function():
    if not DB.exists(): return
    items=_consultation()['comparison']
    project=next(x for x in items if x['offer_id']=='473879')
    assert 'проект' in project['advantage'].casefold()
    assert 'не подтвержден' in project['advantage'].casefold()


def test_unavailable_offer_is_flagged_in_consultation():
    if not DB.exists(): return
    result=_consultation()
    row=next(x for x in result['comparison'] if x['offer_id']=='520091')
    assert not row['available_in_feed']
    assert 'доступност' in row['limitation'].casefold()
