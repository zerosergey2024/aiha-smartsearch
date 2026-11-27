"""Regression of real Phi-4 experimental errors; no external model or network."""
from intent import IntentResult
from quality_reranker import evaluate_grades, _purpose_anchor


def need(product_type, category=None):
    return IntentResult(original_query=product_type, segment='business',
                        intent_summary=product_type, category=category or product_type,
                        product_type=product_type, brand='', constraints=[],
                        search_queries=[product_type])


def check(name, description, grade, which):
    candidates = [{'offer_id':'123', 'name':name, 'checks':{}}]
    catalog = [{'id':'123', 'name':name, 'description':description}]
    groups = evaluate_grades(candidates, catalog, {'grades':{'123':grade}},
                             intent=which)
    return groups


def test_monthly_subscription_is_not_functional_evidence_for_crm():
    got=check('Weeek (лицензия CRM на 1 месяц), Business',
              'Срок действия: 1 мес.',
              {'functional_fit':2,'role':'core','evidence_quote':'Срок действия: 1 мес.',
               'reason':'Срок действия 1 месяца не соответствует требованиям'},
              need('CRM для работы с клиентами'))
    row=got['primary'][0]
    assert row['evidence_quote']=='CRM'
    assert row['evidence_origin']=='catalog_title'
    assert 'не соответствует требованиям' not in row['llm_reason']
    assert 'не соответствует требованиям' in row['raw_llm_reason']


def test_missing_model_quote_may_use_exact_catalog_task_name():
    got=check('ООО ВИИИК Weeek (задачи за 1 пользователя на 1 месяц), Lite',
              'ПО для планирования командной работы',
              {'functional_fit':3,'role':'core','evidence_quote':'',
               'reason':'управление задачами для одного пользователя'},
              need('Система управления задачами команды'))
    row=got['primary'][0]
    assert 'задач' in row['evidence_quote'].casefold()
    assert row['evidence_verified'] is True
    assert row['functional_fit']==3


def test_fabricated_quote_still_blocks_even_when_title_has_anchor():
    got=check('ELMA365 CRM (именная лицензия)', 'CRM для отдела продаж',
              {'functional_fit':3,'role':'core','evidence_quote':'облачная CRM с WhatsApp интеграцией',
               'reason':'полностью удовлетворяет требованиям'},
              need('CRM'))
    assert got['primary']==[]
    assert len(got['manual_review'])==1


def test_generic_software_does_not_inherit_missing_purpose_evidence():
    got=check('ПО для управления жизненным циклом оборудования', 'Срок действия: 1 мес.',
              {'functional_fit':3,'role':'core','evidence_quote':'Срок действия: 1 мес.',
               'reason':'основное решение'},
              need('CRM'))
    assert got['primary']==[]
    assert len(got['manual_review'])==1


def test_license_only_downgrade_remains_manual_not_auto_promoted():
    got=check('Мегаплан CRM: Бизнес, 10 лицензий', 'Управление клиентами',
              {'functional_fit':1,'role':'adjacent','evidence_quote':'10 лицензий',
               'reason':'Ограничено количеством пользователей'},
              need('CRM для восьми менеджеров'))
    assert not got['primary']
    assert got['manual_review'][0]['review_reason']=='Модель смешала назначение с тарифом или числом лицензий'


def test_sed_evidence_is_independent_of_unrequested_user_count():
    got=check('SLSoft Цитрос СЭД (лицензия до 50 пользователей)', 'Система документооборота',
              {'functional_fit':3,'role':'core','evidence_quote':'СЭД',
               'reason':'электронный документооборот'},
              need('Электронный документооборот'))
    assert [r['offer_id'] for r in got['primary']]==['123']


def test_evidence_does_not_infer_crm_from_product_general_management_name():
    source={'name':'Программная система управления средой виртуализации'}
    assert _purpose_anchor(source, need('CRM'))==''
