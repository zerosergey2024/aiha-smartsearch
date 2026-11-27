"""Stage 16 guardrails: CRM companion modules and legal-signature uncertainty."""
from pathlib import Path
from intent import IntentResult
from semantic_pilot import _primary_candidate
from quality_runtime import _document_signature_unverified, _gate_discovery


def need(original, category='CRM-система', constraints=None):
    return IntentResult(original_query=original, category=category, product_type=category,
                        intent_summary=original, segment='business', brand='',
                        constraints=constraints or [], search_queries=[category])


def test_calendar_and_reminder_are_not_standalone_crm():
    intent=need('Восемь менеджеров по продажам хотят CRM для сделок')
    assert not _primary_candidate('c360 Reminder for Microsoft Dynamics CRM (лицензия)',
                                  'CRM/ERP-системы', intent)
    assert not _primary_candidate('c360 Group Calendar for Microsoft Dynamics CRM',
                                  'CRM/ERP-системы', intent)
    assert _primary_candidate('MondayCom Monday CRM (seat/month), Pro',
                              'Программное обеспечение для управления бизнесом', intent)
    assert _primary_candidate('Мегаплан Crm: Клиенты и продажи, 10 лицензий',
                              'CRM/ERP-системы', intent)


def test_crm_gate_same_in_fallback():
    intent=need('Управлять клиентами и продажами нужна CRM')
    disc={'candidates':[{'name':'c360 Reminder for Microsoft Dynamics CRM',
                         'category':'CRM/ERP-системы', 'source':'E5', 'offer_id':'bad'},
                        {'name':'ELMA365 CRM - пользователь',
                         'category':'CRM/ERP-системы', 'source':'E5', 'offer_id':'good'}]}
    safe,excluded=_gate_discovery(intent,disc)
    assert excluded==1
    assert [x['offer_id'] for x in safe['candidates']]==['good']


def test_legal_signature_shows_unverified_not_main():
    intent=need('Нужны согласование договоров и юридически значимая электронная подпись',
                'СЭД / документооборот', ['15 пользователей','ЭЦП для внешних контрагентов'])
    pool=[{'name':'Conteq Электронный документооборот DocSpace',
           'category':'ПО для работы с документами','offer_id':'1',
           'url':'https://store.softline.ru/example1'},
          {'name':'SLSoft Цитрос СЭД (лицензия)',
           'category':'ПО для работы с документами','offer_id':'2',
           'url':'https://store.softline.ru/example2'},
          {'name':'AMS Software Фото на документы',
           'category':'Фото','offer_id':'3'},
          {'name':'Сервис подписи для документов','category':'ПО','offer_id':'4'}]
    result=_document_signature_unverified(intent,pool,
                                          {'complete':True,'fallback':False,'primary':[]})
    assert [x['offer_id'] for x in result]==['1','2']
    assert all('functional_fit' not in x for x in result)


def test_does_not_override_good_llm_recommendations_or_fallback():
    intent=need('ЭЦП и документооборот', 'СЭД')
    pool=[{'name':'Система электронного документооборота', 'offer_id':'1'}]
    assert not _document_signature_unverified(intent,pool,
        {'complete':True,'fallback':False,'primary':[{'offer_id':'1'}]})
    assert not _document_signature_unverified(intent,pool,
        {'complete':False,'fallback':True,'primary':[]})


def test_no_signature_requirement_gives_no_extra_section():
    intent=need('Нужна система согласования договоров', 'СЭД')
    assert not _document_signature_unverified(intent,
        [{'name':'Система электронного документооборота'}],
        {'complete':True,'fallback':False,'primary':[]})


def test_one_input_and_unverified_section_present():
    app=(Path(__file__).resolve().parents[1]/'app_quality.py').read_text(encoding='utf-8')
    assert app.count('st.chat_input(')==1
    assert 'unverified_signature_options' in app
    assert 'НЕ рекомендации к покупке' in app


def test_signature_diagnostic_is_wired_into_quality_output(tmp_path, monkeypatch):
    import quality_runtime as rt
    intent = need('Для 15 сотрудников электронный документооборот с ЭЦП',
                  'СЭД', ['ЭЦП для юридически значимого согласования'])
    db = tmp_path/'test.sqlite'
    db.write_bytes(b'')   # mocked retrieval and consultation; no real catalog dependency
    index = tmp_path/'test.npz'
    index.write_bytes(b'')
    candidate = {'offer_id':'s1', 'name':'Conteq Электронный документооборот DocSpace',
                 'category':'ПО для работы с документами', 'source':'E5',
                 'url':'https://store.softline.ru/example', 'checks':{}}
    discovery = {'candidates':[candidate], 'categories_examined':[], 'query_attempts':[]}
    selection = {'fallback':False,'complete':True,'primary':[],
                 'related':[], 'rejected':[candidate], 'manual_review':[],
                 'coverage':1.0, 'usage':{}, 'reason':'all graded'}
    monkeypatch.setattr(rt, 'interpret_buyer', lambda *args,**kw: intent)
    monkeypatch.setattr(rt, 'discover_hybrid', lambda *args,**kw: discovery)
    monkeypatch.setattr(rt, 'rerank_quality', lambda *args,**kw: selection)
    monkeypatch.setattr(rt, 'compile_consultation', lambda *args,**kw: {
        'main_results':[], 'comparison':[], 'recommendation':''})
    monkeypatch.setattr(rt, 'suggest_addons', lambda *args,**kw: [])
    out = rt.run_quality_turn('Документооборот с ЭЦП', provider='deepseek',
                              db=db, index=index)
    assert out['consultation']['main_results'] == []
    assert out['quality']['rerank_fallback'] is False
    assert out['quality']['unverified_signature_options'][0]['offer_id'] == 's1'
