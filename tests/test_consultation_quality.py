"""General purchasing advice should be specific, evidence-backed and concise."""
from pathlib import Path
from consultant import _evidence_advantage, _next_buyer_question, compile_consultation
from intent import IntentResult
from intent_search import discover_candidates

DB=Path(__file__).resolve().parents[1]/'data/catalog.sqlite'


def test_known_license_quantity_and_term_described_as_benefit():
    fact={'devices':15,'months':12,'windows_client_mentioned':False}
    benefit=_evidence_advantage(fact, {'devices':15,'central_management':True}, 'Антивирусы')
    assert '15' in benefit and '1 год' in benefit
    assert 'превосход' not in benefit


def test_known_windows_and_term_are_stated_without_device_guess():
    fact={'devices':None,'months':12,'windows_client_mentioned':True}
    assert 'Windows' in _evidence_advantage(fact, {},'Антивирусы')
    assert '12' in _evidence_advantage(fact, {},'Антивирусы')


def test_central_management_not_mistaken_as_proven_benefit():
    fact={'devices':None,'months':None,'windows_client_mentioned':False,'central_management_mentioned':True}
    result=_evidence_advantage(fact, {'central_management':True}, 'Антивирусы')
    assert 'подтвержден' in result.casefold() or 'не установлено' in result
    assert 'централизованное управление обеспечено' not in result


def test_follow_up_only_unanswered_purchasing_detail():
    req={'devices':15,'central_management':True}
    question=_next_buyer_question('Нужна ли поддержка для различных ОС?',req,{})
    assert 'Windows' in question and 'Linux' in question
    req['os']='Windows'
    question=_next_buyer_question('Нужна централизованная защита?',req,{})
    assert 'локальная' in question and 'облачная' in question
    req['console_mode']='local'
    assert _next_buyer_question('Нужна локальная консоль?',req,{}) == ''


def test_full_consultation_advantages_involve_actual_catalog_properties():
    intent=IntentResult(original_query='Защитить 15 рабочих компьютеров от вирусов',
        segment='business', intent_summary='Антивирусная защита',category='Антивирусное ПО',
        product_type='Антивирус для рабочих станций', brand='',
        constraints=['15 компьютеров','Требуется централизованное управление'],
        search_queries=['корпоративный антивирус для рабочих станций'],
        clarification_question='Нужна поддержка разных операционных систем?')
    disc=discover_candidates(intent,db=DB,top=8)
    result=compile_consultation(disc,db=DB)
    assert result['comparison']
    assert any('15' in x['advantage'] or 'Windows' in x['advantage'] or 'срок лицензии' in x['advantage'] for x in result['comparison'])
    assert result['clarification_question'].startswith('На каких ОС')


def test_recommendation_does_not_assume_buyer_uses_windows():
    intent=IntentResult(original_query='Защитить 15 рабочих компьютеров от вирусов',
        segment='business', intent_summary='Антивирусная защита',category='Антивирусное ПО',
        product_type='Антивирус для рабочих станций', brand='',
        constraints=['15 компьютеров','Требуется централизованное управление'],
        search_queries=['корпоративный антивирус для рабочих станций'],
        clarification_question='Нужна ли поддержка для различных ОС?')
    rec=compile_consultation(discover_candidates(intent,db=DB,top=8),db=DB)['recommendation']
    assert 'вашей версии Windows' not in rec
    assert 'Откройте карточку товара' in rec
    assert 'количество' not in rec.split('Откройте карточку товара')[0].casefold()
