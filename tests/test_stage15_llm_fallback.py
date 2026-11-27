"""Vendor-neutral fail-closed classification in the no-LLM path."""
from unittest.mock import patch
from pathlib import Path

from quality_runtime import _fallback_intent, _fallback_retrieval_intent, legacy_result_as_quality
from semantic_pilot import _primary_candidate


def test_doc_workflow_without_keyword_sed():
    i = _fallback_retrieval_intent(_fallback_intent('Нужна система для электронного согласования договоров и внутренних документов. Сотрудники должны видеть этапы и ответственных.'))
    assert 'документооборот' in i.product_type
    assert i.provider == 'rules'
    assert 'без LLM' in i.intent_summary
    assert not _primary_candidate('AMS Software Фото на документы', 'Программы для обработки цифрового фото', i)
    assert not _primary_candidate('AtlasSoft Электронный архив ЭТЛАС', 'Программное обеспечение для работы с документами', i)
    assert not _primary_candidate('Sign.Me Сайн.Клик (базовый)', 'Программное обеспечение для работы с документами', i)
    assert _primary_candidate('Conteq Электронный документооборот DocSpace', 'Программное обеспечение для работы с документами', i)
    assert _primary_candidate('SLSoft Цитрос СЭД', 'Программное обеспечение для работы с документами', i)


def test_already_named_workflow():
    i = _fallback_retrieval_intent(_fallback_intent('Нужен документооборот для предприятия'))
    assert i.category.startswith('СЭД')


def test_no_invented_class():
    i = _fallback_retrieval_intent(_fallback_intent('Нужна программа для подготовки фотографий на документы'))
    assert i.category == ''


def test_team_tasks_and_crm():
    t = _fallback_retrieval_intent(_fallback_intent('Нужна программа для задач сотрудников, контроля сроков и ответственных'))
    assert 'задач' in t.category
    crm = _fallback_retrieval_intent(_fallback_intent('Нужно учитывать клиентов, заявки и продажи'))
    assert crm.product_type == 'CRM-система'


def test_full_fallback_gate_is_same_as_main():
    q = 'Нужна система электронного согласования договоров и документов'
    candidates = [
        {'offer_id': '1','name': 'AMS Software Фото на документы', 'category': 'Программы для обработки цифрового фото', 'source':'FTS5'},
        {'offer_id': '2','name': 'Conteq Электронный документооборот DocSpace', 'category': 'Программное обеспечение для работы с документами', 'source':'E5'},
        {'offer_id': '3','name': 'AtlasSoft Электронный архив', 'category': 'Программное обеспечение для работы с документами', 'source':'FTS5'},
    ]
    disc = {'candidates': candidates}
    consulted = {'main_results':[candidates[1]], 'comparison':[], 'recommendation':'Требуется уточнение'}
    with patch('quality_runtime.discover_candidates', return_value=disc), \
         patch('quality_runtime.compile_consultation', return_value=consulted), \
         patch('quality_runtime.suggest_addons', return_value=[]):
        res = legacy_result_as_quality(q, segment='business', index=Path('/tmp/doesnotexist'))
    result_names = [r['name'] for r in res['discovery']['candidates']]
    assert result_names == ['Conteq Электронный документооборот DocSpace']
    assert res['quality']['source_candidate_count'] == 1
    assert res['quality']['purpose_gate_excluded'] == 2


def test_short_followup_reuses_context():
    i = _fallback_retrieval_intent(_fallback_intent('15 сотрудников', turns=[{'query':'Нужна система для согласования договоров и документов'}]))
    assert 'документооборот' in i.product_type


def test_public_fallback_does_not_claim_llm_classification():
    user_intent = _fallback_intent("Нужна система согласования договоров и документов")
    assert user_intent.category == ""
    assert user_intent.provider == "fallback"
    internal = _fallback_retrieval_intent(user_intent)
    assert "документооборот" in internal.product_type
    assert internal.provider == "rules"
