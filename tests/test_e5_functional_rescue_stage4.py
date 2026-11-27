"""Functional role gate and title rescue; no Ollama or E5 downloads."""
from pathlib import Path
import pytest
from consultant import compile_consultation
from intent import IntentResult
from semantic_pilot import _focus_terms, _primary_candidate, _title_focus_candidates


def need_task():
    return IntentResult(
        original_query='Как команде планировать задачи?', segment='business',
        intent_summary='Планирование задач сотрудников',
        category='Программное обеспечение для управления проектами',
        product_type='Система управления проектами', brand='',
        constraints=[], search_queries=['управление задачами команды', 'планирование проектов'],
    )


def need_docs():
    return IntentResult(
        original_query='Согласовать договоры и документы', segment='business',
        intent_summary='Электронный документооборот',
        category='Электронный документооборот', product_type='СЭД', brand='',
        constraints=[], search_queries=['электронный документооборот', 'система СЭД'],
    )


def test_functional_prefix_reaches_worksheet_type():
    assert 'задач' in _focus_terms(need_task())


def test_plm_and_training_are_not_team_task_management():
    i = need_task()
    assert not _primary_candidate('Appius-PLM Управление жизненным циклом изделия: управление проектами',
                                  'Программы для машиностроения', i)
    assert not _primary_candidate('CRMM Тариф Create Version, на 1 год',
                                  'Программное обеспечение для управления проектами', i)
    assert not _primary_candidate('Экзамен-Медиа Математика: текстовые задачи',
                                  'Обучающие программы', i)
    assert _primary_candidate('Система управления задачами на 10 пользователей',
                              'Программное обеспечение для управления бизнесом', i)


def test_edms_is_not_ocr_or_electronic_archive():
    i = need_docs()
    assert not _primary_candidate('Websio Documents Scan and OCR, Plug-in SMB 20',
                                  'Программное обеспечение для работы с документами', i)
    assert not _primary_candidate('AtlasSoft Электронный архив ЭТЛАС, Стандарт',
                                  'Программное обеспечение для работы с документами', i)
    assert _primary_candidate('Conteq Электронный документооборот DocSpace (лицензия)',
                              'Программное обеспечение для работы с документами', i)


def test_explicit_engineering_project_need_not_blocked():
    i = need_task()
    i.search_queries = ['система PLM для конструкторов', 'управление проектами в машиностроении']
    i.product_type = 'PLM управление проектами и задачами в машиностроении'
    assert _primary_candidate('Appius-PLM Управление жизненным циклом изделия, PLM: управление проектами',
                              'Программы для машиностроения', i)


def test_real_catalog_weeeek_tasks_discoverable_and_consultable():
    db = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
    if not db.is_file():
        pytest.skip('Требуется исходный SQLite-каталог')
    i = need_task()
    found = _title_focus_candidates(i, db, top=10)
    tasks = [p for p in found if 'Weeek' in p['name'] and 'задачи' in p['name']]
    assert tasks, 'FTS должен находить SKU задач в общей группе Weeek'
    assert not any('Appius-PLM' in p['name'] or 'Тариф Simulator' in p['name'] for p in found)
    compiled = compile_consultation({'intent': i.to_dict(), 'candidates': tasks[:1]}, db=db)
    assert compiled['main_results']
    assert 'задачи' in compiled['main_results'][0]['name']
