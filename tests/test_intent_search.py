from pathlib import Path
import pytest
from intent import IntentResult
from intent_search import _classify_constraints, discover_candidates


def sample_intent():
    return IntentResult(
        original_query='У всех Windows, лицензия нужна на год', segment='business',
        intent_summary='Защита рабочих компьютеров от вирусов', category='Антивирусное ПО',
        product_type='Антивирусное ПО для рабочих станций', brand='',
        constraints=['15 компьютеров', 'Windows', '1 год'],
        search_queries=['Антивирусное ПО для Windows рабочих станций',
                        'Годовая лицензия антивируса для 15 компьютеров Windows'],
        clarification_question='Нужна ли централизованная защита?',
        provider='ollama', model='phi4-mini:latest', usage={'total_tokens':782},
    )


def test_constraint_checks_are_not_unverified_claims():
    checks = _classify_constraints('Антивирус для компьютеров', ['15 компьютеров', 'Windows', '1 год'])
    assert all('не подтверждено' in x for x in checks.values())


def test_explicit_incompatible_term_is_flagged():
    checks = _classify_constraints('Подписка на 2 года', ['1 год'])
    assert 'противоречие' in checks['1 год']


def test_missing_database_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_candidates(sample_intent(), tmp_path/'missing.sqlite')


def test_catalog_discovery_real_db():
    db = Path(__file__).resolve().parents[1] / 'data/catalog.sqlite'
    if not db.is_file():
        pytest.skip('Каталог отсутствует: импортируйте XML')
    result = discover_candidates(sample_intent(), db, top=6)
    assert result['candidates']
    assert any('антивирус' in row['category'].casefold() for row in result['candidates'])
    assert all(row['url'].startswith('https://store.softline.ru/') for row in result['candidates'])
    assert all('15 компьютеров' in row['checks'] for row in result['candidates'])
    assert any('Антивирус' in c['name'] for c in result['categories_examined'])
