"""Run from repository root: python -m pytest -q"""
from agent import run_agent
from search import DEFAULT_DB


def test_office_results_separate_alternatives():
    a = run_agent('Microsoft Office для дома и бизнеса', top=4)
    assert a.products
    assert 'для дома и бизнеса' in a.products[0]['name'].casefold()
    assert len(a.products) + len(a.alternatives) + len(a.related) == 4
    assert all(item['url'].startswith('https://store.softline.ru/')
               for item in a.products + a.alternatives + a.related)


def test_server_means_hardware():
    a = run_agent('сервер', top=4)
    assert len(a.products) == 4
    assert all('сервер' in x['category'].casefold() for x in a.products)


def test_business_365_excludes_family_and_addons():
    a = run_agent('365', top=4, segment='business')
    assert len(a.products) == 4
    assert all('для семьи' not in p['name'].casefold() for p in a.products)
    assert all('advanced compliance' not in p['name'].casefold() for p in a.products)
    assert len([s for s in a.steps if s['action'] == 'catalog_search']) >= 2


def test_astra_related_is_not_own_os():
    a = run_agent('astra linux', top=4)
    assert a.products and a.products[0]['name'].casefold().startswith('astra linux')
    assert all('astra linux' not in p['name'].casefold() or
               not p['name'].casefold().startswith('astra linux') for p in a.related)
    assert not any(p['offer_id'].startswith('fictional') for p in a.products + a.related)


def test_input_validation():
    import pytest
    with pytest.raises(ValueError):
        run_agent('')
    with pytest.raises(ValueError):
        run_agent('test', top=1000)


def test_no_database_error(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        run_agent('сервер', db=tmp_path / 'missing.sqlite')
