"""Offline tests against the organizer's actual SQLite catalog."""
from agent import run_agent
from recommendations import enrich_with_recommendations, suggest_related
from search import DEFAULT_DB


def test_office_cross_sell_even_with_four_primary():
    result = run_agent('Нужен офисный пакет для небольшой компании', db=DEFAULT_DB,
                       segment='business', provider='rules', top=4)
    assert len(result.products) == 4
    enrich_with_recommendations(result, db=DEFAULT_DB)
    assert result.related
    assert any('Почему' not in x['name'] for x in result.related)
    assert all(r['url'].startswith('https://store.softline.ru/') for r in result.related)
    assert all(r.get('reason') and r.get('basis') for r in result.related)
    assert not {x['url'] for x in result.products} & {x['url'] for x in result.related}
    assert any(x['action'] == 'recommend_catalog' for x in result.steps)


def test_astra_no_unsupported_pseudo_license():
    result = run_agent('astra linux', db=DEFAULT_DB, provider='rules', top=4)
    enrich_with_recommendations(result, db=DEFAULT_DB)
    for p in result.related:
        if 'техподдержк' in p.get('reason', ''):
            assert 'сертификат' in p['reason'].casefold()


def test_unrelated_query_has_no_forced_cross_sell():
    items = suggest_related('неизвестный абстрактный товар', '', [], db=DEFAULT_DB)
    assert items == []
