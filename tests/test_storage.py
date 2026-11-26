"""Tests for the Streamlit demo's local search-event analytics."""
from types import SimpleNamespace

from storage import get_metrics, log_search, recent_events, top_queries, unmet_queries


def answer(query: str, primary: int, fallback: bool = False):
    return SimpleNamespace(
        query=query,
        interpreted_query=query,
        segment='business',
        products=[{'name': f'p{i}'} for i in range(primary)],
        alternatives=[], related=[], elapsed_seconds=2.1,
        usage={'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120},
        steps=[{'action': 'llm_fallback'}] if fallback else [{'action': 'interpret'}],
    )


def test_log_and_metrics(tmp_path):
    path = tmp_path / 'search_events.sqlite'
    log_search(answer('microsoft 365', 4), 'deepseek', path)
    m = get_metrics(path)
    assert m['searches'] == 1
    assert m['zero_result'] == 0
    assert m['no_primary'] == 0
    assert m['tokens'] == 120
    assert m['avg_seconds'] == 2.1
    assert top_queries(path)[0]['query'] == 'microsoft 365'
    assert recent_events(path)[0]['provider'] == 'deepseek'


def test_unmet_demand_and_fallback(tmp_path):
    path = tmp_path / 'search_events.sqlite'
    log_search(answer('несуществующее решение', 0, True), 'deepseek', path)
    m = get_metrics(path)
    assert m['zero_result'] == 1
    assert m['no_primary'] == 1
    assert m['llm_fallbacks'] == 1
    assert unmet_queries(path)[0]['query'] == 'несуществующее решение'
