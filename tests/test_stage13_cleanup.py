"""Release cleaning: public privacy and unmodified semantic search contract."""
from pathlib import Path
from storage import provider_summary, log_search
from agent import AgentResult

def test_public_ui_does_not_render_raw_search_queries():
    ui=(Path(__file__).resolve().parents[1]/'app_quality.py').read_text(encoding='utf-8')
    assert 'provider_summary()' in ui
    assert 'top_queries()' not in ui
    assert 'unmet_queries()' not in ui
    assert 'recent_events()' not in ui
    assert 'run_quality_turn(' in ui
    assert 'legacy_result_as_quality(' in ui

def test_public_analytics_returns_only_aggregates(tmp_path):
    db=tmp_path/'events.sqlite'
    search=AgentResult(query='PRIVATE_CLIENT_QUERY', interpreted_query='PRIVATE_CLIENT_INTENT',
                       segment='business', products=[], related=[], steps=[], usage={},
                       elapsed_seconds=2.3)
    log_search(search,'deepseek',path=db)
    rows=provider_summary(path=db)
    assert len(rows)==1
    assert rows[0]['provider']=='deepseek'
    assert rows[0]['searches']==1
    assert rows[0]['without_primary']==1
    assert 'query' not in rows[0]
    assert 'PRIVATE_CLIENT_QUERY' not in str(rows)

def test_separate_test_and_production_app():
    root=Path(__file__).resolve().parents[1]
    assert (root/'app_quality.py').is_file()
    # A local repository may already contain the production app.py.
    # The release builder (tested separately) must exclude it from the ZIP.
    assert (root/'deploy'/'build_slim_release.py').is_file()
