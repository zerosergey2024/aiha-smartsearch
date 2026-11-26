from quota import reserve_llm_call


def test_quota_is_strict_and_resets_each_day(tmp_path):
    db = tmp_path / 'q.sqlite'
    assert reserve_llm_call(2, db, '2026-11-26') is True
    assert reserve_llm_call(2, db, '2026-11-26') is True
    assert reserve_llm_call(2, db, '2026-11-26') is False
    assert reserve_llm_call(2, db, '2026-11-27') is True


def test_zero_budget(tmp_path):
    assert reserve_llm_call(0, tmp_path / 'q.sqlite') is False
