from pathlib import Path
import importlib.util
import json
import os
import pytest

def _load(name, filename):
    path=Path(__file__).resolve().parents[1]/'deploy'/filename
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def test_ui_renames_final_metric():
    ui=(Path(__file__).resolve().parents[1]/'app_quality.py').read_text(encoding='utf-8')
    assert "'В исходной выборке'" in ui
    assert "'Подходящих предложений'" in ui
    assert 'Почему предложено это решение' in ui
    assert "'source_candidate_count': quality.get('source_candidate_count')" in ui

def test_preflight_mismatch_blocks_rebinding(tmp_path):
    p=_load('rc_preflight','preflight_rc.py')
    rc=tmp_path/'app-rc'; data=rc/'data'; data.mkdir(parents=True)
    db=data/'catalog.sqlite'; idx=data/'e5_families.npz'; manifest=data/'rc_integrity.json'
    db.write_bytes(b'catalog'); idx.write_bytes(b'index')
    manifest.write_text(json.dumps({'schema':1,'catalog_sha256':'invalid','e5_index_sha256':'invalid', 'db_signature':{'size':7,'mtime_ns':0}}),encoding='utf-8')
    before=db.stat().st_mtime_ns
    with pytest.raises(ValueError,match='SHA256'):
        p.verify(db,idx,manifest,repair=True)
    assert db.stat().st_mtime_ns==before
