import importlib.util
import io, json, zipfile
from pathlib import Path

def _builder():
    path=Path(__file__).resolve().parents[1]/'deploy'/'build_slim_release.py'
    spec=importlib.util.spec_from_file_location('release13_builder',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

def test_production_module_closure():
    b=_builder(); modules=b.module_closure()
    assert 'app_quality' in modules
    assert 'quality_runtime' in modules
    assert 'quality_reranker' in modules
    assert 'semantic_pilot' in modules
    assert 'semantic_index' in modules
    assert 'consultant_addons' in modules
    assert 'app_local_consultant' not in modules
    assert 'quality_benchmark' not in modules

def test_release_zip_reproducible_and_clean(tmp_path):
    b=_builder(); root=Path(__file__).resolve().parents[1]
    target=tmp_path/'slim.zip'; result=b.build(root,target)
    assert result['modules']>=14
    with zipfile.ZipFile(target) as z:
        names=set(z.namelist())
        assert 'app_quality.py' in names
        assert 'app.py' not in names
        assert 'tests/test_agent.py' not in names
        assert 'data/catalog.sqlite' not in names
        assert 'data/e5_families.npz' not in names
        assert not any('.env' in name or '__pycache__' in name or name.endswith('.pyc') for name in names)
        assert all(name.endswith(('.py','.json','.md','.txt','.service')) for name in names)
        m=json.loads(z.read('RELEASE_CONTENTS.json'))
        import hashlib
        for name,digest in m['files_sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
