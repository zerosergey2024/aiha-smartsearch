"""Create a minimal, reproducible source-only VPS bundle from application imports.

Deliberately excludes experimental benchmarks, tests, databases, models, secrets,
data, caches and existing public app.py. Does not delete local files.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ENTRYPOINTS=('app_quality',)
INCLUDED_STATIC=(
    'requirements-server.txt', 'requirements-e5.txt',
    'deploy/preflight_rc.py', 'deploy/smartsearch-rc.service',
    'README_STAGE13_CLEANUP.md',
)

def module_closure(root: Path = ROOT) -> tuple[str,...]:
    modules={p.stem:p for p in root.glob('*.py')}
    selected=set(); stack=list(ENTRYPOINTS)
    while stack:
        name=stack.pop()
        if name in selected: continue
        if name not in modules: raise RuntimeError(f'Missing local import: {name}')
        selected.add(name)
        tree=ast.parse(modules[name].read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                for spec in node.names:
                    if spec.name.split('.')[0] in modules:
                        stack.append(spec.name.split('.')[0])
            elif isinstance(node,ast.ImportFrom) and node.module:
                dep=node.module.split('.')[0]
                if dep in modules: stack.append(dep)
    return tuple(sorted(selected))

def build(root: Path, destination: Path) -> dict:
    root=Path(root); destination=Path(destination)
    modules=module_closure(root)
    names=sorted([f'{m}.py' for m in modules] + list(INCLUDED_STATIC))
    if any('/data/' in x or '/tests/' in x or x.startswith('data/')
           or x.startswith('tests/') or x.startswith('app.py') for x in names):
        raise ValueError('Unsafe runtime file in distribution')
    files={name:(root/name).read_bytes() for name in names}
    fingerprints={name:hashlib.sha256(value).hexdigest() for name,value in files.items()}
    manifest={'schema':1,'entrypoint':'app_quality.py',
              'modules':list(modules),'files_sha256':fingerprints}
    files['RELEASE_CONTENTS.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    destination.parent.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for name,value in sorted(files.items()):
            z.writestr(name,value)
    return {'files':len(files),'modules':len(modules),'bytes':destination.stat().st_size}

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=Path('AIha_SmartSearch_VPS_slim_stage13.zip'))
    args=ap.parse_args()
    print(json.dumps(build(ROOT,args.output),ensure_ascii=False,indent=2))
