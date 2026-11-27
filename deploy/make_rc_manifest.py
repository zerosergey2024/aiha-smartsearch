"""On the Windows development machine, create checksums for EXACT catalog + E5 index.

This contains no API credentials; transfer it to VPS RC and compare hashes.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',type=Path,default=Path('data/catalog.sqlite'))
    p.add_argument('--index',type=Path,default=Path('data/e5_families.npz'))
    p.add_argument('--output',type=Path,default=Path('data/rc_integrity.json'))
    args=p.parse_args()
    from semantic_index import load_index
    idx=load_index(args.index,args.db)
    if idx['manifest'].get('partial_index'):
        raise ValueError('Неполный E5-индекс недопустим для RC')
    out={'schema':1,'catalog_sha256':sha256(args.db),
         'e5_index_sha256':sha256(args.index),
         'db_signature':idx['manifest']['db_signature'],
         'family_count':idx['manifest']['family_count'],
         'model':idx['manifest']['model']}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k != 'catalog_sha256' and k != 'e5_index_sha256'},ensure_ascii=False,indent=2))
    print('SHA256 зафиксированы в',args.output)

if __name__=='__main__':main()
