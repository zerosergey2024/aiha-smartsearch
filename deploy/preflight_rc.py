"""Check staged catalog/index against local manifest, optionally fix *copy* mtime.

Do NOT run --repair-mtime on the production DB.  The DB must be inside an
independent RC directory and both SHA-256 must match before any mutation.
"""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(4*1024*1024),b''):
            h.update(part)
    return h.hexdigest()

def verify(db:Path,index:Path,manifest:Path,repair:bool=False):
    m=json.loads(manifest.read_text(encoding='utf-8'))
    if m.get('schema') != 1:raise ValueError('Неизвестная версия манифеста')
    for path,key in ((db,'catalog_sha256'),(index,'e5_index_sha256')):
        digest=sha256(path)
        if digest != m.get(key):
            raise ValueError(f'SHA256 не совпадает: {path} (ожидался {m.get(key)})')
    print('SHA256 совпали: каталог и E5-индекс')
    if repair:
        if '-rc' not in str(db.resolve().parent.parent):
            raise ValueError('--repair-mtime разрешён только для отдельной папки *-rc')
        target=int(m['db_signature']['mtime_ns'])
        stat=db.stat()
        if stat.st_size != int(m['db_signature']['size']):
            raise ValueError('Несовпадение размера каталога')
        os.utime(db, ns=(stat.st_atime_ns,target))
        print('mtime staging-копии каталога восстановлен по E5-манифесту')
    from semantic_index import load_index
    got=load_index(index,db)
    if got['manifest']['db_signature']!=m['db_signature']:
        raise ValueError('E5 manifest не совпадает с исходным каталогом')
    print('E5 индекс совместим с каталогом; товарных семейств:',len(got['rows']))
    return True

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',type=Path,default=Path('data/catalog.sqlite'))
    p.add_argument('--index',type=Path,default=Path('data/e5_families.npz'))
    p.add_argument('--manifest',type=Path,default=Path('data/rc_integrity.json'))
    p.add_argument('--repair-mtime',action='store_true')
    args=p.parse_args()
    verify(args.db,args.index,args.manifest,args.repair_mtime)
if __name__=='__main__':main()
