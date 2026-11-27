"""E5 pipeline tests with a deterministic encoder: no model download/API."""
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from intent import IntentResult
from semantic_index import build_index, load_index
from semantic_pilot import discover_semantic, _query_texts


class FakeE5:
    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            low = text.lower()
            vector = np.array([
                int('crm' in low or 'клиент' in low),
                int('резерв' in low or 'backup' in low),
                int('виртуализац' in low or 'virtual' in low),
                int('сервер' in low),
            ], dtype=np.float32)
            if not vector.any():
                vector = np.array([0, 0, 0, 1], dtype=np.float32)
            vector /= np.linalg.norm(vector)
            rows.append(vector)
        return np.stack(rows)


@pytest.fixture
def fake_db(tmp_path):
    p = tmp_path / 'catalog.sqlite'
    with sqlite3.connect(p) as c:
        c.executescript('''
            CREATE TABLE offers (
                offer_id TEXT, group_id TEXT, name TEXT, category_name TEXT,
                vendor TEXT, url TEXT, price REAL, available INTEGER
            );
        ''')
        c.executemany('INSERT INTO offers VALUES(?,?,?,?,?,?,?,?)', [
            ('1', 'crm-family', 'ELMA365 CRM лицензия для бизнеса',
             'CRM/ERP-системы', 'ELMA', 'https://example.org/1', 500, 1),
            ('2', 'crm-family', 'ELMA365 CRM обновление',
             'CRM/ERP-системы', 'ELMA', 'https://example.org/2', 200, 1),
            ('3', 'virt-family', 'ROSA Virtualization',
             'Российская виртуализация', 'ROSA', 'https://example.org/3', 900, 1),
            ('4', 'backup-family', 'Резервное копирование данных',
             'Резервное копирование', 'Backup', 'https://example.org/4', 100, 1),
        ])
    return p


def _intent():
    return IntentResult(
        original_query='Управлять клиентами и продажами', segment='business',
        intent_summary='CRM для бизнеса', category='CRM/ERP-системы',
        product_type='CRM система', brand='', constraints=[],
        search_queries=['CRM для менеджеров'],
    )


def test_group_index_and_selection(fake_db, tmp_path):
    path = tmp_path / 'e5.npz'
    manifest = build_index(fake_db, path, model=FakeE5(), model_name='fake', batch_size=2)
    assert manifest['family_count'] == 3
    state = load_index(path, fake_db)
    got = discover_semantic(_intent(), db=fake_db, index=path, encoder=FakeE5(), index_data=state)
    assert got['candidates']
    assert got['candidates'][0]['offer_id'] == '1'
    assert all('Virtualization' not in x['name'] for x in got['candidates'])
    assert got['candidates'][0]['source'] == 'семантический E5'


def test_old_catalog_index_rejected(fake_db, tmp_path):
    path = tmp_path / 'e5.npz'
    build_index(fake_db, path, model=FakeE5(), model_name='fake', batch_size=2)
    with sqlite3.connect(fake_db) as c:
        c.execute("INSERT INTO offers VALUES('5',NULL,'Дополнительный товар','Прочее','x','',0,1)")
    with pytest.raises(ValueError, match='Каталог изменился'):
        load_index(path, fake_db)


def test_partial_index_does_not_masquerade_as_full(fake_db, tmp_path):
    path = tmp_path / 'partial.npz'
    build_index(fake_db, path, model=FakeE5(), model_name='fake', limit=1)
    with pytest.raises(ValueError, match='частичный индекс'):
        load_index(path, fake_db)


def test_e5_query_prefix():
    strings = _query_texts(_intent())
    assert strings
    assert all(s.startswith('query: ') for s in strings)
    assert len(strings) <= 4
