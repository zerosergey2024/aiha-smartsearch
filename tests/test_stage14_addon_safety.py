"""Pre-publication safety checks: cross-sell must be a sellable base SKU."""
from pathlib import Path
import sqlite3

from consultant_addons import _BACKUP, _PDF, _candidate_rank, _adjacent_needs, suggest_addons


DOC_INTENT = {
    'original_query': 'Нужна система согласования договоров для 15 сотрудников с внешними контрагентами',
    'intent_summary': 'Электронный документооборот и согласование договоров',
    'category': 'СЭД / системы электронного документооборота и согласования',
    'product_type': 'система электронного документооборота',
}
MAIN = [{'offer_id': 'main-1', 'name': 'Conteq DocSpace'}]


def test_old_handy_backup_upgrade_is_never_an_independent_addon():
    name = 'Новософт Handy Backup (обновления версии Standard с 3.0-7.21 до версии 8), стоимость 1 лицензии'
    assert _candidate_rank(name, _BACKUP) == -100


def test_other_renewal_support_and_upgrade_forms_are_rejected():
    samples = [
        'PDF Pro обновление лицензии до версии 8',
        'Handy Backup продление подписки',
        'Acronis Backup Upgrade for Standard',
        'Резервное копирование: техническая поддержка на 1 год',
        'Handy Backup переход на новую версию',
    ]
    assert all(_candidate_rank(x, _BACKUP) == -100 or
               _candidate_rank(x, _PDF) == -100 for x in samples)
    assert _candidate_rank('Новософт Handy Backup Standard новая лицензия на 1 ПК', _BACKUP) > -3


def test_pdf_and_backup_use_neutral_purpose_specific_language():
    plans = _adjacent_needs(DOC_INTENT)
    assert [p.need for p in plans] == ['Работа с PDF-документами', 'Резервное копирование рабочих файлов']
    for plan in plans:
        assert 'антивирус' not in plan.reason.casefold()
        assert 'офисный пакет' not in plan.reason.casefold()
    assert _candidate_rank('Неизвестный редактор документов', _PDF) == -100
    assert _candidate_rank('ПО для бухгалтерии', _BACKUP) == -100


def _fake_db(path: Path, *, include_full: bool = True) -> Path:
    with sqlite3.connect(path) as con:
        con.execute('''CREATE TABLE offers(offer_id TEXT, group_id TEXT, name TEXT,
                     category_name TEXT, vendor TEXT, url TEXT, price REAL, available INTEGER)''')
        items = [
            ('pdf-1', 'pdf', 'PDF Commander Бизнес (подписка 1 год)',
             _PDF.category, 'AMS', 'https://store.softline.ru/pdf/sample/', 2380, 1),
            ('backup-upgrade', 'upgrade', 'Handy Backup (обновления версии Standard с 3.0 до версии 8)',
             _BACKUP.category, 'Новософт', 'https://store.softline.ru/backup/upgrade/', 869, 1),
        ]
        if include_full:
            items.append(('backup-base', 'base', 'Handy Backup Standard полная лицензия 1 ПК',
                          _BACKUP.category, 'Новософт', 'https://store.softline.ru/backup/base/', 3900, 1))
        con.executemany('INSERT INTO offers VALUES(?,?,?,?,?,?,?,?)', items)
    return path


def test_picks_standalone_backup_over_cheaper_upgrade(tmp_path):
    db = _fake_db(tmp_path / 'catalog.sqlite')
    results = suggest_addons(DOC_INTENT, MAIN, db=db)
    assert [r['offer_id'] for r in results] == ['pdf-1', 'backup-base']
    assert all('антивирус' not in r['reason'].casefold() for r in results)


def test_omits_backup_when_only_upgrade_available(tmp_path):
    db = _fake_db(tmp_path / 'catalog.sqlite', include_full=False)
    results = suggest_addons(DOC_INTENT, MAIN, db=db)
    assert [r['offer_id'] for r in results] == ['pdf-1']
