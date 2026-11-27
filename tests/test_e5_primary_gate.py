"""Product-role quality tests; deterministic and does not download the E5 model."""
from intent import IntentResult
from intent_search import _ancillary_title
from semantic_pilot import _primary_candidate, _select_offer
import sqlite3


def intent(category='Офисный пакет', product='Офисный пакет', queries=()):
    return IntentResult(original_query='Требуется программа для работы',
                        segment='business', intent_summary=category, category=category,
                        product_type=product, brand='', constraints=[],
                        search_queries=list(queries))


def test_edms_additional_modules_are_not_primary_software():
    name = 'AtlasSoft Электронный документооборот ЭТЛАС, Дополнительные Модули (серверная лицензия), Редактор маршрутов'
    assert _ancillary_title(name)
    assert not _primary_candidate(name, 'Программное обеспечение для ведения дел',
                                  intent('Электронный документооборот','СЭД'))


def test_edms_base_licence_is_preserved():
    assert _primary_candidate('SLSoft Цитрос СЭД (лицензия), на 25 пользователей',
                              'Программное обеспечение для работы с документами',
                              intent('Электронный документооборот','СЭД'))


def test_office_accessory_is_not_office_suite():
    assert not _primary_candidate('Avision ASSY, ADF PICKUP RLR для AD120/AM30',
                                  'Аксессуары к офисной технике',
                                  intent('Офисные пакеты программ','Офисный пакет'))


def test_explicit_accessory_request_is_not_blocked():
    assert _primary_candidate('Avision ASSY, ADF PICKUP RLR для AD120/AM30',
                              'Аксессуары к офисной технике',
                              intent('Аксессуары к офисной технике','Аксессуары'))


def test_spare_part_request_is_preserved():
    assert _primary_candidate('Avision ASSY, ADF PICKUP RLR для AD120/AM30',
                              'Аксессуары к офисной технике',
                              intent('Комплектующие для сканеров', 'Ролик подачи бумаги для сканера'))


def test_training_simulator_not_substituted_for_task_manager():
    need = intent('Программное обеспечение для управления проектами',
                  'Система управления проектами', ('управление задачами команды',))
    assert not _primary_candidate('CRMM Тариф Simulator, на 1 год',
                                  'Программное обеспечение для управления проектами', need)
    assert not _primary_candidate('CRMM Тариф Teach Version, на 1 год',
                                  'Программное обеспечение для управления проектами', need)
    assert _primary_candidate('Простой Софт Управление проектами (лицензия)',
                              'Программное обеспечение для ведения дел', need)


def test_real_simulator_query_is_allowed():
    assert _primary_candidate('CRMM Тариф Simulator, на 1 год',
                              'Программное обеспечение для управления проектами',
                              intent('Тренажеры','Симулятор управления проектами'))


def test_group_choice_ignores_addon_even_when_available(tmp_path):
    db = tmp_path / 'data.db'
    with sqlite3.connect(db) as c:
        c.execute('''CREATE TABLE offers (offer_id TEXT, group_id TEXT, name TEXT,
                     category_name TEXT, vendor TEXT, url TEXT, price REAL, available INTEGER)''')
        c.executemany('INSERT INTO offers VALUES(?,?,?,?,?,?,?,?)', [
          ('x1','f','AtlasSoft Электронный документооборот, Дополнительные Модули',
           'Программное обеспечение для работы с документами','Vendor','https://store.softline.ru/a',100,1),
          ('x2','f','AtlasSoft Электронный документооборот СЭД, лицензия базовая',
           'Программное обеспечение для работы с документами','Vendor','https://store.softline.ru/b',200,1)
        ])
        c.row_factory = sqlite3.Row
        chosen = _select_offer(c, {'key':'g:f'}, intent('Электронный документооборот','СЭД'))
    assert chosen is not None
    assert chosen['offer_id'] == 'x2'


def test_hybrid_uses_e5_when_lexical_list_contains_wrong_accessories(monkeypatch):
    import semantic_pilot
    need = intent('Офисные пакеты программ','Офисный пакет')
    wrong = [{'offer_id': str(i), 'name': 'Avision Roller',
              'category': 'Аксессуары к офисной технике'} for i in range(4)]
    correct = {'offer_id': '5', 'name': 'Офисный пакет полная лицензия',
               'category': 'Офисные пакеты программ Microsoft Office'}
    calls = []
    monkeypatch.setattr(semantic_pilot, 'discover_candidates',
                        lambda *args, **kwargs: {'intent': need.to_dict(),
                                                 'categories_examined': [],
                                                 'query_attempts': [],
                                                 'candidates': wrong})
    def fake_semantic(*args, **kwargs):
        calls.append(True)
        return {'intent': need.to_dict(), 'categories_examined': [],
                'query_attempts': [], 'candidates': [correct], 'disclaimer': ''}
    monkeypatch.setattr(semantic_pilot, 'discover_semantic', fake_semantic)
    got = semantic_pilot.discover_hybrid(need, top=4)
    assert calls
    assert [x['offer_id'] for x in got['candidates']] == ['5']
