"""Server/NAS role guard: no software-only SKU promoted as physical storage."""

from intent import IntentResult
from semantic_pilot import _primary_candidate
from quality_runtime import _gate_discovery
from consultant_addons import _adjacent_needs


def need(original, category='Серверы и системы хранения для бизнеса', summary=None):
    return IntentResult(
        original_query=original, category=category, product_type=category,
        intent_summary=summary or original, segment='business', brand='',
        constraints=['20 сотрудников', 'локальное размещение в офисе',
                     'общий доступ к файлам', 'резервное копирование'],
        search_queries=['NAS', 'файловое хранилище'])


def test_local_storage_appliance_is_primary_not_its_backup_licences():
    intent=need('Нужен сервер для 20 сотрудников, хранить документы в офисе, общий доступ')
    assert _primary_candidate('TerraMaster T9-500 Pro tower NAS RAID',
                              'Сетевые хранилища (NAS)', intent)
    assert not _primary_candidate('StarWind SAN & NAS (лицензия One-Year Premium per TB)',
                                  'Программное обеспечение для резервного копирования', intent)
    assert not _primary_candidate('Arcserve Backup 16.5 Windows NDMP NAS Option',
                                  'Программное обеспечение для резервного копирования', intent)
    assert not _primary_candidate('Bacula Enterprise Nas Backup Edition (лицензии)',
                                  'Программное обеспечение для резервного копирования', intent)


def test_server_hardware_need_excludes_server_software():
    intent=need('сервер', category='серверное оборудование', summary='Нужен физический стоечный сервер')
    assert _primary_candidate('Сервер INFERIT RS108 2x800W', 'Rack-серверы', intent)
    assert not _primary_candidate('Windows Server лицензия 16 core',
                                  'Программное обеспечение для серверов', intent)


def test_explicit_software_request_not_misclassified_as_appliance():
    intent=need('Нужно программное обеспечение для резервного копирования NAS')
    assert _primary_candidate('Bacula Enterprise NAS Backup Edition (лицензии)',
                              'Программное обеспечение для резервного копирования', intent)


def test_normal_and_fallback_purpose_gate_are_identical():
    intent=need('Нужен файловый сервер для 20 сотрудников, размещение в офисе')
    rows=[{'offer_id':'nas','name':'TerraMaster T9-500 tower NAS','category':'Сетевые хранилища (NAS)','source':'E5'},
          {'offer_id':'arc','name':'Arcserve Backup NDMP NAS Option','category':'ПО для резервного копирования','source':'E5'}]
    result,excluded=_gate_discovery(intent, {'candidates':rows})
    assert excluded==1
    assert [row['offer_id'] for row in result['candidates']]==['nas']


def test_hardware_upsell_waits_for_electrical_and_storage_compatibility():
    intent=need('Нужен локальный сервер, общий доступ к документам в офисе')
    assert _adjacent_needs(intent.to_dict())==()
    assert _adjacent_needs({'category':'серверное оборудование',
                            'product_type':'rack сервер',
                            'intent_summary':'Физический сервер',
                            'original_query':'сервер'})==()


def test_document_workflow_and_team_addons_unchanged():
    assert len(_adjacent_needs({'category':'СЭД / документооборот',
        'product_type':'Электронный документооборот',
        'intent_summary':'Согласовать договоры',
        'original_query':'Согласовать документы'}))==2
    assert len(_adjacent_needs({'category':'управление задачами команды',
        'product_type':'программа для задач',
        'intent_summary':'Распределение задач сотрудникам',
        'original_query':'Нужна система задач для сотрудников'}))==2
