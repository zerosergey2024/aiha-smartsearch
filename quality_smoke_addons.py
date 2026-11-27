"""Offline cross-sell smoke test: no Ollama, E5, DeepSeek or API keys needed.

Usage: python quality_smoke_addons.py
"""
from __future__ import annotations

from consultant_addons import suggest_addons
from search import DEFAULT_DB

QUERY = ('Нужна программа для распределения задач между сотрудниками, '
         'контроля сроков и статусов выполнения. Руководитель должен видеть, '
         'кто за что отвечает и какие задачи просрочены.')


def main() -> None:
    intent = {
        'original_query': QUERY,
        'intent_summary': 'Нужна программа управления проектами B2B',
        'category': 'программное обеспечение управления проектами',
        'product_type': 'Управление проектами',
    }
    main_results = [{'offer_id': '448892', 'name': 'Weeek (задачи), Lite'}]
    result = suggest_addons(intent, main_results, db=DEFAULT_DB, limit=2)
    print('Сопутствующие предложения в Softline:', len(result))
    for i, item in enumerate(result, 1):
        print(f"\n{i}. {item['need']}: {item['name']}")
        print('   offer_id:', item['offer_id'])
        print('   price_rub:', item['price_rub'])
        print('   url:', item['url'])
        print('   why:', item['reason'])
    if len(result) != 2 or not all(item['url'].startswith('https://store.softline.ru/')
                                   and item['available_in_feed']
                                   and item['price_rub'] > 0 for item in result):
        raise SystemExit('Проверка завершилась неуспешно. Проверьте актуальную версию каталога.')
    print('\nOK: Найдены две реальные позиции; это опциональные товары, не доказанная совместимость.')


if __name__ == '__main__':
    main()
