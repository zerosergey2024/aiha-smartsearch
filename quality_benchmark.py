"""Independent, deterministic retrieval-quality audit for AIha SmartSearch.

This evaluates the *retrieval/consultation* stages using manually specified
buyer intents, not Phi-4 Mini's understanding or full sales suitability.
No API requests, no changes to the database.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

from consultant import compile_consultation
from intent import IntentResult
from intent_search import discover_candidates
from search import DEFAULT_DB


@dataclass(frozen=True)
class Case:
    name: str
    category: str
    product_type: str
    queries: tuple[str, ...]
    title_pattern: str
    category_pattern: str
    constraints: tuple[str, ...] = ()


CASES = (
    Case('CRM без слова в запросе', 'Система управления взаимоотношениями с клиентами (CRM)',
         'CRM система', ('CRM управление продажами', 'CRM учёт сделок'), r'crm|мегаплан', r'crm|управлени[яе] бизнесом',
         ('8 пользователей', 'Доступ через браузер без установки программы')),
    Case('Антивирус компании', 'Антивирусное ПО', 'Антивирус для рабочих станций',
         ('защита рабочих станций', 'антивирус для организации'), r'антивирус|endpoint security|dr.web|kaspersky|pro32',
         r'антивирус|защиты информации', ('15 компьютеров', '1 год')),
    Case('Резервное копирование', 'Программное обеспечение для резервного копирования',
         'Резервное копирование', ('резервное копирование файлов', 'backup'),
         r'резервн|backup|бэкап|acronis|handy backup', r'резервн'),
    Case('Удалённый доступ', 'Российские решения удаленного доступа', 'Программы удаленного доступа',
         ('удаленный доступ сотрудников', 'remote desktop'), r'удаленн|remote|rudesktop|anydesk|rms',
         r'удаленн|контроля доступа'),
    Case('Документооборот', 'Электронный документооборот', 'СЭД, система электронного документооборота',
         ('система документооборота', 'электронный документооборот'),
         r'докумен|сэд|directum|docsvision|pilot|tdms', r'документооборот|сэд'),
    Case('Офисный пакет', 'Офисные пакеты программ', 'Офисный пакет',
         ('офисный пакет для бизнеса', 'редактор таблиц и документов'),
         r'office|офис|365|р7', r'офисное по|офисные пакеты'),
    Case('Физический сервер', 'Серверное оборудование', 'Физический сервер',
         ('rack сервер', 'физический сервер оборудование'),
         r'сервер|server', r'rack-сервер|серверн.*оборудован|серверы'),
    Case('PDF редактор', 'Редакторы PDF', 'PDF редактор',
         ('редактор PDF', 'редактировать PDF'), r'pdf|pdfelement|contentreader',
         r'текстовые редактор|pdf'),
    Case('Управление задачами', 'Программное обеспечение для управления проектами',
         'Система управления проектами', ('управление задачами команды', 'планирование проектов'),
         r'проект|task|jira|weeek|plan|планиров', r'управления проектами'),
)


def evaluate(db: Path = DEFAULT_DB) -> dict:
    cases = []
    for case in CASES:
        intent = IntentResult(
            original_query=case.name, segment='business', intent_summary=case.name,
            category=case.category, product_type=case.product_type, brand='',
            constraints=list(case.constraints), search_queries=list(case.queries),
        )
        start = perf_counter()
        discovery = discover_candidates(intent, db=db, top=10)
        compiled = compile_consultation(discovery, db=db)
        items = compiled['main_results'][:4]
        # Title relevance is an intentionally conservative proxy, not a
        # judgment of product compatibility or functional suitability.
        title_hits = sum(bool(re.search(case.title_pattern, x['name'], re.I)) for x in items)
        category_hits = sum(bool(re.search(case.category_pattern, x['category'], re.I)) for x in items)
        conflicts = sum(any('несоответствие' in v for v in x.get('checks', {}).values()) for x in items)
        cases.append({
            'case': case.name, 'found': len(items),
            'title_precision_at_4': round(title_hits / 4, 3),
            'category_precision_at_4': round(category_hits / 4, 3),
            'known_contradictions': conflicts,
            'seconds': round(perf_counter() - start, 3),
            'titles': [x['name'][:120] for x in items],
            'categories': [x['category'] for x in items],
        })
    return {
        'total_cases': len(cases),
        'mean_title_precision_at_4': round(mean(x['title_precision_at_4'] for x in cases), 3),
        'mean_category_precision_at_4': round(mean(x['category_precision_at_4'] for x in cases), 3),
        'cases_with_4': sum(x['found'] >= 4 for x in cases),
        'cases_with_known_contradictions': sum(x['known_contradictions'] > 0 for x in cases),
        'cases': cases,
        'notes': ('Формальные прокси по названию и категории; ручная проверка '
                  'реальной релевантности и испытания самой LLM необходимы.'),
    }


def main():
    p = argparse.ArgumentParser(description='Offline quality audit, no API requests')
    p.add_argument('--db', type=Path, default=DEFAULT_DB)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = evaluate(args.db)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
