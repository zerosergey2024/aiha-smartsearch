"""Catalog-grounded cross-sell suggestions for the local buyer consultant.

One suggestion per *adjacent business need*, not a claim of compatibility or
'frequently bought together'. We never create products, prices, or links.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from search import DEFAULT_DB, normalize


@dataclass(frozen=True)
class AdjacentNeed:
    category: str
    need: str
    reason: str
    prefer: tuple[str, ...] = ()
    avoid: tuple[str, ...] = ()
    # Broad catalog taxonomies ("ПО для управления бизнесом") are not
    # evidence of a particular function. These terms must be in the SKU title.
    require_title_any: tuple[str, ...] = ()


_BACKUP = AdjacentNeed(
    category='Программное обеспечение для резервного копирования',
    need='Резервное копирование рабочих файлов',
    reason='Дополняет антивирусную защиту: помогает решить отдельную задачу сохранности и восстановления файлов.',
    prefer=('standard', 'стандарт', 'рабоч', 'desktop', 'handy backup', 'файлов'),
    avoid=('server', 'сервер', 'tape', 'ленточ', 'sql', 'db ', 'виртуальн', 'сервис', 'переход'),
)
_PDF = AdjacentNeed(
    category='Программное обеспечение для работы с документами',
    need='Работа с PDF-документами',
    reason='Может дополнить офисный пакет инструментами обработки PDF; необходимость зависит от документооборота компании.',
    prefer=('pdf', 'редактор'),
    avoid=('техподдержк', 'обновлен', 'переход'),
)
_KNOWLEDGE_BASE = AdjacentNeed(
    category='Программное обеспечение для управления бизнесом',
    need='База знаний и рабочие инструкции',
    reason=('Если команде требуется хранить регламенты и инструкции рядом с процессом постановки задач, '
            'можно отдельно рассмотреть базу знаний. Необходимость отдельной подписки и совместимость '
            'с выбранной системой нужно проверить.'),
    prefer=('база знаний', 'knowledge base', 'wiki'),
    avoid=('курсы', 'обучение', 'техническая поддержка', 'дополнительные лицензии'),
    require_title_any=('база знаний', 'knowledge base', 'корпоративная вики'),
)
_TEAM_MEETINGS = AdjacentNeed(
    category='Российское офисное ПО (Импортозамещение)',
    need='Видеовстречи и планёрки команды',
    reason=('Если сотрудникам нужны отдельные видеовстречи для обсуждения задач и сроков, '
            'можно рассмотреть сервис видеосвязи. Он не подтверждён как интеграция '
            'с рекомендованной системой задач.'),
    prefer=('телемост', 'веб-версия', 'переговорных'),
    avoid=('до 1000 участников', 'техподдерж', 'продление'),
    require_title_any=('телемост',),
)
_UPS = AdjacentNeed(
    category='ИБП (Источники бесперебойного питания)',
    need='Бесперебойное питание сервера',
    reason='Отдельная задача защиты электропитания физического сервера; мощность подбирается под конфигурацию оборудования.',
    prefer=('источник бесперебойного питания', 'ибп'),
    avoid=('аккумулятор', 'батарея', 'запасная', 'аксессуар'),
)


def _adjacent_needs(intent: dict) -> tuple[AdjacentNeed, ...]:
    # Product family is inferred by the intent model, not matched to a known SKU.
    purpose = normalize(' '.join(str(intent.get(k) or '') for k in
                                 ('category', 'product_type', 'intent_summary')))
    # A separate, optional adjacent need for TEAM task management. The main
    # search never uses these rules; they do not influence product relevance.
    buyer_words = normalize(str(intent.get('original_query') or ''))
    team = bool(re.search(r'сотрудник|команд|коллег|руководител|исполнител|совместн|отдел',
                          buyer_words + ' ' + purpose))
    task_workflow = bool(re.search(r'задач|таск|\btask\b|\bproject management\b',
                                   buyer_words + ' ' + purpose))
    if team and task_workflow:
        return (_KNOWLEDGE_BASE, _TEAM_MEETINGS)
    if re.search(r'антивир|защит.{0,25}(вирус|рабоч|endpoint)|endpoint secur', purpose):
        return (_BACKUP,)
    if re.search(r'офисн|office|документ|текстов.{0,15}редактор', purpose):
        return (_PDF, _BACKUP)
    if ('сервер' in purpose or 'server' in purpose) and not re.search(
            r'программ|software|сервис|лиценз', purpose):
        return (_UPS,)
    return ()


def _candidate_rank(name: str, plan: AdjacentNeed) -> float:
    title = normalize(name)
    if plan.require_title_any and not any(normalize(term) in title
                                          for term in plan.require_title_any):
        return -100
    if any(w in title for w in ('продление', 'техподдерж', 'обновление лицензии',
                                 'продлить', 'переход на', 'подписка на поддержку')):
        return -100
    score = 0.0
    for term in plan.prefer:
        if normalize(term) in title:
            score += 1.0
    for term in plan.avoid:
        if normalize(term) in title:
            score -= 4.0
    # Do not advertise products named as a supplementary add-on to another
    # system unless the catalog describes the core licence.
    if re.search(r'дополнительн.{0,25}лиценз|только.{0,15}поддержк', title):
        score -= 4
    return score


def suggest_addons(intent: dict, main_results: list[dict],
                   db: Path = DEFAULT_DB, limit: int = 2) -> list[dict]:
    if not 0 <= limit <= 3:
        raise ValueError('limit должен быть от 0 до 3')
    if not limit or not main_results:
        return []
    plans = _adjacent_needs(intent)
    if not plans:
        return []
    db = Path(db)
    if not db.is_file():
        raise FileNotFoundError(f'Нет каталога: {db}')
    already = {str(r.get('offer_id')) for r in main_results}
    selected_groups: set[str] = set()
    results = []
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        for plan in plans:
            entries = conn.execute('''
                SELECT offer_id,group_id,name,category_name,vendor,url,price,available
                FROM offers
                WHERE category_name=? AND available=1 AND price>0
                  AND url LIKE 'https://store.softline.ru/%'
                LIMIT 2500
            ''', (plan.category,)).fetchall()
            candidates = []
            for id_, group, name, category, vendor, url, price, available in entries:
                group_key = str(group or id_)
                if str(id_) in already or group_key in selected_groups:
                    continue
                score = _candidate_rank(name, plan)
                if score <= -3:  # Skip clearly wrong licensing and hardware forms.
                    continue
                candidates.append((score, str(id_), group_key, name, category, vendor, url, float(price)))
            if not candidates:
                continue
            # At equal purpose evidence pick a lower-priced catalog SKU,
            # not the first alphabetical plan name (Business before Lite).
            # This is not a claim that the cheapest plan is sufficient.
            candidates.sort(key=lambda t: (-t[0], t[7], t[3].casefold(), t[1]))
            rank, id_, group_key, name, category, vendor, url, price = candidates[0]
            results.append({
                'offer_id': id_, 'name': name, 'category': category,
                'vendor': vendor, 'url': url, 'price_rub': price,
                'available_in_feed': True, 'need': plan.need,
                'reason': plan.reason,
                'disclaimer': 'Сопутствующая потребность. Цена относится к конкретной позиции из feed, а не обязательно к комплекту на все устройства. Совместимость и объём лицензирования нужно сверить в карточке.',
            })
            selected_groups.add(group_key)
            if len(results) >= limit:
                break
    return results
