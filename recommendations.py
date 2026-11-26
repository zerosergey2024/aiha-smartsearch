"""Conservative complementary-product suggestions for the Softline demo catalog.

Recommendations are real catalog offers, not inferred purchases/compatibility claims.
They are independent of the main top-4 search result. The rules are intentionally
narrow to avoid unrelated cross-sells. No external vendor verification is claimed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent import AgentResult, public_product
from search import DEFAULT_DB, normalize, search_catalog


@dataclass(frozen=True)
class Rule:
    query: str
    phrase: str
    predicate: Callable[[dict], bool]


def _has(row: dict, *words: str) -> bool:
    name = normalize(row.get('name') or '')
    return all(normalize(word) in name for word in words)


def _office_rules() -> tuple[Rule, ...]:
    return (
        Rule(
            'contentreader pdf',
            'Работа с PDF-документами; дополнительная задача, не часть офисной лицензии.',
            lambda row: _has(row, 'ContentReader PDF 16')
            and 'документ' in normalize(row.get('category_name') or ''),
        ),
        Rule(
            'антивирус для бизнеса',
            'Защита рабочих станций компании; набор лицензий определяется отдельно.',
            lambda row: _has(row, 'Kaspersky EDR', 'для бизнеса')
            and 'антивирус' in normalize(row.get('category_name') or ''),
        ),
        Rule(
            'handy backup',
            'Резервное копирование рабочих файлов; сценарий и совместимость нужно уточнить.',
            lambda row: _has(row, 'Handy Backup', 'Standard')
            and 'резервн' in normalize(row.get('category_name') or ''),
        ),
    )


def _astra_rules() -> tuple[Rule, ...]:
    return (
        Rule(
            'для astra linux',
            'Резервное копирование на Astra Linux; применимость зависит от редакции ОС.',
            lambda row: _has(row, 'Granulex Recovery', 'Astra Linux', 'резервного копирования'),
        ),
        Rule(
            'криптопро csp для astra linux',
            'Сертификат техподдержки КриптоПро CSP для Astra Linux — не лицензия на само ПО.',
            lambda row: _has(row, 'КриптоПро CSP для Astra Linux', 'техническую поддержку'),
        ),
    )


def _server_rules() -> tuple[Rule, ...]:
    return (
        Rule(
            'vmmanager',
            'Виртуализация на физическом сервере; проверить совместимость и число CPU.',
            lambda row: _has(row, 'VMmanager 6', 'физический сервер')
            and 'виртуализац' in normalize(row.get('category_name') or ''),
        ),
        Rule(
            'источник бесперебойного питания',
            'Электропитание сервера; мощность ИБП нужно подбирать по конфигурации.',
            lambda row: _has(row, 'Источник бесперебойного питания', '1000Вт')
            and 'источники бесперебойного питания' in normalize(row.get('category_name') or ''),
        ),
    )


def _choose_rules(user_query: str, interpreted_query: str) -> tuple[Rule, ...]:
    q = normalize(f'{user_query} {interpreted_query}')
    if 'astra linux' in q or 'астра линукс' in q:
        return _astra_rules()
    if q.strip().startswith('сервер') or 'серверное оборудование' in q:
        return _server_rules()
    if any(word in q for word in ('офисный пакет', 'офисное по', 'microsoft office', 'microsoft 365',
                                  'мойофис', 'р7 офис', 'office 365')):
        return _office_rules()
    return ()


def suggest_related(query: str, interpreted_query: str, existing: list[dict],
                    db: Path = DEFAULT_DB, segment: str = 'general',
                    limit: int = 3) -> list[dict]:
    """One conservative offer per distinct adjacent need; at most ``limit``.

    We do not infer purchase associations or technical compatibility. We avoid
    repeat cards and zero/unknown price where a priced available offer exists.
    """
    if not 0 <= limit <= 12:
        raise ValueError('limit должен быть от 0 до 12')
    if not limit:
        return []
    plans = _choose_rules(query, interpreted_query)
    if not plans:
        return []
    seen_urls = {r.get('url') for r in existing}
    seen_groups = {(r.get('group_id') or r.get('offer_id')) for r in existing}
    out: list[dict] = []
    for plan in plans:
        candidates = search_catalog(Path(db), plan.query, top_k=16,
                                    semantic=False, segment=segment)
        matched = [r for r in candidates
                   if plan.predicate(r)
                   and r.get('url') not in seen_urls
                   and (r.get('group_id') or r.get('offer_id')) not in seen_groups]
        if not matched:
            continue
        # Real available offers first; a missing/zero price is never free.
        matched.sort(key=lambda r: (bool(r.get('available')), bool(r.get('price') and r['price'] > 0),
                                    float(r.get('score', 0))), reverse=True)
        chosen = matched[0]
        item = public_product(chosen, plan.query)
        item['reason'] = plan.phrase
        item['basis'] = 'Смежная потребность; правило по данным feed, не статистика совместных покупок'
        out.append(item)
        seen_urls.add(item['url'])
        seen_groups.add(item['group_id'] or item['offer_id'])
        if len(out) >= limit:
            break
    return out


def enrich_with_recommendations(result: AgentResult, db: Path = DEFAULT_DB,
                                limit: int = 3) -> AgentResult:
    """Attach extra cross-sells irrespective of the number of primary results."""
    current = result.products + result.alternatives + result.related
    extra = suggest_related(result.query, result.interpreted_query, current,
                            db=Path(db), segment=result.segment, limit=limit)
    result.related.extend(extra)
    result.steps.append({
        'action': 'recommend_catalog',
        'tool': 'SQLite FTS5 + проверяемые правила смежных потребностей',
        'found': len(extra),
        'source': 'Переданный организаторами товарный feed',
    })
    return result
