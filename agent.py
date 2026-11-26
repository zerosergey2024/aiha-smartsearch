"""AIha SmartSearch: limited multi-step agent over the real Softline catalog.

Runs without a paid API key (rules) or with DeepSeek for interpretation.
The LLM never invents product cards: all returned products originate in SQLite.

Examples:
  python agent.py "365" --segment business
  python agent.py "astra linux" --top 4
  python agent.py "офис для работы" --provider deepseek --json

For the DeepSeek mode set DEEPSEEK_API_KEY in the current environment.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from search import DEFAULT_DB, expand_query, normalize, search_catalog

API_URL = 'https://api.deepseek.com/chat/completions'
MODEL = os.getenv('DEEPSEEK_MODEL', 'deepseek-flash')


class InvalidLLMJSON(ValueError):
    """A valid HTTP response whose LLM content was not usable JSON."""

    def __init__(self, reason: str, usage: dict):
        super().__init__(reason)
        self.usage = usage


def office_suite_intent(query: str) -> bool:
    """Recognize a request for an office suite rather than unrelated office services."""
    q = normalize(query)
    return bool(re.search(r'\bофисн\w*\b', q) and
                re.search(r'\bпакет\w*\b', q))


@dataclass
class AgentResult:
    query: str
    interpreted_query: str
    segment: str
    products: list[dict] = field(default_factory=list)
    alternatives: list[dict] = field(default_factory=list)
    related: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    interpretation: str = ''
    clarification: str = ''
    usage: dict = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def interpretation_rules(query: str, segment: str) -> dict:
    """Deterministic route when API is missing/unavailable."""
    q = expand_query(query)
    if office_suite_intent(query):
        # The request is vendor-neutral: search three actual product families.
        # Results will be filtered by the office-suite category below.
        return {'query': 'microsoft office',
                'alternative_queries': ['мойофис', 'р7 офис'],
                'interpretation': 'Нужен офисный программный пакет для компании; сравниваем разные вендоры.',
                'clarification': 'Уточните число пользователей и предпочтительную платформу при необходимости.'}
    if q in {'сервер', 'серверы'}:
        return {'query': 'сервер', 'alternative_queries': [],
                'interpretation': 'Серверное оборудование; серверное ПО отделяем.', 'clarification': ''}
    if q == 'microsoft 365':
        alt = ['microsoft 365 для предприятий', 'microsoft 365 бизнес'] if segment == 'business' else []
        return {'query': q, 'alternative_queries': alt,
                'interpretation': 'Линейка Microsoft 365; вид лицензии зависит от сегмента.', 'clarification': ''}
    if q.startswith('astra linux'):
        return {'query': 'astra linux', 'alternative_queries': ['astra linux special edition'],
                'interpretation': 'Ищем ОС Astra Linux, а не любое ПО для работы с ней.', 'clarification': ''}
    return {'query': q, 'alternative_queries': [],
            'interpretation': 'Поиск по нормализованному названию и характеристикам.', 'clarification': ''}


def interpret_deepseek(query: str, segment: str) -> tuple[dict, dict]:
    """Interpret a request without reasoning tokens; retry one malformed JSON reply."""
    key = os.getenv('DEEPSEEK_API_KEY', '').strip()
    if not key:
        raise RuntimeError('Не задан DEEPSEEK_API_KEY. Используйте --provider rules или настройте переменную окружения.')
    system = (
        'Ты модуль понимания поискового запроса интернет-магазина ПО и оборудования. '
        'Возвращай только короткий объект JSON, без Markdown и пояснений за пределами JSON. '
        'Формат JSON: {"query":"короткий запрос", '
        '"alternative_queries":["вариант 1","вариант 2"], '
        '"interpretation":"одно предложение", "clarification":""}. '
        'query должен содержать название или категорию продукта без фраз вроде «нужен» или «для небольшой компании». '
        'Сохраняй названия брендов и версий, если пользователь их назвал. '
        'Не придумывай бренд, если пользователь его не назвал. '
        'Если запрошен офисный пакет, понимай это как офисное ПО, а не услуги. '
        'Не создавай товары, цены, URL, скидки и факты о наличии.'
    )
    accumulated: dict[str, int] = {}
    last_reason = 'invalid_json'
    for attempt in range(2):
        resp = requests.post(API_URL, headers={'Authorization': f'Bearer {key}'}, json={
            'model': MODEL,
            'messages': [{'role': 'system', 'content': system},
                         {'role': 'user', 'content': f'Сегмент: {segment}. Запрос: {query}'}],
            'thinking': {'type': 'disabled'},
            'response_format': {'type': 'json_object'},
            'max_tokens': 600, 'stream': False,
        }, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        for k, v in (body.get('usage') or {}).items():
            if isinstance(v, int) and not isinstance(v, bool):
                accumulated[k] = accumulated.get(k, 0) + v
        choice = body['choices'][0]
        content = choice['message'].get('content') or ''
        if choice.get('finish_reason') == 'length':
            last_reason = 'truncated_json'
            continue
        if not content.strip():
            last_reason = 'empty_json'
            continue
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            last_reason = 'malformed_json'
            continue
        if not isinstance(data, dict):
            last_reason = 'not_json_object'
            continue
        q = data.get('query')
        if not isinstance(q, str) or not q.strip() or len(q) > 140:
            last_reason = 'invalid_query'
            continue
        variants = data.get('alternative_queries', [])
        if not isinstance(variants, list):
            variants = []
        variants = [x.strip() for x in variants
                    if isinstance(x, str) and 1 <= len(x.strip()) <= 100][:2]
        return {
            'query': q.strip(),
            'alternative_queries': variants,
            'interpretation': str(data.get('interpretation', ''))[:280],
            'clarification': str(data.get('clarification', ''))[:200],
        }, accumulated
    raise InvalidLLMJSON(last_reason, accumulated)


def category_for_product(query: str, row: dict, segment: str) -> str:
    """Separate direct matches from alternatives and complementary products.

    This is a conservative demonstrator rule set. Unknown items remain
    'primary' and must still pass the search engine's relevance filter.
    """
    q = normalize(query)
    name = normalize(row['name'])
    cat = normalize(row['category_name'])
    if office_suite_intent(query):
        if not ('офисные пакеты программ' in cat or 'российское офисное по' in cat):
            return 'exclude'
        # Single Office applications are not the complete office suite.
        if any(x in name for x in ('office excel', 'office word', 'office powerpoint',
                                   'office access', 'office publisher', 'сквадус')):
            return 'exclude'
        if any(x in name for x in ('обновлени', 'продлени', 'техническ', 'установочн')):
            return 'alternative'
        if segment == 'business' and any(x in name for x in ('для дома 2024', 'для семьи', 'персональн')):
            return 'alternative'
        return 'primary'
    if q.startswith('astra linux'):
        if name.startswith('astra linux') and 'операционн' in cat:
            return 'primary'
        return 'related'
    if q.startswith('microsoft office') and ('для дома и бизнеса' in q):
        if 'office для дома и бизнеса' in name:
            return 'primary'
        if 'office' in name or 'microsoft 365' in name:
            return 'alternative'
        return 'related'
    if q.startswith('microsoft 365'):
        if segment == 'business' and any(x in name for x in ('для семьи', 'персональный', 'family', 'personal')):
            return 'exclude'
        if any(x in name for x in ('advanced compliance', 'add-on', 'дополнительн', 'техническая поддержка')):
            return 'related'
        if name.startswith('microsoft 365') or name.startswith('office 365'):
            return 'primary'
        return 'related'
    if q in ('сервер', 'серверы', 'серверное оборудование'):
        if 'сервер' in cat and 'программ' not in cat and 'по для' not in cat:
            return 'primary'
        return 'related'
    # Respect existing match labels from the search module.
    label = row.get('match_type', '')
    if label.startswith('Альтернатива'):
        return 'alternative'
    if label.startswith('Сопутствующее'):
        return 'related'
    return 'primary'


def public_product(row: dict, source_query: str) -> dict:
    price = row['price']
    return {
        'offer_id': row['offer_id'], 'group_id': row['group_id'],
        'name': row['name'], 'category': row['category_name'],
        'url': row['url'], 'price_rub': price if price and price > 0 else None,
        'available_flag': bool(row['available']),
        'score': round(float(row['score']), 4), 'matched_by': source_query,
    }


def run_agent(query: str, db: Path = DEFAULT_DB, top: int = 4,
              segment: str = 'general', provider: str = 'rules', semantic: bool = False) -> AgentResult:
    if not query.strip() or len(query) > 300:
        raise ValueError('Текст запроса должен содержать от 1 до 300 символов')
    if segment not in ('general', 'business', 'individual'):
        raise ValueError('Неизвестный сегмент')
    if not 1 <= top <= 24:
        raise ValueError('top должен быть от 1 до 24')
    if provider not in ('rules', 'deepseek'):
        raise ValueError('provider: rules или deepseek')

    started = time.monotonic()
    result = AgentResult(query=query, interpreted_query='', segment=segment)
    result.steps.append({'action': 'receive_query', 'details': query})
    if provider == 'deepseek':
        try:
            parsed, usage = interpret_deepseek(query, segment)
            result.usage = usage
            result.steps.append({'action': 'interpret', 'tool': MODEL, 'details': parsed['interpretation']})
        except (requests.RequestException, KeyError, ValueError, json.JSONDecodeError) as exc:
            parsed = interpretation_rules(query, segment)
            if isinstance(exc, InvalidLLMJSON):
                result.usage = exc.usage
                reason = str(exc)
            else:
                reason = type(exc).__name__
            result.steps.append({'action': 'llm_fallback', 'details': reason})
    else:
        parsed = interpretation_rules(query, segment)
        result.steps.append({'action': 'interpret', 'tool': 'rules', 'details': parsed['interpretation']})

    # For a vendor-neutral office-suite request add proven catalog families even
    # if the LLM returns an overly generic search phrase.
    if office_suite_intent(query):
        searches = [parsed['query']] + parsed['alternative_queries'] + [
            'microsoft office', 'мойофис', 'р7 офис']
        searches = list(dict.fromkeys(x.strip() for x in searches if x.strip()))[:6]
    else:
        # Preserve the original terms as a secondary query.
        searches = [parsed['query']]
        if normalize(parsed['query']) != normalize(query):
            searches.append(query)
        searches += parsed['alternative_queries']
        searches = list(dict.fromkeys(x.strip() for x in searches if x.strip()))[:4]
    result.interpreted_query = parsed['query']
    result.interpretation = parsed['interpretation']
    result.clarification = parsed['clarification']

    unique: dict[str, tuple[dict, str]] = {}
    base_query = expand_query(query)
    # Search only as far as needed. We count suitable *different* products,
    # not the raw candidate count (many SKUs belong to one group).
    for phrase in searches:
        rows = search_catalog(Path(db), phrase, top_k=max(16, top * 4),
                              segment=segment, semantic=semantic)
        new = 0
        for row in rows:
            key = (row['group_id'] or row['offer_id'], normalize(row['name'].split(',')[0])[:90])
            if key not in unique:
                unique[key] = (row, phrase)
                new += 1
        result.steps.append({'action': 'catalog_search', 'tool': 'SQLite FTS5 + ranking',
                             'query': phrase, 'found': len(rows), 'added': new})
        suitable = sum(category_for_product(base_query, row, segment) in ('primary', 'alternative')
                       for row, _phrase in unique.values())
        # When the customer did not name a vendor, compare all offered families.
        if suitable >= top and not office_suite_intent(query):
            break

    primary, alternative, related = [], [], []
    for row, phrase in unique.values():
        kind = category_for_product(base_query, row, segment)
        if kind == 'exclude':
            continue
        item = public_product(row, phrase)
        {'primary': primary, 'alternative': alternative, 'related': related}[kind].append(item)
    for seq in (primary, alternative, related):
        seq.sort(key=lambda r: r['score'], reverse=True)
    # For a vendor-neutral office-suite query do not fill all cards with one vendor.
    if office_suite_intent(query):
        assorted, remainder = [], []
        counts: dict[str, int] = {}
        for item in primary:
            name = normalize(item['name'])
            vendor = ('microsoft' if name.startswith('microsoft') else
                      'мойофис' if 'мойофис' in name else
                      'р7' if 'р7' in name else 'other')
            if counts.get(vendor, 0) < 2:
                assorted.append(item)
                counts[vendor] = counts.get(vendor, 0) + 1
            else:
                remainder.append(item)
        primary = assorted + remainder
    result.products = primary[:top]
    remainder = max(0, top - len(result.products))
    result.alternatives = alternative[:remainder]
    remainder = max(0, remainder - len(result.alternatives))
    result.related = related[:remainder]
    if len(result.products) + len(result.alternatives) + len(result.related) < top:
        result.steps.append({'action': 'insufficient_matches',
                             'details': 'Не дополняем нерелевантными или выдуманными товарами'})
    result.steps.append({'action': 'verify_and_group',
                         'primary': len(result.products), 'alternatives': len(result.alternatives),
                         'related': len(result.related)})
    result.elapsed_seconds = round(time.monotonic() - started, 3)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description='AIha SmartSearch — агент с журналом шагов')
    parser.add_argument('query')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--provider', choices=('rules', 'deepseek'), default='rules')
    parser.add_argument('--segment', choices=('general', 'business', 'individual'), default='general')
    parser.add_argument('--top', type=int, default=4)
    parser.add_argument('--semantic', action='store_true')
    parser.add_argument('--json', action='store_true')
    a = parser.parse_args()
    answer = run_agent(a.query, a.db, a.top, a.segment, a.provider, a.semantic)
    if a.json:
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2))
        return
    print(f'Запрос: {answer.query} | Интерпретация: {answer.interpretation}')
    for header, cards in [('Подходящие', answer.products), ('Альтернативы', answer.alternatives),
                          ('Сопутствующие', answer.related)]:
        if cards:
            print(f'\n{header}:')
            for n, item in enumerate(cards, 1):
                print(f" {n}. {item['name']}\n    {item['url']}")
    print('\nЖурнал:')
    for step in answer.steps:
        print(' -', json.dumps(step, ensure_ascii=False))
    print(f'Время: {answer.elapsed_seconds:.2f} с; LLM tokens: {answer.usage.get("total_tokens", 0)}')


if __name__ == '__main__':
    main()
