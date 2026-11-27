"""AIha SmartSearch: isolated intent-to-catalog discovery pilot.

Examples:
  python intent_search.py "Нужно защитить 15 рабочих компьютеров от вирусов" --provider ollama --segment business
  python intent_search.py "У всех Windows, лицензия нужна на год" --provider ollama --segment business --previous "Нужно защитить 15 рабочих компьютеров от вирусов"

Does not modify the public app. Returned items are *candidates*, not confirmed
compatible licences. Only verifiable product data comes from the XML catalog.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

from intent import IntentResult, interpret_buyer
from search import DEFAULT_DB, normalize, search_catalog


@dataclass
class FoundProduct:
    offer_id: str
    name: str
    category: str
    url: str
    price_rub: float | None
    available_flag: bool
    vendor: str
    retrieval_score: float
    source: str
    checks: dict[str, str]

    def asdict(self) -> dict:
        return vars(self)


def _intent_acronyms(intent: IntentResult) -> set[str]:
    """Domain acronyms actually named by the interpreter (CRM, ERP, DLP...).

    Never infer an acronym from the original buyer message or a vendor name.
    """
    return {
        a for field in (intent.product_type, intent.category, *getattr(intent, 'search_queries', [])[:5])
        for a in re.findall(r'(?<![A-Za-z])([A-Z]{2,7})(?![A-Za-z])', field)
        if a not in {'API', 'SaaS', 'HTTP', 'HTTPS', 'B2B', 'B2C', 'SOFT', 'WINDOWS'}
    }


def _has_acronym(text: str, acronyms: set[str]) -> bool:
    return any(re.search(r'(?<![A-Za-z])' + re.escape(a) + r'(?![A-Za-z])', text, re.I)
               for a in acronyms)


def _ancillary_title(title: str) -> bool:
    """Exclude obvious add-ons/services from primary software subscriptions.

    This is category-neutral, not a list of products used in the demo.
    """
    if re.search(r'\+\s*\d+\s+лицензи|\bмодуль\b', title, re.I):
        return True
    return bool(re.search(
        r'\b(?:плагин|адаптер|надстройк\w*|интеграци\w*|дополнительн\w*'
        r'\s+(?:модул\w*|возможност\w*)|техническ\w*\s+поддержк\w*|'
        r'сертификат\s+поддержк\w*|продлени\w*|upgrade|'
        r'add[ -]?on|integration|plugin|connector|adapter|maintenance|'
        r'курс(?:ы|а|ов)?|обучени\w*|тренинг\w*|вебинар\w*|семинар\w*|'
        r'учебн\w*\s+комплект\w*|обновлени\w*)\b',
        title, re.I))


def _cat_score(category: str, intent: IntentResult) -> float:
    """Approximate category matching; not proof of product suitability."""
    # A specific domain acronym outranks shared generic words. Thus CRM/ERP
    # is a stronger match for CRM than unrelated "systems of management".
    acronyms = _intent_acronyms(intent)
    if acronyms:
        if _has_acronym(category, acronyms):
            return 1.20
        return 0.0
    # Free-text phrases often share generic words with unrelated categories.
    # Compare only the inferred product class and category.
    targets = [intent.category, intent.product_type]
    best = max((fuzz.WRatio(normalize(category), normalize(t)) for t in targets if t), default=0) / 100
    c = normalize(category)
    # WRatio can mistakenly score shared Russian endings ('...ное ПО') as 85%.
    # Demand a shared domain root, not merely generic words or grammar endings.
    stop = {'программное', 'обеспечение', 'программы', 'программ', 'решения',
            'системы', 'система', 'рабочих', 'станций', 'устройств', 'лицензия',
            'продукты', 'товары', 'организаций', 'бизнеса', 'компьютеров',
            'управления', 'управление', 'управлением'}
    stop |= {'электронный', 'электронные', 'цифровые', 'цифровой',
             'корпоративный', 'корпоративные', 'оборудование', 'физический',
             'приложение', 'приложения', 'сервис', 'платформа',
             'доступ', 'доступа', 'контроля'}
    domain = [w for t in targets for w in normalize(t).split() if len(w) >= 5 and w not in stop]
    cat_words = [w for w in c.split() if len(w) >= 5 and w not in stop]
    # Reject superficial 7-letter collisions: «электронный» / «электропилы».
    # Shorter domain nouns still match grammatical inflections: сервер/серверы.
    def same_domain(a: str, b: str) -> bool:
        prefix = max(6, min(9, min(len(a), len(b)) - 2))
        return a[:prefix] == b[:prefix]
    shared_root = any(same_domain(a, b) for a in domain for b in cat_words)
    if domain and not shared_root:
        best = min(best, .45)
    # Distinguish hardware demand from server software and from accessories.
    wanted = normalize(intent.category + ' ' + intent.product_type)
    hardware_needed = ('оборудован' in wanted or 'физическ' in wanted or 'rack сервер' in wanted)
    cat_hw = any(w in c for w in ('rack сервер', 'серверное оборудование', 'серверы', 'серверное железо'))
    cat_sw = any(w in c for w in ('серверное по', 'программное обеспечение', 'лицензии'))
    if hardware_needed and cat_sw and not cat_hw:
        return 0.0
    if hardware_needed and ('сервер' in wanted and 'сервер' not in c):
        return 0.0
    if intent.segment == 'business':
        if any(s in c for s in ('для организаций', 'для предприятий', 'корпоративн')):
            best += 0.14
        if any(s in c for s in ('для дома', 'домашн')):
            best -= 0.23
    elif intent.segment == 'individual':
        if any(s in c for s in ('для дома', 'домашн')):
            best += 0.08
    return best


def _classify_constraints(name: str, constraints: list[str]) -> dict[str, str]:
    """Use explicit title evidence only; do not claim verified compatibility."""
    n = normalize(name)
    checks = {}
    for c in constraints:
        low = normalize(c)
        status = 'не подтверждено в краткой карточке'
        requested = re.search(r'\b(\d+)\s+(?:компьютер|пк|устройств|рабочих станц)', low)
        stated = re.search(r'\b(?:на|для|до)\s+(\d+)\s+(?:пк|компьютер|устройств|рабочих станц)', n)
        if requested and stated:
            if int(requested.group(1)) == int(stated.group(1)):
                status = 'число указано в названии; проверить условия лицензии'
            else:
                status = 'возможное противоречие: другое число устройств'
        elif 'windows' in low and re.search(r'\b(?:только|only|исключительно)\s+(?:для\s+)?(?:linux|macos|mac)\b', n):
            status = 'возможное противоречие: требуется проверка'
        elif 'windows' in low and 'windows' in n:
            status = 'Windows указана в названии; совместимость требует проверки'
        elif 'бессрочн' in low and 'подписк' in n:
            status = 'возможное противоречие: подписка вместо бессрочной лицензии'
        elif re.search(r'\b1 год\b', low):
            if re.search(r'\b(?:на\s+)?(?:2|3|5)\s+(?:год|года|лет)\b', n):
                status = 'возможное противоречие: другой срок'
            elif re.search(r'\bна\s+1\s+год\b', n):
                status = 'срок указан в названии; проверить условия лицензии'
        checks[c] = status
    return checks


def _title_class_match(title: str, intent: IntentResult) -> bool:
    """Independent title evidence for the requested *kind* of product.

    This is not a vendor/product whitelist. It is intentionally conservative:
    a broad category must not promote an arbitrary licence to a main result.
    """
    acronyms = _intent_acronyms(intent)
    if acronyms:
        return _has_acronym(title, acronyms)
    generic = {'программы', 'программное', 'обеспечение', 'программа',
               'решения', 'система', 'системы', 'управления', 'управление',
               'продукты', 'товары', 'для', 'работы', 'бизнеса',
               'организаций', 'физический', 'оборудование', 'российское',
               'электронный', 'электронного', 'доступ', 'доступа'}
    domain = [w for w in normalize(intent.product_type + ' ' + intent.category).split()
              if len(w) >= 5 and w not in generic]
    title_tokens = normalize(title).split()
    translations = {'офисный': ('офис', 'office', '365'),
                    'офисные': ('офис', 'office', '365'),
                    'документооборот': ('документообор', 'документ', 'сэд'),
                    'документооборота': ('документообор', 'документ', 'сэд'),
                    'серверное': ('сервер', 'server'),
                    'сервер': ('сервер', 'server')}
    for word in domain:
        signals = translations.get(word, (word,))
        for sig in signals:
            if any(_same_domain(sig, token) for token in title_tokens):
                return True
    return False


def _same_domain(a: str, b: str) -> bool:
    minimum = min(len(a), len(b))
    prefix = max(5, min(9, minimum - 2))
    return minimum >= 5 and a[:prefix] == b[:prefix]


def _candidate_score(name: str, category: str, intent: IntentResult, cat_weight: float) -> float:
    n = normalize(name)
    score = cat_weight
    product = normalize(intent.product_type)
    if product and product in n:
        score += .22
    # Multiple vendor-neutral terms from the LLM help, but should not dominate.
    match = max((fuzz.token_set_ratio(n, normalize(q)) for q in intent.search_queries[:4]), default=0)
    score += .12 * (match / 100)
    if intent.segment == 'business' and any(x in n for x in ('для семьи', 'для дома', 'персональная', 'home', 'family')):
        score -= .35
    if any(x in n for x in ('продлени', 'техподдержк', 'сертификат на техническую поддержку', 'maintenance/renewal')):
        score -= .22
    intent_words = normalize(intent.product_type + ' ' + intent.intent_summary)
    if any(t in intent_words for t in ('рабочих станций', 'рабочих компьютеров', 'компьютеров')):
        if any(t in n for t in ('gateway security', 'mail security', 'для почтовых серверов', 'server security')):
            score -= .45
        if any(t in n for t in ('endpoint security', 'workstation', 'рабочих станций')):
            score += .14
    if any(x in n for x in ('академическ', 'для государственных', 'образовательн')):
        score -= .08
    # Product-title evidence outranks category metadata; broad categories may
    # contain unrelated licences, accessories, and support products.
    meaningful = {'офисный': ('офис', 'office', '365'),
                  'офисные': ('офис', 'office', '365'),
                  'сервер': ('сервер', 'server'),
                  'документооборот': ('документооборот', 'документ', 'сэд'),
                  'документооборота': ('документооборот', 'документ', 'сэд')}
    target_tokens = [x for x in normalize(intent.product_type + ' ' + intent.category).split()
                     if len(x) >= 6 and x not in {'системы', 'система', 'управления',
                     'управление', 'программное', 'обеспечение', 'программы',
                     'физический', 'оборудование', 'российское'}]
    signals: set[str] = set()
    for t in target_tokens:
        signals.update(meaningful.get(t, (t[:max(6, min(9, len(t)-2))],)))
    if signals and any(sig in n for sig in signals):
        score += .50
    elif signals:
        score -= .18
    # Concrete device counts, if present in the title, are testable.
    for constraint in intent.constraints:
        requested = re.search(r'\b(\d+)\s+(?:компьютер|пк|устройств|рабочих станц)', normalize(constraint))
        if requested:
            stated = re.search(r'\b(?:на|для|до)\s+(\d+)\s+(?:пк|компьютер|устройств|рабочих станц)', n)
            if stated:
                score += .15 if int(stated.group(1)) == int(requested.group(1)) else -.55
    for c in intent.constraints:
        low = normalize(c)
        if '1 год' in low and re.search(r'\b(?:на\s+)?(?:2|3|5)\s+(?:год|года|лет)\b', n):
            score -= .25
    return score


def _row_to_found(row: dict, intent: IntentResult, source: str, score: float) -> FoundProduct:
    return FoundProduct(
        offer_id=str(row['offer_id']), name=row['name'], category=row['category_name'],
        url=row['url'], price_rub=float(row['price']) if row.get('price') and row['price'] > 0 else None,
        available_flag=bool(row['available']), vendor=row.get('vendor',''), retrieval_score=round(score, 4),
        source=source, checks=_classify_constraints(row['name'], intent.constraints),
    )


def discover_candidates(intent: IntentResult, db: Path = DEFAULT_DB, top: int = 6) -> dict:
    """Generate *preliminary* catalog candidates without inventing features.

    Combines lexical retrieval from generated search phrases with category-level
    candidate retrieval; in contrast to reranking-only E5, this can retrieve a
    category even if a long natural-language query had zero FTS hits.
    """
    db = Path(db)
    if not db.is_file():
        raise FileNotFoundError(f'Каталог не найден: {db}')
    if not 1 <= top <= 20:
        raise ValueError('top должен быть в диапазоне 1–20')
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        names = [r[0] for r in conn.execute('SELECT DISTINCT category_name FROM offers')]
        scores = sorted(((c, _cat_score(c, intent)) for c in names), key=lambda x:x[1], reverse=True)
        categories = [(c, s) for c, s in scores if s >= .60][:4]
        category_set = {c for c, _ in categories}
        acronyms = _intent_acronyms(intent)
        found: dict[str, FoundProduct] = {}

        # 1. Discovery using model-supplied phrases; they may be verbose.
        query_strings = list(dict.fromkeys([intent.product_type, *intent.search_queries]))[:5]
        counts = []
        for phrase in query_strings:
            rows = search_catalog(db, phrase, top_k=24, segment=intent.segment)
            counts.append({'query': phrase, 'found': len(rows)})
            for row in rows:
                cscore = _cat_score(row['category_name'], intent)
                in_category = row['category_name'] in category_set
                title_anchor = bool(acronyms and _has_acronym(row['name'], acronyms))
                # No free-text fallback to unrelated categories. A concrete
                # product acronym in the title may rescue a valid offering
                # classified in a broad business software category.
                if not (in_category or title_anchor):
                    continue
                if acronyms and not title_anchor:
                    # Ambiguous categories can contain neighbouring product
                    # families (e.g. CRM/ERP includes unrelated ERP modules).
                    continue
                if _ancillary_title(row['name']):
                    continue
                checks = _classify_constraints(row['name'], intent.constraints)
                explicit_match = any('число указано' in x or 'срок указан' in x
                                     for x in checks.values())
                if cscore < .95 and not (title_anchor or _title_class_match(row['name'], intent)
                                          or explicit_match):
                    continue
                if title_anchor and not in_category:
                    cscore = max(cscore, 0.48)
                score = _candidate_score(row['name'], row['category_name'], intent, cscore) + (.52 if row['available'] else -.32)
                if title_anchor:
                    score += 0.30
                item = _row_to_found(row, intent, 'текстовый поиск', score)
                old = found.get(item.offer_id)
                if old is None or old.retrieval_score < item.retrieval_score:
                    found[item.offer_id] = item

        # 2. Category-first candidate discovery; no dependency on exact term hits.
        # We deliberately inspect concise fields, not thousands of descriptions.
        for category, cscore in categories:
            rows = conn.execute('''
                SELECT offer_id,group_id,name,category_name,url,price,available,vendor
                FROM offers WHERE category_name = ?
            ''', (category,))
            for raw in rows:
                row = dict(raw)
                if acronyms and not _has_acronym(row['name'], acronyms):
                    continue
                if _ancillary_title(row['name']):
                    continue
                # Category-only candidates need independent title evidence
                # unless the category is an almost exact match. This avoids
                # project-management courses and document-key accessories.
                title_checks = _classify_constraints(row['name'], intent.constraints)
                explicit_match = any(
                    'число указано' in status or 'срок указан' in status
                    for status in title_checks.values())
                if cscore < .95 and not (_title_class_match(row['name'], intent) or explicit_match):
                    continue
                score = _candidate_score(row['name'], category, intent, cscore)
                if acronyms:
                    score += 0.30
                if row['available']:
                    score += .52
                else:
                    score -= .32
                item = _row_to_found(row, intent, 'поиск по категории', score)
                old = found.get(item.offer_id)
                if old is None or old.retrieval_score < item.retrieval_score:
                    found[item.offer_id] = item

    # Non-licensed ancillary product variants should be reviewed separately.
    ranked = sorted(found.values(), key=lambda x:(x.retrieval_score, x.available_flag), reverse=True)
    out: list[FoundProduct] = []
    seen: set[str] = set()
    vendor_counts: dict[str, int] = {}
    for item in ranked:
        family = re.split(r'[,()]|\b(?:лицензия|подписка|продление|cross grade|cross-grade|на 1 год)\b', normalize(item.name), maxsplit=1)[0].strip()
        family = family[:90] or item.offer_id
        vendor = normalize(item.vendor) or 'не указан'
        if family in seen or vendor_counts.get(vendor, 0) >= 2:
            continue
        seen.add(family)
        vendor_counts[vendor] = vendor_counts.get(vendor, 0) + 1
        out.append(item)
        if len(out) >= top:
            break
    return {
        'intent': intent.to_dict(), 'categories_examined': [
            {'name': name, 'approximate_score': round(score, 3)} for name, score in categories
        ], 'query_attempts': counts,
        'candidates': [i.asdict() for i in out],
        'disclaimer': ('Это предварительные кандидаты по подтверждённой товарной группе. '
                       'Если подходящих предложений нет, поиск не заполняется товарами '
                       'из чужих категорий. Функции и условия лицензирования требуют проверки.'),
    }


def main():
    parser = argparse.ArgumentParser(description='Пилот: понимание потребности → предварительный подбор по каталогу')
    parser.add_argument('query')
    parser.add_argument('--segment', choices=['general','business','individual'], default='general')
    parser.add_argument('--provider', choices=['ollama','deepseek'], default='ollama')
    parser.add_argument('--previous', action='append', default=[])
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--top', type=int, default=6)
    args = parser.parse_args()
    intent = interpret_buyer(args.query, segment=args.segment, provider=args.provider, history=args.previous)
    result = discover_candidates(intent, db=args.db, top=args.top)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
