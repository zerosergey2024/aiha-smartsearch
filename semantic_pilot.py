"""Independent E5 family retrieval and conservative hybrid evaluation.

Uses the local E5 index built by semantic_index.py. Does NOT modify the
published app or the working buyer consultation. Candidates are provisional;
product fit is checked using the same evidence checker as the current pilot.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from intent import IntentResult, interpret_buyer
from intent_search import (
    _ancillary_title, _candidate_score, _cat_score, _classify_constraints,
    _has_acronym, _intent_acronyms, _row_to_found, _title_class_match,
    discover_candidates,
)
from search import DEFAULT_DB, normalize
from semantic_index import DEFAULT_INDEX, MODEL_NAME, load_encoder, load_index


def _query_texts(intent: IntentResult) -> list[str]:
    fields = [intent.product_type, intent.category, *intent.search_queries[:2]]
    return ['query: ' + x.strip() for x in dict.fromkeys(fields) if x and x.strip()][:4]



_FOCUS_STOP = {
    'система', 'системы', 'управления', 'управление', 'программное',
    'обеспечение', 'программы', 'программа', 'команды', 'команда',
    'бизнеса', 'организации', 'организаций', 'сотрудников',
    'решение', 'лицензия', 'лицензии', 'нужен', 'нужна', 'рабочих',
    'клиентов', 'корпоративный', 'электронный', 'электронного',
    'пользователей', 'редактор', 'редактировать', 'оборудование',
    'помощью', 'сервис', 'платформа',
}


def _focus_terms(intent: IntentResult) -> list[str]:
    """Functional words from LLM reformulations, not vendor rules.

    Search across category boundaries: YML group_id may mix multiple products.
    """
    # The original buyer message is first-class evidence: the LLM may
    # paraphrase 'распределять задачи' as generic 'управление проектами'.
    sources = [intent.original_query, intent.intent_summary,
               *intent.search_queries[:3], *intent.constraints]
    seen: set[str] = set()
    result: list[str] = []
    for query in sources:
        for word in normalize(query).split():
            if word in _FOCUS_STOP or len(word) < 5:
                continue
            if len(word) >= 8 and word.endswith(('ами', 'ями')):
                stem = word[:-3]
            else:
                stem = word
            if stem not in seen:
                result.append(stem)
                seen.add(stem)
    return result[:12]


def _title_focus_candidates(intent: IntentResult, db: Path, *, top: int = 12) -> list[dict]:
    """Independent FTS5 title discovery for functional SKUs hidden in families.

    Returns catalog IDs and facts only, never inferred product features.
    """
    focus = _focus_terms(intent)
    if not focus:
        return []
    found: dict[str, dict] = {}
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for token in focus:
            expr = 'name:"' + token.replace('"', '""') + '"*'
            sql = ("SELECT o.offer_id,o.group_id,o.name,o.category_name,"
                   "o.vendor,o.url,o.price,o.available "
                   "FROM offers_fts JOIN offers o ON o.rowid=offers_fts.rowid "
                   "WHERE offers_fts MATCH ? LIMIT 260")
            try:
                rows = conn.execute(sql, (expr,))
                for raw in rows:
                    r = dict(raw)
                    if not _primary_candidate(r['name'], r['category_name'], intent):
                        continue
                    if any('возможное противоречие' in v for v in
                           _classify_constraints(r['name'], intent.constraints).values()):
                        continue
                    if not r['available']:
                        continue
                    title = normalize(r['name'])
                    if token not in title:
                        continue
                    evidence_count = sum(t in title for t in focus)
                    score = 1.05 + .10 * evidence_count
                    item = _row_to_found(r, intent, 'FTS5: назначение товара', score).asdict()
                    prev = found.get(item['offer_id'])
                    if prev is None or prev['retrieval_score'] < item['retrieval_score']:
                        found[item['offer_id']] = item
            except sqlite3.OperationalError:
                # Small synthetic test fixtures may not contain the FTS table.
                continue
    ordered = sorted(found.values(), key=lambda r: r['retrieval_score'], reverse=True)
    # Group variants of the same role together; a family may contain dozens
    # of license durations/seats and must not monopolize all top cards.
    reduced: list[dict] = []
    seen_vendor_title: set[str] = set()
    for row in ordered:
        stem = normalize(re.split(r'[,()]', row['name'], maxsplit=1)[0]).strip()
        key = stem[:90] or row['offer_id']
        if key in seen_vendor_title:
            continue
        seen_vendor_title.add(key)
        reduced.append(row)
        if len(reduced) >= top:
            break
    return reduced


def _primary_candidate(name: str, category: str, intent: IntentResult) -> bool:
    """Safety gate for primary products; E5 cosine similarity is not product fitness.

    This is based on offer role and category, not example vendor names.
    A request explicitly for accessories, training or simulators is exempt.
    """
    wanted = normalize(' '.join((intent.original_query, intent.category,
                                 intent.product_type, intent.intent_summary,
                                 *intent.search_queries, *intent.constraints)))
    n, cat = normalize(name), normalize(category)
    if _ancillary_title(name):
        return False
    # Hardware/storage need must never silently become a licence for NAS,
    # backup software or an option module. Embedding similarity and a name
    # containing "NAS" do not prove that the offered SKU is an appliance.
    # Deliberately do not run this gate for explicit software procurement.
    buyer_text = normalize(' '.join((intent.original_query, intent.intent_summary,
                                     *intent.constraints)))
    product_class = normalize(' '.join((intent.category, intent.product_type)))
    explicit_storage = bool(re.search(
        r'(?<!\w)nas(?!\w)|сетев\w* хранилищ|'
        r'файлов\w* сервер|локальн\w* сервер|сервер\w* в офис\w*',
        buyer_text + ' ' + product_class))
    shared_files_local = (
        'общий доступ' in buyer_text and
        any(w in buyer_text for w in ('файл', 'документ')) and
        any(w in buyer_text for w in ('локальн', 'в офисе', 'хранен')) and
        any(w in product_class for w in ('сервер', 'хранилищ', 'nas'))
    )
    physical_server_class = (
        any(w in product_class for w in ('серверн оборудован', 'rack сервер',
                                        'стоечн сервер', 'физическ сервер')) and
        any(w in buyer_text for w in ('сервер', 'оборудован', 'стойк'))
    )
    software_requested = bool(re.search(
        r'нужн\w*\s+(?:программ\w*\s+обеспечен\w*|по\s+для|лицензи\w*)|'
        r'хотим\s+купить\s+(?:по|лицензи\w*)',
        normalize(intent.original_query)))
    if (explicit_storage or shared_files_local or physical_server_class) and not software_requested:
        category_is_software = any(w in cat for w in (
            'программное обеспечение', 'программ для', 'программы для',
            'программное', 'software', 'лицензии', 'по для'))
        title_is_licence = bool(re.search(
            r'лицензи\w*|\blicen[sc]e\b|\blicense\b|\boption\b|'
            r'обновлен\w*|дополнител\w* модул\w*|\bper tb\b', n))
        if category_is_software or title_is_licence:
            return False
    # A companion reminder/calendar/report FOR an existing CRM is not a CRM.
    # Name-based role check runs for all retrieval/fallback paths, independently
    # of whether the second LLM pass succeeds. No vendor/product IDs involved.
    crm_need = (bool(re.search(r'(?<!\w)(?:crm|срм)(?!\w)', wanted, re.I)) or
                ('клиент' in wanted and any(x in wanted for x in ('продаж', 'сделк', 'менеджер'))))
    crm_extension = bool(re.search(
        r'(?i)\b(?:reminder|calendar|notification|report(?:ing)?|'
        r'integration|connector|synchroniz\w*|dashboard|plugin)\b'
        r'.{0,110}\bfor\b.{0,110}\bcrm\b', name))
    if crm_need and crm_extension:
        return False
    # Product-role gate: category membership and cosine similarity do not
    # turn engineering PLM or OCR into a general task or document system.
    team_tasks = ('задач' in wanted and any(w in wanted for w in
                  ('команд', 'сотрудник', 'проект', 'управлен', 'планирован',
                   'распределен', 'исполнител', 'сроков', 'статус')))
    if team_tasks:
        # An incidental occurrence of «задачи» in a science course or
        # formula solver is not evidence of a team task-management product.
        business_class = any(w in cat for w in
                             ('управления бизнесом', 'управления проектами',
                              'ведения дел', 'crm', 'erp', 'системы автоматизации'))
        buyer_text = normalize(' '.join([intent.original_query, *intent.constraints]))
        expert_text = normalize(' '.join([intent.category, intent.product_type,
                                         intent.intent_summary, *intent.search_queries]))
        # Require a specialized technical class either directly from the
        # buyer or from consistent LLM output (product_type AND search query).
        # A generic 'управление проектами' is never enough to permit PLM.
        specialist_hypothesis = ('plm' in normalize(intent.product_type) and
            any('plm' in normalize(q) or 'машиностро' in normalize(q)
                for q in intent.search_queries))
        engineering_need = (any(w in buyer_text for w in
                               ('plm', 'смет', 'конструктор', 'машиностро', 'жизненн')) or
                            specialist_hypothesis)

        if not business_class and not engineering_need:
            return False
        if not engineering_need and (any(w in n for w in
                ('plm', 'проектно сметн', 'жизненным циклом', 'конструкторск')) or
                any(w in cat for w in ('машиностро', 'сапр', 'cad'))):
            return False
        if not re.search(r'задач|taskmanagement|task manager|управлени[ея] проектами|project management|планировани[ея] проектов', n, re.I):
            return False
    document_flow = ('документооборот' in wanted or 'сэд' in wanted)
    if document_flow and not re.search(r'документооборот|(?<!\w)сэд(?!\w)|document management', n, re.I):
        return False
    endpoint = ('антивирус' in wanted and any(w in wanted for w in
                ('рабочих станц', 'рабочих компьютер', 'компьютеров', 'endpoint')))
    if endpoint and any(w in n for w in
                        ('gateway security', 'server security', 'mail security', 'для почтовых серверов')):
        return False
    if re.search(r'\b(?:simulator|teach\s+version|учебн\w*\s+тариф)\b', n, re.I):
        if not any(w in wanted for w in ('симулятор', 'симуляци', 'тренажер', 'обучени', 'учебн')):
            return False
    # A peripheral spare part is wrong for a software request, but must
    # remain findable when the customer asks for a real hardware component.
    if any(w in cat for w in ('аксессуар', 'расходные материалы', 'запчасти')):
        wants_software = any(w in wanted for w in (
            'программное', 'программный', 'лицензия', 'редактор',
            'software', 'crm', 'pdf', 'офисный пакет', 'офисные пакеты'))
        wants_part = any(w in wanted for w in (
            'аксессуар', 'расходные материалы', 'запчасти', 'комплектующ',
            'сканер', 'принтер', 'картридж', 'ролик подачи', 'деталь'))
        if wants_software and not wants_part:
            return False
    return True


def _select_offer(conn: sqlite3.Connection, family: dict, intent: IntentResult,
                  *, max_scan: int = 0) -> dict | None:
    key = family['key']
    if key.startswith('g:'):
        rows = conn.execute('''
            SELECT offer_id, group_id, name, category_name, vendor, url, price, available
            FROM offers WHERE group_id=?
        ''', (key[2:],))
    else:
        rows = conn.execute('''
            SELECT offer_id, group_id, name, category_name, vendor, url, price, available
            FROM offers WHERE offer_id=?
        ''', (key[2:],))
    acronyms = _intent_acronyms(intent)
    best = None
    best_score = float('-inf')
    for i, record in enumerate(rows):
        if max_scan and i >= max_scan:
            break
        item = dict(record)
        title = item['name']
        if not _primary_candidate(title, item['category_name'], intent):
            continue
        if acronyms and not _has_acronym(title, acronyms):
            continue
        checks = _classify_constraints(title, intent.constraints)
        if any('возможное противоречие' in v for v in checks.values()):
            continue
        score = _candidate_score(title, item['category_name'], intent, 0.0)
        if item['available']:
            score += .15
        if _title_class_match(title, intent):
            score += .12
        if any('число указано' in x or 'срок указан' in x for x in checks.values()):
            score += .20
        if score > best_score:
            best, best_score = item, score
    if best is not None:
        best['variant_score'] = best_score
    return best


def discover_semantic(intent: IntentResult, *, db: Path = DEFAULT_DB,
                      index: Path = DEFAULT_INDEX, top: int = 8,
                      encoder: Any = None, index_data: dict | None = None,
                      max_families: int = 140) -> dict:
    if not 1 <= top <= 20:
        raise ValueError('top должен быть в диапазоне 1–20')
    data = index_data if index_data is not None else load_index(index, db)
    model = encoder or load_encoder(data['manifest']['model'])
    queries = _query_texts(intent)
    if not queries:
        raise ValueError('Не удалось построить текст поискового запроса')
    q = np.asarray(model.encode(queries, normalize_embeddings=True,
                                show_progress_bar=False), dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != data['vectors'].shape[1]:
        raise ValueError('Размерность E5 не совпадает с индексом')
    product_similarity = (data['vectors'] @ q.T).max(axis=1)
    category_similarity = (data['category_vectors'] @ q.T).max(axis=1)
    best_cat = float(category_similarity.max())
    ranked_cats = np.argsort(category_similarity)[::-1]
    # Broad enough to allow semantic discovery outside fragile fuzzy categories.
    semantic_categories = {
        data['categories'][i]
        for i in ranked_cats[:12]
        if category_similarity[i] >= best_cat - 0.065
    }
    cat_lookup = {name: float(category_similarity[i])
                  for i, name in enumerate(data['categories'])}
    acronyms = _intent_acronyms(intent)
    family_order = np.argsort(product_similarity)[::-1][:max_families]
    found = []
    used: set[str] = set()
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for i in family_order:
            family = data['rows'][int(i)]
            cat = family['category']
            target_match = _cat_score(cat, intent) >= .9
            title_match = _title_class_match(' '.join(family['titles']), intent)
            acronym_match = bool(acronyms and _has_acronym(' '.join(family['titles']), acronyms))
            # Three independent ways to establish candidate class.  Category
            # similarity never proves licensing/functional compatibility.
            if not (cat in semantic_categories or target_match or title_match or acronym_match):
                continue
            row = _select_offer(conn, family, intent)
            if row is None:
                continue
            if not _primary_candidate(row['name'], row['category_name'], intent):
                continue
            if row['offer_id'] in used:
                continue
            used.add(row['offer_id'])
            cat_sim = cat_lookup.get(cat, 0.0)
            # Semantic retrieval is the dominant signal; do not reward
            # a generic 'system management' title over a specific match.
            score = (0.82 * float(product_similarity[i]) + 0.18 * cat_sim +
                     .035 * bool(row['available']) +
                     .02 * min(2, sum('число указано' in x or 'срок указан' in x
                                      for x in _classify_constraints(row['name'], intent.constraints).values())))
            found.append((_row_to_found(row, intent, 'семантический E5', score), family['key']))
    ranked = sorted(found, key=lambda x:x[0].retrieval_score, reverse=True)
    selected = []
    used_family = set()
    vendor_counts: Counter = Counter()
    for item, family_id in ranked:
        vendor_key = normalize(item.vendor) or 'не указан'
        if family_id in used_family or vendor_counts[vendor_key] >= 2:
            continue
        selected.append(item.asdict())
        used_family.add(family_id)
        vendor_counts[vendor_key] += 1
        if len(selected) >= top:
            break
    return {
        'intent': intent.to_dict(),
        'categories_examined': [
            {'name': data['categories'][int(i)], 'semantic_similarity': round(float(category_similarity[i]), 4)}
            for i in ranked_cats[:8]
        ],
        'query_attempts': [{'query': x[7:], 'source': 'E5-векторы'} for x in queries],
        'candidates': selected,
        'disclaimer': ('Экспериментальные E5-кандидаты. Сходство векторов не доказывает '
                       'соответствие функционалу, лицензии или совместимость.'),
    }


def discover_hybrid(intent: IntentResult, *, db: Path = DEFAULT_DB,
                    index: Path = DEFAULT_INDEX, top: int = 8,
                    encoder: Any = None, index_data: dict | None = None) -> dict:
    """Preserve working lexical candidates, supplement short lists with E5.

    This is a conservative diagnostic combination, NOT yet the production app.
    """
    lexical = discover_candidates(intent, db=db, top=top)
    # Filter by product role *before* deciding that lexical retrieval is full.
    # Otherwise four generic or ancillary hits can suppress E5 entirely.
    good_lexical = [x for x in lexical['candidates']
                    if _primary_candidate(x['name'], x['category'], intent)]
    # Do not let coarse YML groups suppress concrete functional variants.
    # Targeted SKU rescue is useful for operational software whose broad
    # group_id hides modules. For unrelated classes do not enlarge the pool
    # with unverified word matches (important for office/hardware requests).
    wanted = normalize(' '.join([intent.original_query, intent.category, intent.product_type,
                                 intent.intent_summary, *intent.search_queries]))
    needs_variant_rescue = ('задач' in wanted or 'документооборот' in wanted or
                            re.search(r'(?<!\w)crm(?!\w)|(?<!\w)сэд(?!\w)', wanted) is not None)
    focused = _title_focus_candidates(intent, db, top=top) if needs_variant_rescue else []
    semantic = discover_semantic(intent, db=db, index=index, top=top,
                                 encoder=encoder, index_data=index_data)
    combined = []
    ids: set[str] = set()
    # A directly matching SKU (e.g. 'Задачи') deserves precedence over a
    # broader LLM paraphrase ('управление проектами'). Keep the same gate
    # for all sources; do not promote mere term matches outside this class.
    direct_task_need = 'задач' in normalize(' '.join([intent.original_query, *intent.constraints]))
    ordered_sources = (focused + good_lexical + semantic['candidates']
                       if direct_task_need else
                       good_lexical + semantic['candidates'] + focused)
    for row in ordered_sources:
        if row['offer_id'] not in ids and _primary_candidate(row['name'], row['category'], intent):
            combined.append(row)
            ids.add(row['offer_id'])
        if len(combined) >= top:
            break
    focus_log = [{'source': 'FTS5 по функциональным терминам', 'terms': _focus_terms(intent)}]
    return {
        'intent': intent.to_dict(),
        'categories_examined': lexical['categories_examined'] + semantic['categories_examined'],
        'query_attempts': lexical['query_attempts'] + semantic['query_attempts'] + focus_log,
        'candidates': combined[:top], 'mode': 'FTS5 + функциональная проверка + E5',
        'disclaimer': semantic['disclaimer'],
    }



def main():
    p = argparse.ArgumentParser(description='Поиск: независимые E5-кандидаты + гибридный пилот')
    p.add_argument('query')
    p.add_argument('--db', type=Path, default=DEFAULT_DB)
    p.add_argument('--index', type=Path, default=DEFAULT_INDEX)
    p.add_argument('--provider', choices=['ollama', 'deepseek'], default='ollama')
    p.add_argument('--segment', choices=['business', 'individual', 'general'], default='business')
    p.add_argument('--mode', choices=['semantic','hybrid'], default='hybrid')
    p.add_argument('--previous', action='append', default=[])
    p.add_argument('--top', type=int, default=6)
    args = p.parse_args()
    intent = interpret_buyer(args.query, provider=args.provider,
                             segment=args.segment, history=args.previous)
    opts = {'db': args.db, 'index': args.index, 'top': args.top}
    result = discover_semantic(intent, **opts) if args.mode == 'semantic' else discover_hybrid(intent, **opts)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
