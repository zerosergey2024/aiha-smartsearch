"""AIha SmartSearch — conservative, catalog-grounded short consultation (pilot).

Inputs: buyer intent from Ollama/DeepSeek and preliminary catalog candidates.
Evidence: *only* offer name, description, selected product params from the local
Softline YML import.  Unknown compatibility and licensing conditions stay unknown.

Usage:
  python consultant.py "У всех Windows, лицензия нужна на год" \
      --provider ollama --segment business \
      --previous "Нужно защитить 15 рабочих компьютеров от вирусов"

Does not modify the published Streamlit app or make third-party requests beyond
those needed by intent.py when interpreting the buyer message.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from intent import interpret_buyer
from intent_search import discover_candidates, _intent_acronyms, _has_acronym, _cat_score
from search import DEFAULT_DB, normalize
from types import SimpleNamespace
from quality_reranker import _purpose_anchor


MONTHS = re.compile(r'\b(?:срок действия\s*:\s*)?(\d{1,2})\s*(?:мес\.?|месяц(?:ев|а)?)\b', re.I)
YEARS = re.compile(r'\b(?:на\s+)?(\d{1,2})\s*(?:год|года|лет)\b', re.I)
WIN_CLIENT = re.compile(r'\b(?:windows\s*(?:7|8(?:\.1)?|10|11|xp|vista)|ms\s+windows\s*7|платформа\s*:\s*windows(?:\s*[,;/•]|$))', re.I)
WIN_SERVER = re.compile(r'\bwindows\s+server\b', re.I)
COUNT_TITLE = re.compile(r'\b(?:на\s+|для\s+|до\s+)?(\d{1,5})\s*(?:пк|компьютер(?:ов|а)?|устройств(?:а)?|рабочих станций|рабочих мест)\b', re.I)
COUNT_DESC = re.compile(r'\bк[- ]?во\s+узлов\s*(\d{1,5})\s*шт\.?\b', re.I)
USER_COUNT = re.compile(r'\b(\d{1,5})\s+(?:пользовател(?:ей|я)|рабочих мест)\b', re.I)


def _requested(constraints: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in constraints:
        c1 = c.casefold().replace('ё', 'е')
        n = re.search(r'\b(\d{1,5})\s*(?:компьютер|пк|устройств|ноутбук|рабочих станц)', c1)
        if n:
            out['devices'] = int(n.group(1))
        y = re.search(r'\b(\d{1,2})\s*(?:год|года|лет)\b', c1)
        if y:
            out['months'] = int(y.group(1)) * 12
        m = re.search(r'\b(\d{1,2})\s*(?:месяц|месяца|месяцев)\b', c1)
        if m:
            out['months'] = int(m.group(1))
        u = re.search(r'\b(\d{1,5})\s*(?:менеджер\w*|сотрудник\w*|пользовател\w*|рабочих\s+мест)', c1)
        if u:
            out['users'] = int(u.group(1))
        if re.search(r'браузер|без установки', c1):
            out['browser_access'] = True
        if re.search(r'почт\w*|e-mail|email', c1) and re.search(r'интеграц|связ|переписк', c1):
            out['mail_integration'] = True
        if re.search(r'excel', c1) and re.search(r'интеграц|импорт|экспорт|заявк', c1):
            out['excel_integration'] = True
        if re.search(r'\bwindows\b', c1):
            out['os'] = 'Windows'
        if re.search(r'централизованн|центр(?:ом|а)? управления|общая консоль|консоль управления', c1):
            # Treat affirmative management as an additional buyer requirement.
            # A negative answer is *not* evidence that an item lacks the feature.
            out['central_management'] = not bool(re.search(
                r'не нужна|не нужно|не требуется|без централизован|отказ', c1))
        if re.search(r'локальн\w*\s+консол', c1):
            out['console_mode'] = 'local'
        elif re.search(r'облачн\w*\s+консол', c1):
            out['console_mode'] = 'cloud'
        if re.search(r'онлайн[ -]?(?:доступ|ресурс|управлен)', c1):
            out['remote_management'] = True
    return out


def _extract_item_evidence(title: str, description: str, params: dict) -> dict[str, Any]:
    """Capture literal facts from the feed; do not infer model capabilities."""
    combined = title + ' • ' + description
    counts = [int(x) for x in COUNT_TITLE.findall(title)]
    counts += [int(x) for x in COUNT_DESC.findall(description)]
    # When the catalog advertises multiple differing quantities, choose neither.
    count = counts[0] if counts and len(set(counts)) == 1 else None
    month_values: list[int] = []
    for x in MONTHS.findall(combined):
        month_values.append(int(x))
    for x in YEARS.findall(title):
        month_values.append(int(x) * 12)
    for duration in params.get('Срок действия', []):
        for x in MONTHS.findall(duration):
            month_values.append(int(x))
        for x in YEARS.findall(duration):
            month_values.append(int(x) * 12)
    months = month_values[0] if month_values and len(set(month_values)) == 1 else None
    os_client = bool(WIN_CLIENT.search(description))
    os_server_only = bool(WIN_SERVER.search(description)) and not os_client
    # Claim only that an option is mentioned, not that any specific management
    # capability is certified or sufficient for this buyer.
    management_mentioned = bool(re.search(
        r'центр(?:ом|а)? управления|централизованн\w* управлен|консоль управления',
        combined, re.I))
    user_counts = [int(x) for x in USER_COUNT.findall(title)]
    user_count = user_counts[0] if user_counts and len(set(user_counts)) == 1 else None
    # SaaS/cloud wording alone is NOT evidence that all functions are
    # accessible via a browser; require an explicit technical statement.
    browser_mentioned = bool(re.search(
        r'через\s+браузер|браузерн\w*\s+(?:доступ|интерфейс)|'
        r'веб[- ]интерфейс|web[- ]interface|web[- ]browser', combined, re.I))
    return {
        'devices': count,
        'users': user_count,
        'browser_access_mentioned': browser_mentioned,
        'months': months,
        'windows_client_mentioned': os_client,
        'windows_server_only_mentioned': os_server_only,
        'central_management_mentioned': management_mentioned,
        'description_excerpt': description[:360],
    }


def _comparison(evidence: dict, requested: dict) -> tuple[dict[str, str], list[str], list[str]]:
    checks: dict[str, str] = {}
    matched, unknown_or_conflict = [], []
    if 'devices' in requested:
        desired = requested['devices']
        n = evidence['devices']
        if n == desired:
            checks['Количество'] = f'Указано {n} устройств/ПК — соответствует запросу'
            matched.append('количество устройств')
        elif n is None:
            checks['Количество'] = f'Количество {desired} устройств не подтверждено'
            unknown_or_conflict.append('уточнить стоимость и условия лицензирования для нужного числа устройств')
        else:
            checks['Количество'] = f'В предложении указано {n}, требуется {desired} — несоответствие'
            unknown_or_conflict.append('указано другое количество устройств')
    if 'users' in requested:
        wanted = requested['users']
        offered = evidence.get('users')
        if offered == wanted:
            checks['Пользователи'] = f'В лицензии указано {offered} пользователей'
            matched.append('количество пользователей')
        elif offered is None:
            checks['Пользователи'] = f'Условия лицензирования для {wanted} пользователей не указаны'
            unknown_or_conflict.append(f'уточнить количество лицензий для {wanted} сотрудников')
        else:
            # A per-seat licence may be purchased in multiples; do not mark
            # it incompatible merely because the title describes one seat.
            checks['Пользователи'] = f'В позиции указано {offered}; для {wanted} сотрудников уточнить число лицензий'
            unknown_or_conflict.append('уточнить комплект лицензий на нужное число сотрудников')
    if requested.get('browser_access'):
        if evidence.get('browser_access_mentioned'):
            checks['Доступ через браузер'] = 'В описании прямо упомянут веб-интерфейс; доступные функции уточняются'
            matched.append('веб-интерфейс (упомянут в описании)')
        else:
            checks['Доступ через браузер'] = 'Браузерный доступ не подтверждён карточкой'
            unknown_or_conflict.append('уточнить доступ через браузер без установки ПО')
    if requested.get('mail_integration'):
        checks['Почта'] = 'Интеграция с почтой не подтверждена проверенной карточкой'
        unknown_or_conflict.append('уточнить интеграцию с почтой')
    if requested.get('excel_integration'):
        checks['Excel'] = 'Интеграция с Excel не подтверждена проверенной карточкой'
        unknown_or_conflict.append('уточнить интеграцию с Excel')
    if 'months' in requested:
        term = requested['months']
        actual = evidence['months']
        if actual == term:
            checks['Срок'] = f'Указано {actual} мес. — соответствует запросу'
            matched.append('срок лицензии')
        elif actual is None:
            checks['Срок'] = 'Срок лицензии не подтверждён'
            unknown_or_conflict.append('подтвердить срок лицензии')
        else:
            checks['Срок'] = f'Указано {actual} мес., требуется {term} мес. — несоответствие'
            unknown_or_conflict.append('указан иной срок')
    if requested.get('os') == 'Windows':
        if evidence['windows_client_mentioned']:
            checks['Платформа'] = 'В описании указана клиентская Windows; конкретную версию нужно сверить'
            matched.append('платформа Windows (в пределах описания)')
        elif evidence['windows_server_only_mentioned']:
            checks['Платформа'] = 'Упомянут Windows Server; поддержка рабочих Windows не подтверждена'
            unknown_or_conflict.append('поддержка рабочих Windows не подтверждена')
        else:
            checks['Платформа'] = 'Совместимость с Windows не подтверждена'
            unknown_or_conflict.append('подтвердить совместимость с Windows')
    if requested.get('central_management') is True:
        if evidence['central_management_mentioned']:
            checks['Централизованное управление'] = (
                'В карточке упомянут центр/консоль управления; конкретные возможности требуют проверки')
            unknown_or_conflict.append('проверить возможности центра управления по документации вендора')
        else:
            checks['Централизованное управление'] = 'Наличие централизованного управления не подтверждено'
            unknown_or_conflict.append('подтвердить централизованное управление у вендора')
    if requested.get('console_mode') == 'local':
        checks['Локальная консоль'] = 'Развёртывание локальной консоли не подтверждено каталогом'
        unknown_or_conflict.append('уточнить наличие локальной консоли управления')
    elif requested.get('console_mode') == 'cloud':
        checks['Облачная консоль'] = 'Облачный режим управления не подтверждён каталогом'
        unknown_or_conflict.append('уточнить наличие облачной консоли управления')
    if requested.get('remote_management'):
        checks['Онлайн-доступ'] = 'Удалённый доступ к управлению не подтверждён каталогом'
        unknown_or_conflict.append('уточнить возможность онлайн-доступа к управлению')
    return checks, matched, unknown_or_conflict


def _evidence_advantage(evidence: dict, requested: dict, category: str, title: str = "", acronyms: set[str] | None = None, *, functional_anchor: str = "", buyer_need: str = "") -> str:
    """One concrete catalog-backed buying benefit, independent of LLM wording.

    This is deliberately about a *verifiable product attribute*, never a
    claim of superior protection, compatibility, or proven management features.
    """
    devices = evidence.get('devices')
    term = evidence.get('months')
    client_windows = evidence.get('windows_client_mentioned', False)
    # The customer's BUSINESS PURPOSE, not an incidental OS or licence term,
    # is the first buying criterion. The anchor must be a VERBATIM span from
    # the catalog title, detected by the shared purpose evidence checker.
    # Preserve the older strong evidence for explicitly requested device count.
    if functional_anchor and not (devices is not None and requested.get('devices') == devices):
        if 'задач' in normalize(buyer_need) and re.search(r'задач', normalize(functional_anchor)):
            return (f'В названии прямо указано «{functional_anchor}»: товар относится к программам для работы с задачами. '
                    'Конкретные функции назначения ответственных, сроков и контроля просрочек следует сверить в карточке.')
        if 'задач' in normalize(buyer_need) and re.search(r'проект', normalize(functional_anchor)):
            return (f'В названии указано «{functional_anchor}»: продукт предназначен для проектной работы. '
                    'Функции распределения задач и контроля просрочек отдельно не подтверждены.')
        return f'В названии указано «{functional_anchor}» — прямое свидетельство функционального класса продукта.'
    if devices is not None and (requested.get('devices') is None or requested['devices'] == devices):
        if term is not None:
            if term % 12 == 0:
                years = term // 12
                duration = f'{years} год' if years == 1 else f'{years} года' if 2 <= years <= 4 else f'{years} лет'
            else:
                duration = f'{term} месяцев'
            return f'В каталоге указана лицензия на {devices} устройств/ПК сроком на {duration}.'
        return f'В каталоге прямо указана лицензия на {devices} устройств/ПК.'
    # Product-class evidence is the right initial benefit when a CRM is
    # requested; unrelated OS mentions in a generic catalogue description
    # should not eclipse the requested software class.
    if acronyms and _has_acronym(title, acronyms):
        label = ', '.join(sorted(acronyms))
        return (f'В названии указана лицензия {label} сроком на {term} мес.'
                if term is not None else f'В названии прямо указан тип решения {label}.')
    if client_windows and term is not None:
        return f'В описании указана клиентская Windows и срок лицензии {term} месяцев.'
    if client_windows:
        return 'В описании указана поддержка клиентской Windows (конкретную версию необходимо сверить).'
    if term is not None:
        return f'В каталоге указан срок лицензии {term} мес.'
    if acronyms and _has_acronym(title, acronyms):
        return ('В названии товара прямо указан тип решения ' + ', '.join(sorted(acronyms)) + '.')
    return 'Подтверждённое преимущество по представленным характеристикам не установлено.'


def _next_buyer_question(question: str, requested: dict, intent: dict) -> str:
    """Ask at most one essential, unanswered purchasing question.

    LLM suggestions must not start a generic questionnaire or repeat a known
    buyer condition. For endpoint software the platform is a buying constraint.
    """
    raw_need = normalize(str(intent.get('original_query') or ''))
    # Do not keep asking whether central management is needed when the buyer
    # has already described a team workflow and a manager's oversight.
    if (intent.get('segment') == 'business' and 'задач' in raw_need and
            any(w in raw_need for w in ('сотрудник', 'руководител', 'команд'))):
        if requested.get('users') is None:
            return 'Сколько сотрудников будут работать с задачами в системе?'
        return ''
    if requested.get('browser_access'):
        # Do not ask whether a CRM is needed: the buyer already described
        # precisely that task. Lack of browser proof is a catalogue uncertainty.
        if re.search(r'\bcrm\b|нужн\w*\s+систем\w*\s+управления|браузер|установк', question, re.I):
            return ''
    if requested.get('central_management') is True and not requested.get('os'):
        return 'На каких ОС работают компьютеры — Windows, Linux или обе платформы?'
    if requested.get('central_management') is True and not requested.get('console_mode'):
        return 'Какой способ управления вам удобнее — локальная или облачная консоль?'
    if requested.get('central_management') is True and requested.get('console_mode'):
        return ''
    if requested.get('os') == 'Windows' and re.search(r'нужн.*windows|используете.*windows|у вас.*windows', question.casefold()):
        return ''
    if requested.get('devices') is not None and re.search(r'сколько.*компьютер|количество.*устройств', question.casefold()):
        return ''
    return question


def _direct_functional_title_evidence(name: str, queries: list[str]) -> bool:
    """Evidence for a role-specific product across coarse catalog categories.

    This is permitted only for independently checked semantic/functional
    candidates, not arbitrary name matches from an unrelated category.
    """
    title = normalize(name)
    uninformative = {
        'системы', 'система', 'управление', 'управления', 'программное',
        'обеспечение', 'программы', 'программа', 'команды', 'команда',
        'организаций', 'электронный', 'электронного', 'работы',
        'клиентов', 'лицензия', 'бизнеса', 'планирование',
    }
    for query in queries[:3]:
        for word in normalize(query).split():
            if len(word) < 5 or word in uninformative:
                continue
            stem = word[:-3] if len(word) >= 8 and word.endswith(('ами', 'ями')) else word
            if len(stem) >= 5 and stem in title:
                return True
    return False


def compile_consultation(discovery: dict, db: Path = DEFAULT_DB, max_options: int = 3) -> dict:
    """Compare 2–3 distinct vendors with explicit evidence; do not rank by raw price.

    This is a conservative pilot rather than a free-form generated sales pitch.
    """
    if not 1 <= max_options <= 3:
        raise ValueError('max_options должен быть в диапазоне 1–3')
    db = Path(db)
    if not db.is_file():
        raise FileNotFoundError(f'Каталог не найден: {db}')
    intent = discovery.get('intent', {})
    requested = _requested(intent.get('constraints', []))
    products = discovery.get('candidates', [])
    options = []
    intent_ref = SimpleNamespace(category=intent.get('category',''),
                                 product_type=intent.get('product_type',''),
                                 segment=intent.get('segment','general'))
    acronyms = _intent_acronyms(intent_ref)
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        for item in products:
            # Trusted catalog identifiers, never SQL string interpolation.
            row = conn.execute('''SELECT name,description,params_json,category_name,
                                         url,price,available,vendor
                                  FROM offers WHERE offer_id=?''', (str(item.get('offer_id')),)).fetchone()
            if not row:
                continue
            name, desc, params_json, category, url, price, avail, vendor = row
            if not url.startswith('https://store.softline.ru/'):
                continue
            # Defense in depth: never turn a candidate from another domain
            # into an authoritative shopping recommendation.
            if acronyms and not _has_acronym(name, acronyms):
                continue
            if not acronyms and _cat_score(category, intent_ref) < .60:
                # Catalog categories are imperfect: a real task-management
                # product may be filed under general business software.
                # Only a role-gated retrieval source plus direct title
                # evidence can cross that taxonomy boundary.
                source = str(item.get('source') or '')
                verified_source = source in ('FTS5: назначение товара',
                                             'семантический E5')
                # Functional evidence is retained even when the LLM omitted
                # the customer's original words in its search reformulations.
                signals = [intent.get('original_query', ''),
                           intent.get('intent_summary', ''),
                           *intent.get('search_queries', [])]
                if not (verified_source and _direct_functional_title_evidence(
                        name, signals)):
                    continue
            try:
                params = json.loads(params_json) or {}
            except json.JSONDecodeError:
                params = {}
            evidence = _extract_item_evidence(name, desc, params)
            checks, matched, issues = _comparison(evidence, requested)
            functional_need = SimpleNamespace(
                category=(str(intent.get('category', '')) + ' ' + str(intent.get('original_query',''))),
                product_type=intent.get('product_type',''),
                intent_summary=intent.get('intent_summary',''),
            )
            functional_anchor = _purpose_anchor({'name': name}, functional_need)
            if not avail:
                issues.append('доступность предложения в feed не подтверждена')
            contradictions = sum('несоответствие' in v for v in checks.values())
            # Match confidence takes priority over retrieval score, and the
            # ranking is not a claim that one product performs better.
            options.append({
                'offer_id': str(item['offer_id']), 'name': name, 'vendor': vendor,
                'category': category, 'url': url,
                'price_rub': float(price) if price and price > 0 else None,
                'available_in_feed': bool(avail), 'checks': checks,
                'advantage': _evidence_advantage(
                    evidence, requested, category, name, acronyms,
                    functional_anchor=functional_anchor,
                    buyer_need=intent.get('original_query', '')),
                'limitation': ('; '.join(issues) + '.') if issues
                              else 'Требуется подтвердить функции продукта и условия использования у поставщика.',
                'matched_count': len(matched), 'contradictions': contradictions,
                'supporting_description': evidence['description_excerpt'],
                'evidence': {k: v for k, v in evidence.items() if k != 'description_excerpt'},
            })
    # All displayed items must be checked against the *current* buyer needs.
    # Never advertise a demonstrably incompatible licence as a suitable item.
    eligible = [x for x in options if not x['contradictions']]
    if requested.get('central_management'):
        # A buyer's explicit requirement for a shared console outranks mere
        # evidence completeness. Mention is a discovery hint, NOT proof.
        eligible.sort(key=lambda x: (
            -int(x['evidence'].get('central_management_mentioned', False)),
            -x['matched_count'],
            -int(x['available_in_feed']),
            -next((float(p.get('retrieval_score') or 0) for p in products
                   if str(p.get('offer_id')) == x['offer_id']), 0.0),
        ))
    else:
        eligible.sort(key=lambda x: (
            -x['matched_count'], -int(x['available_in_feed']),
            -next((float(p.get('retrieval_score') or 0) for p in products
                   if str(p.get('offer_id')) == x['offer_id']), 0.0),
        ))

    # Prefer different vendors for the first 3 cards, then fill up to 4
    # from the same verified pool. The comparison is a subset of displayed cards.
    main_options: list[dict] = []
    used_vendors: set[str] = set()
    for opt in eligible:
        vendor_key = opt['vendor'].strip().casefold()
        if vendor_key not in used_vendors:
            main_options.append(opt)
            used_vendors.add(vendor_key)
        if len(main_options) == min(3, len(eligible)):
            break
    seen_ids = {o['offer_id'] for o in main_options}
    for opt in eligible:
        if len(main_options) >= 4:
            break
        if opt['offer_id'] not in seen_ids:
            main_options.append(opt)
            seen_ids.add(opt['offer_id'])
    selected = main_options[:max_options]
    source_by_id = {str(p['offer_id']): p for p in products}
    main_results = []
    for opt in main_options:
        source = source_by_id[opt['offer_id']].copy()
        # Full evidence replaces title-only checks; no contradictory narratives.
        source['checks'] = opt['checks']
        main_results.append(source)

    # Guide the buyer to a concrete next step. Unknown facts remain visible
    # in individual comparison cards, rather than a blanket "do not buy" line.
    strongest = selected[0] if selected else None
    if strongest:
        # Concrete product evidence is a more useful sales reason than
        # ``совпадают требования: количество``, yet makes no unverified claims.
        rationale = strongest['advantage']
        recommendation = (
            f'Для вашей задачи рекомендую в первую очередь рассмотреть «{strongest["name"]}». '
            f'{rationale} Откройте карточку товара в Softline и посмотрите условия заказа.'
        )
        if requested.get('central_management') is True:
            management_candidates = [x for x in selected
                                     if x['evidence'].get('central_management_mentioned')]
            if strongest['evidence'].get('central_management_mentioned'):
                recommendation += (
                    ' В названии товара указан центр управления; конкретные возможности '
                    'консоли следует сверить с условиями выбранной редакции.'
                    + (' Поддержку вашей версии Windows также следует проверить.'
                       if requested.get('os') == 'Windows' else '')
                )
            elif management_candidates:
                alt = management_candidates[0]
                recommendation += (
                    f' Если единая консоль обязательна, сравните с «{alt["name"]}»: '
                    'в каталоге упомянут центр управления, однако его возможности '
                    'и требования к платформе нужно сверить в карточке.'
                )
            else:
                recommendation += (
                    ' Для централизованного управления уточните наличие общей консоли '
                    'для выбранной редакции; в данном feed это свойство не подтверждено.'
                )
    else:
        recommendation = (
            'В каталоге не удалось подтвердить предложения нужного класса без явных противоречий. '
            'Уточните один параметр, и я повторю подбор по каталогу.'
        )

    question = _next_buyer_question(intent.get('clarification_question', '').strip(), requested, intent)
    return {
        'intent_summary': intent.get('intent_summary', ''),
        'requested_constraints': intent.get('constraints', []),
        'main_results': main_results,
        'comparison': selected,
        'recommendation': recommendation,
        'recommended_product_url': strongest['url'] if strongest else '',
        'clarification_question': question,
        'price_disclaimer': ('Суммы из feed не сопоставимы без проверки единицы лицензирования, '
                             'числа устройств и состава поставки; итоговую стоимость не рассчитываем.'),
        'evidence_policy': ('Факты: только название, описание и параметры каталога. '
                            'Отсутствие сведений не означает отсутствие функции.'),
    }



def main() -> None:
    p = argparse.ArgumentParser(description='Пилот консультанта: намерение → каталог → доказательное сравнение')
    p.add_argument('query')
    p.add_argument('--provider', choices=['ollama','deepseek'], default='ollama')
    p.add_argument('--segment', choices=['general','business','individual'], default='general')
    p.add_argument('--previous', action='append', default=[])
    p.add_argument('--top', type=int, default=8)
    p.add_argument('--db', type=Path, default=DEFAULT_DB)
    args = p.parse_args()
    intent = interpret_buyer(args.query, segment=args.segment, provider=args.provider, history=args.previous)
    discovery = discover_candidates(intent, db=args.db, top=max(4, args.top))
    result = compile_consultation(discovery, db=args.db)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
