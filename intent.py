"""AIha SmartSearch: independent buyer-intent interpreter (pilot v2).

This module DOES NOT search the catalog, invent product cards, or modify the
published app. It evaluates interpretation of previously unseen buyer questions.

Examples:
  python intent.py "Нужно защитить 15 рабочих компьютеров от вирусов" --provider ollama
  python intent.py "У всех Windows, лицензия нужна на год" --provider ollama --previous "Нужно защитить 15 рабочих компьютеров от вирусов"
  python intent.py "Программа для удалённого доступа" --provider deepseek

Ollama must be running locally and phi4-mini must be installed. For DeepSeek,
set DEEPSEEK_API_KEY in the calling terminal. Never place secrets in source.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any

import requests

API_URL = 'https://api.deepseek.com/chat/completions'
SYSTEM_PROMPT = '''Ты модуль понимания потребности покупателя магазина B2B программного обеспечения и оборудования.
Твоя цель — универсально понимать естественные запросы: описание задачи без названия товара,
профессиональный жаргон, сокращения, опечатки и уточнения в диалоге.

Верни ОДИН JSON-объект со всеми полями:
{
  "intent_summary": "кратко, что хочет покупатель",
  "category": "тип решения/категория, а не произвольный бренд",
  "product_type": "какой товар или класс ПО нужен",
  "brand": "упомянутый покупателем бренд или пустая строка",
  "constraints": ["явно названный важный параметр"],
  "search_queries": ["2-5 КОРОТКИХ самостоятельных товарных поисковых запроса"],
  "clarification_question": "ОДИН самый полезный уточняющий вопрос, если необходим; иначе пустая строка"
}

Правила:
1. Осмысли запрос и контекст предыдущих сообщений. Последний запрос может быть ответом на прежнее уточнение.
   Поле last_assistant_question — вопрос, который консультант только что задал покупателю.
   Используй его, чтобы понять короткий ответ «да/нет», но НЕ считай сам вопрос сообщением покупателя
   и НЕ выводи из него якобы подтверждённые характеристики.
2. Сохраняй ВСЕ конкретные числовые и технические ограничения покупателя, в том числе из предыдущих реплик:
   точное количество устройств/пользователей, ОС, срок лицензии, версия, бюджет.
   Не заменяй «15 компьютеров» на «несколько компьютеров».
   Не путай локальную консоль управления с доступом через интернет: это разные свойства.
   Новая реплика дополняет прежнюю потребность, если покупатель явно не меняет предмет разговора.
   Когда клиент исправляет параметр, используй последнее явно указанное значение; не выдумывай отсутствующие параметры.
3. Не подменяй потребность более дорогим товаром. Если бренд не назван, не навязывай один бренд.
4. Формируй поисковые фразы через назначение, товарные термины и общеупотребимые синонимы,
   например «защита рабочих станций», «антивирус для организаций», «endpoint protection».
   Не ограничивайся словами исходного запроса.
5. Не утверждай, что товар существует в каталоге, совместим с другим ПО или есть в наличии.
6. Не придумывай названия товарных карточек, их цену, SKU, ссылки, акции и технические характеристики.
7. Задавай только один вопрос, который действительно влияет на выбор лицензии или продукта.
   НИКОГДА не переспрашивай уже известные из текущей или прежних реплик параметры.
   Если известно число устройств, не спрашивай количество; если ОС известна, не спрашивай ОС.
   Для B2B-антивируса после определения числа устройств, ОС и срока полезно уточнить,
   требуется ли централизованное управление защитой. Не навязывай дополнительное ПО.
8. Только JSON: без Markdown, текста до или после объекта.
'''


@dataclass
class IntentResult:
    original_query: str
    segment: str
    intent_summary: str
    category: str
    product_type: str
    brand: str
    constraints: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    clarification_question: str = ''
    provider: str = ''
    model: str = ''
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _short_text(value: Any, maximum: int = 240) -> str:
    return re.sub(r'\s+', ' ', value).strip()[:maximum] if isinstance(value, str) else ''



# Explicit buyer facts are recovered from the dialogue independently of the LLM.
# This is a conservative safety net: it does NOT decide a product category.
_DEVICE = re.compile(
    r"\b(\d{1,5})\s+(?:(?:рабочих|офисных|стационарных)\s+)?"
    r"(компьютер(?:ов|а|ы)?|пк|ноутбук(?:ов|а|и)?|устройств(?:а|о)?|"
    r"рабочих\s+станци(?:й|и)|машин(?:ы)?)\b", re.I
)
_USERS = re.compile(
    r"\b(\d{1,5})\s+(пользовател(?:ей|я|и)|сотрудник(?:ов|а|и)|менеджер(?:ов|а|ы)?|"
    r"рабочих\s+мест(?:а)?)\b", re.I
)
_DURATION = re.compile(
    r"\bна\s+(?:(\d+|один|одного|два|две|три|четыре|пять)\s+)?"
    r"(год|года|лет|месяц|месяца|месяцев)\b", re.I
)
_BUDGET = re.compile(r"\b(?:до|не\s+дороже)\s+([\d\s]{2,12})\s*(?:руб(?:лей|ля|\.)?|₽)\b", re.I)
_NUMBERS = {'один': 1, 'одного': 1, 'два': 2, 'две': 2, 'три': 3, 'четыре': 4, 'пять': 5}

def _explicit_facts(messages: list[str], last_question: str = "") -> dict[str, str]:
    """Extract verifiable parameters in dialogue order; latest value wins.

    Only values literally stated by the buyer become guaranteed constraints.
    Unknowns remain unknown. No dependence on brands or known demo queries.
    """
    facts: dict[str, str] = {}
    for message_index, message in enumerate(messages):
        msg = message.casefold().replace('ё', 'е')
        devices = list(_DEVICE.finditer(msg))
        if devices:
            m = devices[-1]
            n = int(m.group(1))
            unit = m.group(2)
            kind = ('компьютеров' if 'компьютер' in unit or unit == 'пк'
                    else 'ноутбуков' if 'ноутбук' in unit
                    else 'рабочих станций' if 'станци' in unit
                    else 'устройств' if 'устройств' in unit
                    else 'машин')
            facts['device_count'] = f'{n} {kind}'
        people = list(_USERS.finditer(msg))
        if people:
            m = people[-1]
            kind = 'рабочих мест' if 'мест' in m.group(2) else 'пользователей'
            facts['user_count'] = f'{int(m.group(1))} {kind}'
        # Do not mistake product names such as 'Astra Linux' for an OS requirement.
        if re.search(r'\b(?:все|всех|работают|установлен[оы]?|под|для)\s+(?:на\s+)?windows\b', msg):
            facts['os'] = 'Windows'
        elif re.search(r'\b(?:все|всех|работают|установлен[оы]?|под|для)\s+(?:на\s+)?(?:linux|линукс)\b', msg):
            facts['os'] = 'Linux'
        durations = list(_DURATION.finditer(msg))
        if durations:
            m = durations[-1]
            number = int(m.group(1)) if (m.group(1) or '').isdigit() else _NUMBERS.get(m.group(1), 1)
            unit = 'год' if m.group(2).startswith(('год', 'лет')) else 'месяц'
            facts['term'] = f'{number} {"год" if number == 1 and unit == "год" else "лет" if unit == "год" else "месяц" if number == 1 else "месяцев"}'
        elif 'бессрочн' in msg:
            facts['term'] = 'бессрочная лицензия'
        # A buyer's affirmative/negative answer to an agent question about
        # centralized management changes the requirement. The *question itself*
        # never creates a buyer fact.
        management = bool(re.search(
            r'централизованн|центральн\w* управлен|центр(?:ом|а)? управления|'
            r'един\w* консоль|общ\w* консоль|консоль управления', msg))
        question_is_management = message_index == len(messages) - 1 and bool(re.search(
            r'централизованн|центр(?:ом|а)? управления|консоль управления',
            last_question.casefold().replace('ё', 'е')))
        short_yes = bool(re.match(r'^\s*(?:да|конечно|нужно|требуется|обязательно)\b', msg))
        short_no = bool(re.match(r'^\s*(?:нет|не нужно|не требуется|не надо)\b', msg))
        explicitly_needed = bool(re.search(r'(?:нужно|нужна|требуется|обязательно|хочу|необходимо).{0,55}централизованн', msg))
        explicitly_rejected = bool(re.search(r'(?:не нужно|не нужна|не требуется|не надо|без).{0,55}централизованн', msg))
        if management and (explicitly_rejected or short_no):
            facts['central_management'] = 'Централизованное управление не требуется'
        elif management and (explicitly_needed or short_yes):
            facts['central_management'] = 'Требуется централизованное управление'
        elif question_is_management and len(msg) < 70 and short_yes:
            facts['central_management'] = 'Требуется централизованное управление'
        elif question_is_management and len(msg) < 70 and short_no:
            facts['central_management'] = 'Централизованное управление не требуется'
        # Interface requirements must be kept separate. An on-premise console
        # may itself offer remote web access; the words are not synonyms.
        if re.search(r'локальн\w*\s+консол|консол\w*\s+локальн|on.prem', msg):
            facts['console_mode'] = 'Нужна локальная консоль управления'
        elif re.search(r'облачн\w*\s+консол|консол\w*\s+в облаке', msg):
            facts['console_mode'] = 'Нужна облачная консоль управления'
        if re.search(r'онлайн[ -]?(?:доступ|ресурс|управлен)|удаленн\w*\s+(?:доступ|управлен)|через интернет', msg):
            facts['remote_management'] = 'Нужен онлайн-доступ к управлению'
        # A buyer explicitly asking about a Windows version states the OS,
        # but not any *particular* version (10/11) until they provide it.
        if re.search(r'через\s+браузер|без\s+установк\w*|веб[- ]интерфейс', msg):
            facts['browser_access'] = 'Доступ через браузер без установки программы'
        if re.search(r'версии\s+windows|верси\w*\s+windows', msg):
            facts['os'] = 'Windows'
        budgets = list(_BUDGET.finditer(msg))
        if budgets:
            facts['budget'] = 'бюджет до ' + budgets[-1].group(1).replace(' ', '') + ' руб.'
    return facts

def _constraint_kind(value: str) -> str | None:
    low = value.casefold().replace('ё', 'е')
    if re.search(r'\b(?:компьютер|пк|ноутбук|устройств|рабочих станц|машин)', low):
        return 'device_count'
    if re.search(r'\b(?:пользовател|сотрудник|рабочих мест)', low):
        return 'user_count'
    if re.search(r'\b(?:windows|linux|линукс|macos|mac os)', low):
        return 'os'
    if re.search(r'\b(?:год|года|лет|месяц|месяцев|бессрочн)', low):
        return 'term'
    if re.search(r'централизованн|центр(?:ом|а)? управления|консоль управления', low):
        return 'central_management'
    if re.search(r'локальн\w*\s+консол|облачн\w*\s+консол', low):
        return 'console_mode'
    if re.search(r'онлайн[ -]?(?:доступ|ресурс|управлен)|удаленн\w*\s+(?:доступ|управлен)', low):
        return 'remote_management'
    if re.search(r'браузер|без установки', low):
        return 'browser_access'
    if re.search(r'\b(?:руб|₽|бюджет)', low):
        return 'budget'
    return None

def _merge_explicit_constraints(llm_constraints: list[str], history: list[str],
                                query: str, last_question: str = '') -> list[str]:
    facts = _explicit_facts(history + [query], last_question=last_question)
    # The customer's concrete facts take precedence over vague or conflicting model summaries.
    merged = list(facts.values())
    for constraint in llm_constraints:
        if _constraint_kind(constraint) in facts:
            continue
        if constraint not in merged:
            merged.append(constraint)
    return merged[:12]

def _normalize_output(raw: Any, query: str, segment: str, provider: str,
                      model: str, usage: dict[str, int],
                      history: list[str] | None = None,
                      last_question: str = '',
                      full_history: list[str] | None = None) -> IntentResult:
    if not isinstance(raw, dict):
        raise ValueError('Ответ модели не является JSON-объектом')
    summary = _short_text(raw.get('intent_summary'))
    category = _short_text(raw.get('category'), 120)
    product_type = _short_text(raw.get('product_type'), 120)
    if not summary or not category or not product_type:
        raise ValueError('Отсутствуют обязательные поля понимания потребности')
    constraints = raw.get('constraints', [])
    if not isinstance(constraints, list):
        raise ValueError('constraints должен быть списком')
    constraints = [_short_text(s, 100) for s in constraints if isinstance(s, str)]
    constraints = list(dict.fromkeys(x for x in constraints if x))[:8]
    constraints = _merge_explicit_constraints(constraints, full_history if full_history is not None else (history or []), query, last_question)
    queries = raw.get('search_queries', [])
    if not isinstance(queries, list):
        raise ValueError('search_queries должен быть списком')
    queries = [_short_text(s, 100) for s in queries if isinstance(s, str)]
    queries = list(dict.fromkeys(x for x in queries if 2 <= len(x) <= 100))[:5]
    if not queries:
        raise ValueError('Модель не предложила поисковые формулировки')
    question = _short_text(raw.get('clarification_question'), 180)
    # Distinguish missing question from multiple concatenated questions.
    if question.count('?') > 1:
        question = question.split('?', 1)[0].strip() + '?'
    return IntentResult(
        original_query=query, segment=segment, intent_summary=summary,
        category=category, product_type=product_type,
        brand=_short_text(raw.get('brand'), 80), constraints=constraints,
        search_queries=queries, clarification_question=question,
        provider=provider, model=model, usage=usage,
    )


def _request_ollama(payload: dict, model: str, base_url: str, timeout: int) -> tuple[str, dict[str, int]]:
    # No separate `ollama` Python package required: use its local HTTP API.
    base_url = base_url.rstrip('/')
    response = requests.post(
        base_url + '/api/chat',
        json={
            'model': model, 'stream': False, 'format': 'json',
            'messages': [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
            ],
            'options': {'temperature': 0, 'num_predict': 700},
        },
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    content = body['message']['content']
    usage = {
        'prompt_tokens': int(body.get('prompt_eval_count') or 0),
        'completion_tokens': int(body.get('eval_count') or 0),
    }
    usage['total_tokens'] = usage['prompt_tokens'] + usage['completion_tokens']
    return content, usage


def _request_deepseek(payload: dict, model: str, timeout: int) -> tuple[str, dict[str, int]]:
    key = os.getenv('DEEPSEEK_API_KEY', '').strip()
    if not key:
        raise RuntimeError('Не задан DEEPSEEK_API_KEY')
    response = requests.post(
        API_URL,
        headers={'Authorization': 'Bearer ' + key},
        json={
            'model': model,
            'messages': [
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
            ],
            'thinking': {'type': 'disabled'},
            'response_format': {'type': 'json_object'},
            'max_tokens': 850,
            'stream': False,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    body = response.json()
    content = body['choices'][0]['message']['content'] or ''
    usage = {
        k: int(body.get('usage', {}).get(k) or 0)
        for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
    }
    return content, usage


def interpret_buyer(query: str, *, segment: str = 'general',
                    provider: str = 'ollama', history: list[str] | None = None,
                    model: str | None = None, timeout: int = 120,
                    ollama_url: str = 'http://127.0.0.1:11434',
                    last_question: str = '',
                    full_history: list[str] | None = None) -> IntentResult:
    """One LLM call to interpret need + search phrasing, without fetching products.

    On malformed JSON, retry once. API/HTTP errors are raised, not silently
    replaced by a supposedly 'intelligent' hard-coded answer.
    """
    query = query.strip()
    if not 1 <= len(query) <= 300:
        raise ValueError('Запрос должен содержать 1–300 символов')
    if segment not in {'general', 'business', 'individual'}:
        raise ValueError('Некорректный сегмент')
    if provider not in {'ollama', 'deepseek'}:
        raise ValueError('provider должен быть ollama или deepseek')
    if history is not None and (not isinstance(history, list) or
                                any(not isinstance(s, str) for s in history)):
        raise ValueError('history должен быть списком строк')
    history = [_short_text(x, 300) for x in (history or [])[-4:]]
    if full_history is not None:
        if not isinstance(full_history, list) or any(not isinstance(x, str) for x in full_history):
            raise ValueError('full_history должен быть списком строк')
        full_history = [_short_text(x, 300) for x in full_history[-100:]]
    payload = {
        'segment': segment, 'previous_messages': history,
        'last_assistant_question': _short_text(last_question, 200),
        'current_message': query,
    }
    model = model or (os.getenv('OLLAMA_MODEL', 'phi4-mini:latest') if provider == 'ollama'
                      else os.getenv('DEEPSEEK_MODEL', 'deepseek-flash'))
    accumulated = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    for attempt in range(2):
        if provider == 'ollama':
            content, usage = _request_ollama(payload, model, ollama_url, timeout)
        else:
            content, usage = _request_deepseek(payload, model, timeout)
        for k in accumulated:
            accumulated[k] += int(usage.get(k, 0))
        try:
            raw = json.loads(content)
            return _normalize_output(raw, query, segment, provider, model, accumulated, history, last_question, full_history)
        except (json.JSONDecodeError, ValueError):
            if attempt == 1:
                raise ValueError('После двух попыток модель не вернула корректный JSON намерения')
    raise AssertionError('unreachable')


def main() -> None:
    parser = argparse.ArgumentParser(description='Изолированная проверка понимания потребности покупателя')
    parser.add_argument('query')
    parser.add_argument('--provider', choices=('ollama', 'deepseek'), default='ollama')
    parser.add_argument('--segment', choices=('general', 'business', 'individual'), default='general')
    parser.add_argument('--previous', action='append', default=[],
                        help='Предыдущая реплика покупателя; опцию можно повторять')
    parser.add_argument('--model', help='Модель (по умолчанию phi4-mini:latest или deepseek-flash)')
    parser.add_argument('--ollama-url', default='http://127.0.0.1:11434')
    args = parser.parse_args()
    result = interpret_buyer(args.query, segment=args.segment, provider=args.provider,
                             history=args.previous, model=args.model, ollama_url=args.ollama_url)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
