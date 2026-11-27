"""One buyer turn in the local SmartSearch conversation.

This orchestrates the already tested modules without changing the public web app.
Product claims remain catalog-backed; the LLM is used to parse needs, not to
invent benefits or product data.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from consultant import compile_consultation
from consultant_addons import suggest_addons
from intent import interpret_buyer
from intent_search import discover_candidates
from search import DEFAULT_DB


def history_from_turns(turns: list[dict[str, Any]], limit: int = 4) -> list[str]:
    """Previous *buyer* utterances, not agent questions or generated statements.

    This is essential: text from the agent must never become a hard buyer
    requirement when intent.py extracts explicit numerical constraints.
    """
    if limit < 1:
        raise ValueError('limit должен быть положительным')
    all_buyer_messages = [t['query'].strip() for t in turns if isinstance(t.get('query'), str)
                          and t['query'].strip()]
    if len(all_buyer_messages) <= limit:
        return all_buyer_messages
    # Keep the original need as well as the most recent clarifications.
    return [all_buyer_messages[0]] + all_buyer_messages[-(limit-1):]


def last_agent_question(turns: list[dict[str, Any]]) -> str:
    if not turns:
        return ''
    last = turns[-1].get('result', {})
    # Normal app results wrap the question in result['consultation']; older
    # unit tests and clients keep it directly on result.
    question = last.get('clarification_question') if isinstance(last, dict) else ''
    if not question and isinstance(last, dict):
        consultation = last.get('consultation', {})
        if isinstance(consultation, dict):
            question = consultation.get('clarification_question', '')
    return question.strip() if isinstance(question, str) else ''


def run_consultant_turn(query: str, *, turns: list[dict[str, Any]] | None = None,
                        provider: str = 'ollama', segment: str = 'business',
                        db: Path = DEFAULT_DB, top: int = 8) -> dict[str, Any]:
    """LLM intent -> category-first retrieval -> conservative product comparison."""
    query = query.strip()
    if not query or len(query) > 300:
        raise ValueError('Введите запрос длиной от 1 до 300 символов')
    if not 4 <= top <= 20:
        raise ValueError('top должен быть в диапазоне 4–20')
    turns = turns or []
    started = perf_counter()
    intent = interpret_buyer(
        query, segment=segment, provider=provider,
        history=history_from_turns(turns),
        full_history=[t['query'] for t in turns if isinstance(t.get('query'), str)],
        last_question=last_agent_question(turns),
    )
    discovery = discover_candidates(intent, db=Path(db), top=top)
    consultation = compile_consultation(discovery, db=Path(db), max_options=3)
    # Keep consultations sales-oriented: after two follow-up turns do not
    # start another generic questionnaire. One critical OS version can still
    # be requested if the buyer explicitly asks for version-specific support.
    if len(turns) >= 2:
        import re
        if (re.search(r'верси\w*\s+windows', query, re.I)
                and not re.search(r'windows\s*(?:7|8|10|11)\b', query, re.I)):
            consultation['clarification_question'] = (
                'Какая версия Windows установлена на рабочих компьютерах?')
        else:
            consultation['clarification_question'] = ''
    consultation['related'] = suggest_addons(
        intent.to_dict(), consultation.get('main_results', []), db=Path(db), limit=2)
    return {
        'intent': intent.to_dict(),
        'discovery': discovery,
        'consultation': consultation,
        'elapsed_seconds': round(perf_counter() - started, 2),
    }
