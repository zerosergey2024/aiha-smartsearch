"""Single search/consultation orchestration for the local and public Streamlit preview.

Never changes the working app.py. LLM rerank can be disabled or rolled back
without modifying the catalog, E5 index, or the user's conversation.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from consultant import compile_consultation
from consultant_addons import suggest_addons
from consultant_flow import history_from_turns, last_agent_question
from intent import IntentResult, interpret_buyer
from intent_search import discover_candidates
from quality_reranker import rerank_quality, choose_for_display
from search import DEFAULT_DB
from semantic_index import DEFAULT_INDEX
from semantic_pilot import _primary_candidate, discover_hybrid

SEARCH_MODES = ('quality', 'hybrid', 'lexical')


def _gate_discovery(intent: IntentResult, discovery: dict) -> tuple[dict, int]:
    """Apply the SAME purpose gate in normal and fallback modes.

    Search adapters return catalog-backed records with ``source``. Synthetic
    test adapters without a source are left alone, but real catalog results
    never bypass purpose/category checks just because the LLM timed out.
    """
    original = list(discovery.get('candidates', []))
    safe = [item for item in original
            if not item.get('source') or _primary_candidate(
                str(item.get('name') or ''), str(item.get('category') or ''), intent)]
    out = dict(discovery)
    out['intent'] = intent.to_dict()
    out['candidates'] = safe
    out['purpose_gate'] = {'checked': len(original), 'accepted': len(safe),
                           'excluded': len(original) - len(safe)}
    return out, len(original) - len(safe)


def _fallback_intent(query: str, *, segment: str = 'business',
                     turns: list[dict] | None = None) -> IntentResult:
    """Construct an explicitly UNINTERPRETED need, no fake LLM conclusion.

    The verbatim customer need still drives FTS and E5; previous dialogue
    context is reused only for short follow-up utterances.
    """
    context = query
    previous = list(turns or [])
    if len(query.strip()) < 55 and previous:
        previous_query = previous[-1].get('query')
        if isinstance(previous_query, str) and previous_query.strip():
            context = previous_query + ' ' + query
    return IntentResult(original_query=context, segment=segment,
        intent_summary='Поиск по тексту потребности (LLM недоступна)',
        category='', product_type=context, brand='',
        constraints=[], search_queries=[context],
        clarification_question='', provider='fallback', model='FTS5 + E5')


def run_quality_turn(query: str, *, turns: list[dict[str, Any]] | None = None,
                     provider: str = 'ollama', segment: str = 'business',
                     search_mode: str = 'quality', db: Path = DEFAULT_DB,
                     index: Path = DEFAULT_INDEX, top: int = 6,
                     encoder: Any = None, index_data: dict | None = None) -> dict:
    """Interpret, retrieve, optionally rerank, compile evidence-based advice.

    Search modes:
      quality: FTS5+E5 -> evidence-gated LLM rerank (fallback: unchanged hybrid)
      hybrid:  FTS5+E5 only (no second LLM call)
      lexical: category+FTS5 without E5, no second LLM call

    The second LLM pass never invents offers, pricing, or licensing facts.
    """
    query = query.strip()
    if not 1 <= len(query) <= 300:
        raise ValueError('Введите запрос длиной от 1 до 300 символов')
    if search_mode not in SEARCH_MODES:
        raise ValueError('Неизвестный режим поиска')
    if provider not in ('ollama', 'deepseek'):
        raise ValueError('provider должен быть ollama либо deepseek')
    if not 4 <= top <= 12:
        raise ValueError('top должен быть в диапазоне 4–12')
    if not Path(db).is_file():
        raise FileNotFoundError(f'Каталог не найден: {db}')
    turns = list(turns or [])
    started = perf_counter()
    intent = interpret_buyer(
        query, segment=segment, provider=provider,
        history=history_from_turns(turns),
        full_history=[t['query'] for t in turns if isinstance(t.get('query'), str)],
        last_question=last_agent_question(turns),
    )
    # The explicit lexical mode is a reversible low-memory fallback.
    if search_mode == 'lexical':
        discovery = discover_candidates(intent, db=Path(db), top=top)
        retrieval_mode = 'FTS5 + категории'
    elif not Path(index).is_file():
        discovery = discover_candidates(intent, db=Path(db), top=top)
        retrieval_mode = 'FTS5 (E5-индекс отсутствует)'
    else:
        try:
            discovery = discover_hybrid(intent, db=Path(db), index=Path(index),
                                        top=top, encoder=encoder, index_data=index_data)
        except (ValueError, RuntimeError, FileNotFoundError, OSError) as exc:
            discovery = discover_candidates(intent, db=Path(db), top=top)
            retrieval_mode = 'FTS5 (ошибка E5: ' + type(exc).__name__ + ')'
        else:
            retrieval_mode = 'FTS5 + E5'

    # Keep one verified candidate pool for reranking, hybrid-only and
    # incomplete LLM fallback. The reranker never sees unfiltered products.
    discovery, excluded = _gate_discovery(intent, discovery)

    selection = {'mode': retrieval_mode, 'fallback': False, 'complete': False,
                 'coverage': None, 'reason': 'LLM-ранжирование отключено',
                 'usage': {}, 'primary': [], 'related': [], 'rejected': [],
                 'manual_review': [], 'baseline': list(discovery.get('candidates', []))}
    if search_mode == 'quality':
        selection = rerank_quality(intent, discovery, db=Path(db), provider=provider,
                                   max_candidates=top)
        # A complete LLM rejection means NO primary offers, not the baseline.
        # choose_for_display() is intentionally conservative for diagnostics,
        # but a customer storefront must not promote rejected candidates.
        if selection.get('complete') and not selection.get('fallback'):
            shown = list(selection.get('primary') or [])[:4]
        else:
            shown = choose_for_display(selection, top=4)
    else:
        shown = list(discovery.get('candidates', []))[:4]

    # Defense in depth: no candidate becomes a recommendation after
    # the rerank fallback unless it passes exactly the same purpose check.
    shown, excluded_after = _gate_discovery(intent, {'candidates': shown})
    shown = shown['candidates']
    # The consultation only sees selected catalog entries.  An LLM's adjacent
    # products are NOT silently promoted to purchasable main results.
    chosen = dict(discovery)
    chosen['candidates'] = shown
    consultation = compile_consultation(chosen, db=Path(db), max_options=3)
    if len(turns) >= 2:
        consultation['clarification_question'] = ''
    consultation['related'] = suggest_addons(intent.to_dict(),
                                              consultation.get('main_results', []),
                                              db=Path(db), limit=2)
    return {
        'intent': intent.to_dict(), 'discovery': chosen,
        'consultation': consultation,
        'quality': {
            'search_mode': search_mode, 'retrieval_mode': retrieval_mode,
            'rerank_fallback': bool(selection.get('fallback')) if search_mode == 'quality' else None,
            'coverage': selection.get('coverage'),
            'complete': bool(selection.get('complete')),
            'reason': selection.get('reason', ''),
            'usage': selection.get('usage', {}),
            'primary_ids': [str(p.get('offer_id')) for p in selection.get('primary', [])],
            'related_ids': [str(p.get('offer_id')) for p in selection.get('related', [])],
            'manual_review_count': len(selection.get('manual_review', [])),
            'source_candidate_count': len(discovery.get('candidates', [])),
            'purpose_gate_excluded': excluded + excluded_after,
        },
        'elapsed_seconds': round(perf_counter()-started, 2),
    }


def total_token_usage(result: dict) -> dict[str, int]:
    """Combined intent+rerank token usage for analytics/economics."""
    a = result.get('intent', {}).get('usage', {}) or {}
    b = result.get('quality', {}).get('usage', {}) or {}
    return {name: int(a.get(name) or 0) + int(b.get(name) or 0)
            for name in ('prompt_tokens', 'completion_tokens', 'total_tokens')}


def legacy_result_as_quality(query: str, *, segment: str,
                             db: Path = DEFAULT_DB, index: Path = DEFAULT_INDEX,
                             turns: list[dict] | None = None, encoder: Any = None,
                             index_data: dict | None = None) -> dict:
    """LLM unavailable: same FTS5+E5 purpose gate, never legacy rule-only cards.

    Uses customer wording rather than pretending that a model classified it.
    No API calls; safe when quota is exhausted or cloud API fails.
    """
    started = perf_counter()
    intent = _fallback_intent(query, segment=segment, turns=turns)
    retrieval_mode = 'FTS5 (E5-индекс отсутствует)'
    if Path(index).is_file():
        try:
            disc = discover_hybrid(intent, db=Path(db), index=Path(index),
                                    top=8, encoder=encoder, index_data=index_data)
        except (ValueError, RuntimeError, FileNotFoundError, OSError):
            disc = discover_candidates(intent, db=Path(db), top=8)
            retrieval_mode = 'FTS5 (сбой E5)'
        else:
            retrieval_mode = 'FTS5 + E5'
    else:
        disc = discover_candidates(intent, db=Path(db), top=8)
    disc, excluded = _gate_discovery(intent, disc)
    selected = dict(disc)
    selected['candidates'] = disc['candidates'][:4]
    consultation = compile_consultation(selected, db=Path(db), max_options=3)
    if turns and len(turns) >= 2:
        consultation['clarification_question'] = ''
    consultation['related'] = suggest_addons(intent.to_dict(),
                                              consultation.get('main_results', []),
                                              db=Path(db), limit=2)
    return {
        'intent': intent.to_dict(), 'discovery': selected,
        'consultation': consultation,
        'quality': {'search_mode': 'hybrid', 'retrieval_mode': retrieval_mode,
                    'rerank_fallback': True, 'coverage': None, 'complete': False,
                    'reason': 'LLM недоступна; проверенный гибридный поиск',
                    'purpose_gate_excluded': excluded, 'usage': {}},
        'elapsed_seconds': round(perf_counter()-started, 2),
    }
