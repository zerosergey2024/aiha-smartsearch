"""Unified preview storefront: local Phi-4 Mini or public DeepSeek.

LOCAL (separate port, no changes to app.py):
  python -m streamlit run app_quality.py --server.address 127.0.0.1 --server.port 8503
PUBLIC STAGING (do not switch nginx until verified):
  SMARTSEARCH_PUBLIC=1 SMARTSEARCH_ENABLE_SEMANTIC=1 ... streamlit run app_quality.py
Rollback: continue running the original app.py or set SMARTSEARCH_SEARCH_MODE=hybrid.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from agent import AgentResult
from quality_quota import reserve_paid_calls
from quality_runtime import legacy_result_as_quality, run_quality_turn, total_token_usage
from search import DEFAULT_DB
from semantic_index import DEFAULT_INDEX, load_encoder, load_index
from storage import get_metrics, log_search, provider_summary

st.set_page_config(page_title='AIha SmartSearch Analytics', page_icon='🔎', layout='wide')
PUBLIC = os.getenv('SMARTSEARCH_PUBLIC', '').strip() == '1'
HAS_DEEPSEEK = bool(os.getenv('DEEPSEEK_API_KEY', '').strip())
SEMANTIC_ENABLED = os.getenv('SMARTSEARCH_ENABLE_SEMANTIC', '1') == '1'


def price_text(value):
    if not isinstance(value, (int, float)) or value <= 0:
        return 'Цена в каталоге не указана'
    return f'{value:,.2f} ₽'.replace(',', ' ')


def softline_link(url: str, key: str):
    if isinstance(url, str) and url.startswith('https://store.softline.ru/'):
        st.link_button('Открыть товар в Softline', url, key=key)


def render_product(item: dict, idx: int, prefix: str):
    with st.container(border=True):
        st.markdown(f'**{idx}. {item.get("name", "Товар")}**')
        st.caption(' · '.join(v for v in (item.get('vendor',''), item.get('category','')) if v))
        st.write(price_text(item.get('price_rub')))
        status = item.get('available_flag', item.get('available_in_feed'))
        st.caption('В feed: available=true' if status else 'В feed: available=false — не подтверждён складской остаток')
        fit = item.get('functional_fit')
        if isinstance(fit, int):
            st.caption('Оценка назначения LLM: ' + str(fit) + '/3. Проверка не гарантирует свойства лицензии.')
        if item.get('llm_reason') and item.get('evidence_verified'):
            st.write('**Почему подходит:** ' + str(item['llm_reason']))
        checks = item.get('checks') or {}
        if checks:
            with st.expander('Соответствие условиям'):
                for name, result in checks.items():
                    st.write(f'**{name}:** {result}')
        softline_link(item.get('url', ''), f'{prefix}_{idx}')


def render_latest(result: dict, prefix: str = 'last'):
    intent = result.get('intent', {})
    consultation = result.get('consultation', {})
    quality = result.get('quality', {})
    st.markdown('### Что понял агент')
    st.write(intent.get('intent_summary') or 'Интерпретация не сформирована')
    st.caption('Категория: ' + (intent.get('category') or 'не определена'))
    if quality.get('fallback_rule_class'):
        st.caption('Резервная проверка назначения: ' + str(quality['fallback_rule_class']) + ' (по тексту запроса, без LLM)')
    if intent.get('constraints'):
        st.write('**Условия покупателя:** ' + ' · '.join(intent['constraints']))
    c1, c2, c3 = st.columns(3)
    c1.metric('В исходной выборке', quality.get('source_candidate_count', len(consultation.get('main_results', []))))
    c2.metric('Подходящих предложений', len(consultation.get('main_results', [])))
    c3.metric('Время обработки', f"{result.get('elapsed_seconds', 0):.2f} с")
    if quality.get('search_mode') == 'quality':
        if quality.get('rerank_fallback'):
            st.info('Интеллектуальная оценка не прошла проверку. Показаны результаты резервного гибридного поиска.')
        else:
            st.caption('Интеллектуальное ранжирование: проверено по каталогу; полнота оценки ' +
                       str(round(float(quality.get('coverage') or 0) * 100)) + '%.')
    elif quality.get('search_mode') != 'rules':
        st.caption('Режим: ' + str(quality.get('retrieval_mode') or 'поиск по каталогу'))
    if 'ошибка E5' in str(quality.get('retrieval_mode') or '') or 'отсутствует' in str(quality.get('retrieval_mode') or ''):
        st.warning('E5 в этом окружении недоступен. Использован текстовый поиск, не семантический индекс.')

    st.subheader('Подходящие предложения из каталога')
    products = consultation.get('main_results') or []
    if not products:
        st.warning('Достоверно подходящих товаров не найдено. Не добавляем случайные позиции ради количества.')
    for i, product in enumerate(products, 1):
        render_product(product, i, prefix + '_product')
    unverified = quality.get('unverified_signature_options') or []
    if not products and unverified:
        st.subheader('СЭД, для которых нужно проверить электронную подпись')
        st.warning('Системы документооборота найдены по назначению, но в каталоге не '
                   'подтверждены юридически значимое подписание и обмен с внешними '
                   'контрагентами. Это НЕ рекомендации к покупке.')
        for i, product in enumerate(unverified, 1):
            with st.container(border=True):
                st.write('**' + str(product.get('name') or 'СЭД') + '**')
                st.caption(str(product.get('category') or ''))
                st.write('Требуется подтверждение поддержки электронной подписи, '
                         'юридической значимости и согласования с контрагентами.')
                softline_link(str(product.get('url') or ''), prefix + f'_unverified_{i}')

    comparisons = consultation.get('comparison') or []
    if comparisons:
        st.subheader('Короткое сравнение решений' if len(comparisons) > 1 else 'Почему предложено это решение')
        for i, item in enumerate(comparisons, 1):
            with st.container(border=True):
                st.write('**' + str(item.get('name', '')) + '**')
                st.write('**Почему этот товар в подборе:** ' + str(item.get('advantage', '')))
                st.write('**Что уточнить:** ' + str(item.get('limitation', '')))
                softline_link(item.get('url', ''), prefix + f'_compare_{i}')

    if consultation.get('recommendation'):
        st.subheader('Что рекомендую выбрать')
        st.write(consultation['recommendation'])
        softline_link(consultation.get('recommended_product_url',''), prefix + '_choice')

    related = consultation.get('related') or []
    if related:
        st.subheader('Дополнить покупку')
        st.caption('Смежные задачи, а не утверждение о совместимости или совместных покупках.')
        for i, item in enumerate(related, 1):
            with st.container(border=True):
                st.write('**' + str(item.get('need', 'Сопутствующее решение')) + ': ' + str(item.get('name','')) + '**')
                st.caption(str(item.get('category','')))
                st.write(price_text(item.get('price_rub')))
                st.write(str(item.get('reason','')))
                if item.get('disclaimer'):
                    st.caption(str(item['disclaimer']))
                softline_link(item.get('url',''), prefix + f'_related_{i}')

    question = consultation.get('clarification_question')
    if question:
        st.write('**Уточняющий вопрос:** ' + str(question))
    with st.expander('Технический аудит: токены, этапы, условия и источники'):
        st.json({
            'mode': quality.get('search_mode'), 'retrieval': quality.get('retrieval_mode'),
            'fallback': quality.get('rerank_fallback'),
            'coverage': quality.get('coverage'), 'reason': quality.get('reason'),
            'source_candidate_count': quality.get('source_candidate_count'),
            'selected_primary_count': len(consultation.get('main_results', [])),
            'primary_ids': quality.get('primary_ids', []),
            'related_ids': quality.get('related_ids', []),
            'manual_review_count': quality.get('manual_review_count'),
            'unverified_signature_count': len(quality.get('unverified_signature_options') or []),
            'fallback_rule_class': quality.get('fallback_rule_class', ''),
            'intent_usage': intent.get('usage', {}),
            'rerank_usage': quality.get('usage', {}),
            'total_usage': total_token_usage(result),
            'categories': result.get('discovery', {}).get('categories_examined', []),
            'query_attempts': result.get('discovery', {}).get('query_attempts', []),
            'price_notice': consultation.get('price_disclaimer', ''),
        }, expanded=False)


@st.cache_resource(show_spinner=False)
def shared_e5():
    """One CPU model/index per Streamlit worker; never reload for each message."""
    idx = load_index(DEFAULT_INDEX, DEFAULT_DB)
    encoder = load_encoder(idx['manifest']['model'])
    return encoder, idx


st.title('AIha SmartSearch Analytics')
st.caption('Интеллектуальный поиск по каталогу Softline · ' +
           ('DeepSeek (облако)' if PUBLIC else 'Phi-4 Mini (локально)'))
if not Path(DEFAULT_DB).is_file():
    st.error('Нет data/catalog.sqlite. Сначала подготовьте каталог.')
    st.stop()

if 'quality_turns' not in st.session_state:
    st.session_state.quality_turns = []
turns = st.session_state.quality_turns

with st.sidebar:
    st.subheader('Параметры демонстрации')
    st.caption('Модель: ' + ('DeepSeek Flash' if PUBLIC else 'Phi-4 Mini через Ollama'))
    segment_map = {'Для бизнеса': 'business', 'Не задан': 'general',
                   'Для частного покупателя': 'individual'}
    buyer_type = st.selectbox('Тип покупателя', list(segment_map),
                              index=0, disabled=bool(turns), key='quality_buyer_type')
    if PUBLIC:
        search_mode = os.getenv('SMARTSEARCH_SEARCH_MODE', 'quality').strip().lower()
        if search_mode not in ('quality', 'hybrid', 'lexical'):
            search_mode = 'quality'
        st.caption('Режим поиска: ' + search_mode)
    else:
        search_modes = {'FTS5 + E5 + Phi-4 Mini (проверка назначения)': 'quality',
                        'FTS5 + E5 (без повторного вызова LLM)': 'hybrid',
                        'FTS5 (экономный режим)': 'lexical'}
        mode_label = st.selectbox('Качество поиска', list(search_modes),
                                  disabled=bool(turns), key='quality_search_mode')
        search_mode = search_modes[mode_label]
    if st.button('Новый диалог', use_container_width=True):
        st.session_state.quality_turns = []
        st.rerun()
    st.caption('В локальном режиме диалог хранится в памяти этой вкладки. Не вводите личные данные в публичный поиск.')

tab_search, tab_recs, tab_analytics = st.tabs(['🔎 Поиск', '🛒 Рекомендации', '📊 Аналитика'])

with tab_search:
    st.caption('Что вы ищете?' if not turns else 'Продолжение диалога')
    for idx, turn in enumerate(turns):
        with st.chat_message('user'):
            st.write(turn['query'])
        with st.chat_message('assistant'):
            if idx == len(turns)-1:
                render_latest(turn['result'], prefix='last')
            else:
                old = turn['result'].get('intent', {})
                st.caption('Потребность: ' + str(old.get('intent_summary','')))
                if old.get('constraints'):
                    st.caption('Условия: ' + ' · '.join(old['constraints']))
    # Exactly ONE input field is visible at any stage of the buyer journey.
    # Streamlit keeps the initial query and refinements in this same control.
    buyer_message = st.chat_input(
        'Опишите, что вы ищете…' if not turns else
        'Уточните запрос или задайте вопрос консультанту…',
        max_chars=300, key='quality_buyer_message')
    query = str(buyer_message or '').strip()
    if query:
        provider = 'deepseek' if PUBLIC else 'ollama'
        requested_mode = search_mode
        permitted = True
        fallback_cause = ''
        encoder = data = None
        if SEMANTIC_ENABLED and requested_mode != 'lexical' and Path(DEFAULT_INDEX).is_file():
            try:
                encoder, data = shared_e5()
            except Exception as exc:
                st.warning('E5 недоступен: ' + type(exc).__name__ + '. Выполняется текстовый поиск.')
        if PUBLIC:
            if not HAS_DEEPSEEK:
                permitted = False
                fallback_cause = 'Не настроен ключ DeepSeek'
            else:
                # One interpretation + one optional rerank. A quota admission
                # is reserved atomically before any network call.
                try:
                    permitted = reserve_paid_calls(2 if requested_mode == 'quality' else 1)
                    if not permitted:
                        fallback_cause = 'Исчерпана дневная квота обращений к DeepSeek'
                except Exception as exc:
                    permitted = False
                    fallback_cause = 'Ошибка учёта квоты: ' + type(exc).__name__
        with st.spinner('Понимаем потребность → ищем товары → проверяем назначение…'):
            if not permitted:
                st.warning((fallback_cause or 'LLM недоступна') + '. Включён резервный поиск по тексту и смыслу с функциональным фильтром.')
                output = legacy_result_as_quality(
                    query, segment=segment_map[buyer_type], db=DEFAULT_DB,
                    index=DEFAULT_INDEX if SEMANTIC_ENABLED else Path('data/no_index.npz'),
                    turns=turns, encoder=encoder, index_data=data)
            else:
                if not SEMANTIC_ENABLED:
                    requested_mode = 'lexical'
                try:
                    output = run_quality_turn(
                        query, turns=turns, provider=provider,
                        segment=segment_map[buyer_type], search_mode=requested_mode,
                        db=DEFAULT_DB, index=DEFAULT_INDEX,
                        top=6, encoder=encoder, index_data=data)
                except Exception as exc:
                    st.warning('ИИ-поиск недоступен (' + type(exc).__name__ + '). Выполняется резервный поиск.')
                    output = legacy_result_as_quality(
                    query, segment=segment_map[buyer_type], db=DEFAULT_DB,
                    index=DEFAULT_INDEX if SEMANTIC_ENABLED else Path('data/no_index.npz'),
                    turns=turns, encoder=encoder, index_data=data)
            st.session_state.quality_turns.append({'query': query, 'result': output})
            if PUBLIC:
                try:
                    q = output.get('quality', {})
                    intent = output.get('intent', {})
                    consulting = output.get('consultation', {})
                    events = [{'action':'llm_fallback'}] if q.get('rerank_fallback') else []
                    audit = AgentResult(query=query,
                         interpreted_query=str(intent.get('intent_summary', '')),
                         segment=segment_map[buyer_type],
                         products=list(consulting.get('main_results', [])),
                         related=list(consulting.get('related', [])),
                         steps=events, usage=total_token_usage(output),
                         elapsed_seconds=output.get('elapsed_seconds', 0))
                    log_search(audit, 'deepseek' if permitted else 'rules')
                except Exception:
                    st.warning('Поиск выполнен, но журнал не обновился.')
            st.rerun()

with tab_recs:
    st.subheader('Рекомендации и дополнительные покупки')
    if not turns:
        st.info('Сначала выполните поиск.')
    else:
        latest = turns[-1]['result'].get('consultation', {})
        st.write(latest.get('recommendation', ''))
        softline_link(latest.get('recommended_product_url', ''), 'tab_rec_link')
        for idx, related in enumerate(latest.get('related', []), 1):
            with st.container(border=True):
                st.write('**' + str(related.get('name', '')) + '**')
                st.caption(str(related.get('need', 'Сопутствующая потребность')))
                st.write(str(related.get('reason', '')))
                st.write(price_text(related.get('price_rub')))
                if related.get('disclaimer'):
                    st.caption(str(related['disclaimer']))
                softline_link(related.get('url', ''), f'tab_related_{idx}')
        if not latest.get('related'):
            st.caption('Для данного запроса смежное предложение по каталогу не подтверждено.')

with tab_analytics:
    st.subheader('Аналитика поиска')
    if PUBLIC:
        try:
            metrics = get_metrics()
            a, b, c = st.columns(3)
            a.metric('Поисков', int(metrics['searches']))
            b.metric('Без основного товара', int(metrics['no_primary']))
            c.metric('Среднее время', f"{float(metrics['avg_seconds']):.2f} с")
            st.caption('Публичная аналитика: только агрегированные показатели, без текстов запросов посетителей.')
            st.write('Поисковые обращения по режимам')
            st.dataframe(provider_summary(), use_container_width=True)
        except Exception as exc:
            st.error('Статистика недоступна: ' + type(exc).__name__)
    else:
        a, b, c = st.columns(3)
        a.metric('Обращений в этой вкладке', len(turns))
        b.metric('Суммарное время', f"{sum(t['result'].get('elapsed_seconds',0) for t in turns):.2f} с")
        c.metric('Токенов LLM', sum(total_token_usage(t['result']).get('total_tokens',0) for t in turns))
        if turns:
            st.json([{'query':t['query'], 'quality':t['result'].get('quality', {}),
                      'seconds':t['result'].get('elapsed_seconds',0)} for t in turns], expanded=False)
