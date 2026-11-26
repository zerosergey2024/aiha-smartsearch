"""AIha SmartSearch Analytics — Streamlit UI for the verified agent/catalog.

From the project root:
    python -m streamlit run app.py --server.port 8501

On Windows, pass DEEPSEEK_API_KEY in the current terminal to enable DeepSeek.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from agent import AgentResult, run_agent
from quota import reserve_llm_call
from recommendations import enrich_with_recommendations
from search import DEFAULT_DB
from storage import get_metrics, log_search, recent_events, top_queries, unmet_queries

st.set_page_config(page_title='AIha SmartSearch Analytics', page_icon='🔎', layout='wide')

SEGMENTS = {
    'Не задан': 'general',
    'Для бизнеса': 'business',
    'Для частного покупателя': 'individual',
}
PROVIDERS = {
    'DeepSeek (ИИ-агент)': 'deepseek',
    'Правила (без API)': 'rules',
}


def _price(item: dict) -> str:
    value = item.get('price_rub')
    if value is None:
        return 'Цена в каталоге не указана'
    return f'{value:,.2f} ₽'.replace(',', ' ')


def _product(item: dict, index: int) -> None:
    with st.container(border=True):
        st.markdown(f'**{index}. {item.get("name", "Товар без названия")}**')
        st.caption(item.get('category') or 'Категория не указана')
        a, b = st.columns([1, 2])
        with a:
            st.write(_price(item))
        with b:
            status = ('В feed: available=true' if item.get('available_flag')
                      else 'В feed: available=false · доступность уточняется')
            st.caption(status)
        if item.get('reason'):
            st.info('Почему предложено: ' + item['reason'])
            st.caption(item.get('basis', ''))
        url = item.get('url', '')
        if isinstance(url, str) and url.startswith('https://store.softline.ru/'):
            st.link_button('Открыть карточку в Softline', url)
        else:
            st.warning('Ссылка на карточку требует проверки.')


def _products(title: str, items: list[dict]) -> None:
    if not items:
        return
    st.subheader(title)
    for i, item in enumerate(items, 1):
        _product(item, i)


st.title('AIha SmartSearch Analytics')
st.caption('Интеллектуальный поиск по предоставленному каталогу Softline · конкурсный прототип')

if not Path(DEFAULT_DB).is_file():
    st.error('База товаров не найдена: data/catalog.sqlite. Сначала выполните импорт через catalog.py.')
    st.stop()

has_key = bool(os.getenv('DEEPSEEK_API_KEY', '').strip())
public_mode = os.getenv('SMARTSEARCH_PUBLIC', '').strip() == '1'
semantic_enabled = os.getenv('SMARTSEARCH_ENABLE_SEMANTIC', '1') == '1'
if 'latest_result' not in st.session_state:
    st.session_state.latest_result = None
if 'latest_provider' not in st.session_state:
    st.session_state.latest_provider = None

tab_search, tab_recs, tab_analytics = st.tabs(['🔎 Поиск', '🛒 Рекомендации', '📊 Аналитика'])

with tab_search:
    with st.form('search_form'):
        query = st.text_input('Что вы ищете?',
                              value='Нужен офисный пакет для небольшой компании',
                              max_chars=300,
                              help='Можно вводить разговорные фразы, сокращения и названия продуктов.')
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            segment_name = st.selectbox('Тип покупателя', list(SEGMENTS), index=1)
        with col_b:
            provider_options = (list(PROVIDERS) if has_key else ['Правила (без API)'])
            provider_name = st.selectbox('Режим', provider_options, index=0)
        with col_c:
            semantic = st.checkbox('E5: семантическое ранжирование', value=False,
                                   disabled=not semantic_enabled,
                                   help=('E5 отключён на публичном VPS для экономии памяти.'
                                         if not semantic_enabled else
                                         'Включайте только если модель E5 уже загружена на компьютер.'))
        submitted = st.form_submit_button('Найти товары', type='primary', width='stretch')

    if not has_key:
        st.info('DeepSeek API-ключ не задан в текущем терминале. Доступен поиск по правилам; API можно подключить позднее.')

    if submitted:
        if not query.strip():
            st.warning('Введите поисковый запрос.')
        else:
            provider = PROVIDERS[provider_name]
            if public_mode and provider == 'deepseek':
                try:
                    permitted = reserve_llm_call()
                except Exception:
                    # Fail closed: never spend money if the budget store is unavailable.
                    permitted = False
                if not permitted:
                    provider = 'rules'
                    st.warning('Дневной лимит DeepSeek для публичной демоверсии исчерпан. '
                               'Поиск выполнится без платного API.')
            with st.spinner('Агент анализирует запрос и проверяет каталог…'):
                try:
                    result = run_agent(query=query.strip(), db=DEFAULT_DB, top=4,
                                       segment=SEGMENTS[segment_name], provider=provider,
                                       semantic=semantic)
                except Exception as exc:
                    st.error(f'Поиск не выполнен: {type(exc).__name__}: {exc}')
                else:
                    try:
                        enrich_with_recommendations(result, db=DEFAULT_DB, limit=3)
                    except Exception as rec_exc:
                        result.steps.append({'action': 'recommendation_error',
                                             'details': type(rec_exc).__name__})
                        st.warning('Поиск выполнен, но модуль рекомендаций недоступен.')
                    st.session_state.latest_result = result
                    st.session_state.latest_provider = provider
                    try:
                        log_search(result, provider)
                    except Exception as exc:
                        st.warning(f'Поиск выполнен, но сохранить журнал не удалось: {exc}')

    answer: AgentResult | None = st.session_state.latest_result
    if answer is not None:
        st.subheader('Что понял агент')
        st.write(answer.interpretation or 'Интерпретация не сформирована.')
        if answer.interpreted_query:
            st.caption(f'Поисковая формулировка: {answer.interpreted_query}')
        a, b, c, d = st.columns(4)
        a.metric('Подходящие', len(answer.products))
        b.metric('Альтернативы', len(answer.alternatives))
        c.metric('Сопутствующие', len(answer.related))
        d.metric('Время поиска', f'{answer.elapsed_seconds:.2f} с')

        _products('Подходящие товары', answer.products)
        _products('Альтернативные решения', answer.alternatives)
        _products('Сопутствующие товары', answer.related)

        shown = len(answer.products) + len(answer.alternatives) + len(answer.related)
        if shown < 4:
            st.info(f'Найдено {shown} подходящих или связанных предложений. '
                    'Мы не добавляем вымышленные или явно нерелевантные товары ради количества.')
        if answer.clarification:
            st.info(answer.clarification)
        st.caption('Цены и признак available отображаются по feed; признак available не подтверждает складской остаток.')
        with st.expander('Журнал действий агента и расход токенов'):
            st.json(answer.steps, expanded=False)
            st.write('Расход токенов DeepSeek:', answer.usage or {'total_tokens': 0})
    else:
        st.info('Введите запрос и нажмите «Найти товары».')

with tab_recs:
    st.subheader('Альтернативы и сопутствующие решения')
    answer = st.session_state.latest_result
    if answer is None:
        st.info('Сначала выполните поиск во вкладке «Поиск».')
    else:
        _products('Альтернативные продукты', answer.alternatives)
        _products('Сопутствующие решения', answer.related)
        if not answer.alternatives and not answer.related:
            st.info('Для данного запроса нет подтверждённых рекомендаций по правилам демоверсии.')
        st.caption('Подбор смежных задач основан на переданном товарном feed. Это не данные о совместных покупках. '
                   'Совместимость, цены и наличие следует проверять в карточке товара; сайты вендоров пока не интегрированы.')

with tab_analytics:
    st.subheader('Аналитика работы прототипа')
    st.caption('Это реальные запросы, сделанные в данной демонстрации, '
               'а не история поиска посетителей store.softline.ru.')
    try:
        metrics = get_metrics()
        a, b, c, d = st.columns(4)
        a.metric('Поисков', int(metrics['searches']))
        b.metric('Без результатов', int(metrics['zero_result']))
        c.metric('Без основного товара', int(metrics['no_primary']))
        d.metric('Среднее время', f"{float(metrics['avg_seconds']):.2f} с")
        e, f = st.columns(2)
        e.metric('Всего токенов LLM', int(metrics['tokens']))
        f.metric('Переходов на резервную логику', int(metrics['llm_fallbacks']))

        st.subheader('Популярные запросы')
        top = top_queries()
        if top:
            st.dataframe(top, width='stretch', hide_index=True)
        else:
            st.info('Пока нет поисковых запросов.')
        st.subheader('Запросы без подходящего основного товара')
        missed = unmet_queries()
        if missed:
            st.dataframe(missed, width='stretch', hide_index=True)
        else:
            st.success('Пока таких запросов не зарегистрировано.')
        with st.expander('Последние обращения'):
            st.dataframe(recent_events(), width='stretch', hide_index=True)
        st.caption('Запросы сохраняются локально в data/search_events.sqlite для расчёта статистики. '
                   'Не вводите персональные данные в публичный демонстрационный поиск.')
    except Exception as exc:
        st.error(f'Не удалось прочитать аналитику: {type(exc).__name__}: {exc}')
