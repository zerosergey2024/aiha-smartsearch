"""Local AIha SmartSearch consultation, designed for Phi-4 Mini / Ollama.

Start: python -m streamlit run app_local_consultant.py --server.port 8502
Published app.py and the public VPS deployment are not touched.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from consultant_flow import run_consultant_turn
from search import DEFAULT_DB

st.set_page_config(page_title='AIha SmartSearch · ИИ-консультант', page_icon='🧠', layout='wide')


def format_price(rub):
    if not isinstance(rub, (int, float)) or rub <= 0:
        return 'Цена не указана в feed'
    return f'{rub:,.2f} ₽'.replace(',', ' ')


def product_link(url: str, key: str):
    if isinstance(url, str) and url.startswith('https://store.softline.ru/'):
        st.link_button('Открыть товар в Softline', url, key=key)


def render_latest(result: dict):
    intent = result['intent']
    consultation = result['consultation']
    discovery = result['discovery']
    st.markdown('**Что понял ИИ**')
    st.write(intent.get('intent_summary') or 'Не определено')
    st.caption('Категория: ' + (intent.get('category') or 'не определена'))
    if intent.get('constraints'):
        st.write('**Условия покупателя:** ' + ' · '.join(intent['constraints']))

    c1, c2, c3 = st.columns(3)
    c1.metric('Товаров-кандидатов', len(consultation.get('main_results', [])))
    c2.metric('Сравнено решений', len(consultation.get('comparison', [])))
    c3.metric('Время обработки', f"{result['elapsed_seconds']:.2f} c")

    st.markdown('### Найденные товары')
    st.caption('Предварительный подбор по назначению. Проверка каждого требования — в блоке «Соответствие условиям».')
    products = consultation.get('main_results', [])
    if not products:
        st.warning('Подходящие предложения не найдены; не добавляем товары ради количества.')
    for i, p in enumerate(products, 1):
        with st.container(border=True):
            st.write(f'**{i}. {p["name"]}**')
            st.caption(p.get('vendor', '') + ' · ' + p.get('category', ''))
            st.write(format_price(p.get('price_rub')))
            st.caption('В feed: available=true' if p.get('available_flag') else
                       'В feed: available=false — возможность заказа нужно уточнить')
            if p.get('checks'):
                with st.expander('Соответствие условиям'):
                    for condition, state in p['checks'].items():
                        st.write(f'**{condition}:** {state}')
            product_link(p.get('url', ''), f'product_{i}')

    st.markdown('### Короткое сравнение 2–3 вариантов')
    comparison = consultation.get('comparison', [])
    if not comparison:
        st.info('Недостаточно данных для достоверного сравнения.')
    for i, p in enumerate(comparison, 1):
        with st.container(border=True):
            st.write(f'**{i}. {p["name"]}**')
            st.caption(p.get('vendor', ''))
            st.write('**Подтверждённое преимущество:** ' + p.get('advantage', ''))
            st.write('**Ограничение / что проверить:** ' + p.get('limitation', ''))
            with st.expander('Проверка условий и подтверждающая информация'):
                for name, statement in p.get('checks', {}).items():
                    st.write(f'**{name}:** {statement}')
                st.caption(p.get('supporting_description', ''))
            product_link(p.get('url', ''), f'compare_{i}')

    st.markdown('### Что рекомендую выбрать')
    st.success(consultation.get('recommendation') or 'Уточните запрос для подбора предложения.')
    if consultation.get('recommended_product_url'):
        product_link(consultation['recommended_product_url'], 'recommended_product')

    related = consultation.get('related', [])
    if related:
        st.markdown('### Дополнить покупку')
        st.caption('Предложения решают смежные задачи; это не подтверждённые комплекты и не статистика совместных покупок.')
        for i, p in enumerate(related, 1):
            with st.container(border=True):
                st.write(f'**{p["need"]} — {p["name"]}**')
                st.caption(p.get('vendor','') + ' · ' + p.get('category',''))
                st.write(format_price(p.get('price_rub')))
                st.write(p['reason'])
                with st.expander('Условия подбора'):
                    st.caption(p.get('disclaimer', ''))
                product_link(p['url'], f'related_{i}')

    with st.expander('Что важно учитывать при выборе лицензии'):
        st.caption(consultation.get('price_disclaimer', ''))
        st.caption('Все сведения о товарах получены из каталога; отсутствие свойства в feed не означает его отсутствия.')

    question = consultation.get('clarification_question', '').strip()
    if question:
        st.markdown('**Уточняющий вопрос консультанта:** ' + question)
        st.caption('Ответьте при необходимости. Подходящие предложения и ссылки на товары уже доступны выше.')

    if not question:
        st.caption('Если нужно уточнить подбор, напишите дополнительное условие в строке ниже.')

    with st.expander('Как работал агент: категории, поисковые действия и токены'):
        st.write('Модель: ' + str(intent.get('model', '')))
        st.json({'token_usage': intent.get('usage', {}),
                 'categories': discovery.get('categories_examined', []),
                 'queries': discovery.get('query_attempts', []),
                 'constraints': intent.get('constraints', [])}, expanded=False)


# Navigation and search controls mirror the public Streamlit storefront.
st.title('AIha SmartSearch Analytics')
st.caption('Интеллектуальный поиск по каталогу Softline · локальная демонстрация с Phi-4 Mini')

if not Path(DEFAULT_DB).is_file():
    st.error('Не найдена база data/catalog.sqlite. Сначала выполните импорт XML через catalog.py.')
    st.stop()

if 'consultant_turns' not in st.session_state:
    st.session_state.consultant_turns = []
turns = st.session_state.consultant_turns

with st.sidebar:
    st.subheader('Локальная демонстрация')
    st.caption('Phi-4 Mini через Ollama · тот же каталог Softline, что и на публичном сайте.')
    if st.button('Новый диалог', width='stretch'):
        st.session_state.consultant_turns = []
        st.rerun()
    st.caption('Диалог и статистика этой вкладки не отправляются на публичный стенд.')

tab_search, tab_recs, tab_analytics = st.tabs(['🔎 Поиск', '🛒 Рекомендации', '📊 Аналитика'])

with tab_search:
    with st.form('search_form'):
        first_query = st.text_input(
            'Что вы ищете?', value='', max_chars=300,
            placeholder='Опишите потребность, даже если не знаете название продукта',
            disabled=bool(turns),
        )
        a, b = st.columns(2)
        with a:
            segment_options = {'Для бизнеса': 'business', 'Не задан': 'general',
                               'Для частного покупателя': 'individual'}
            segment_label = st.selectbox('Тип покупателя', list(segment_options),
                                         disabled=bool(turns), key='local_segment')
        with b:
            provider_options = {'Phi-4 Mini (локально)': 'ollama'}
            if os.getenv('DEEPSEEK_API_KEY', '').strip():
                provider_options['DeepSeek (облако)'] = 'deepseek'
            provider_label = st.selectbox('Режим', list(provider_options),
                                          disabled=bool(turns), key='local_provider')
        first_submitted = st.form_submit_button('Найти товары', type='primary',
                                                width='stretch', disabled=bool(turns))

    if not turns:
        st.info('Начните с задачи покупателя, например: «Нужно защитить 15 рабочих компьютеров от вирусов».')

    for i, turn in enumerate(turns):
        with st.chat_message('user'):
            st.write(turn['query'])
        with st.chat_message('assistant'):
            if i == len(turns) - 1:
                render_latest(turn['result'])
            else:
                st.caption('Потребность: ' + turn['result']['intent']['intent_summary'])
                st.caption('Условия: ' + ', '.join(turn['result']['intent'].get('constraints', [])))

    next_query = st.chat_input('Уточните потребность или ответьте на вопрос консультанта…',
                               max_chars=300, disabled=not bool(turns))
    message = first_query.strip() if first_submitted else (next_query or '').strip()
    if message:
        with st.spinner('Phi-4 Mini определяет потребность, проверяется каталог и составляется сравнение…'):
            try:
                result = run_consultant_turn(
                    message, turns=turns,
                    provider=provider_options[provider_label],
                    segment=segment_options[segment_label],
                    db=DEFAULT_DB, top=8,
                )
            except Exception as exc:
                st.error('Ошибка поиска: ' + type(exc).__name__ + ': ' + str(exc))
            else:
                st.session_state.consultant_turns.append({'query': message, 'result': result})
                st.rerun()

with tab_recs:
    st.subheader('Альтернативы и сопутствующие решения')
    if not turns:
        st.info('Сначала выполните поиск во вкладке «Поиск».')
    else:
        consultation = turns[-1]['result']['consultation']
        st.write(consultation.get('recommendation') or 'Рекомендация пока не сформирована.')
        related = consultation.get('related', [])
        if related:
            st.subheader('Дополнить покупку')
            for i, item in enumerate(related, 1):
                with st.container(border=True):
                    st.markdown(f'**{i}. {item.get("name", "Товар")}**')
                    st.caption(item.get('category', ''))
                    st.write(format_price(item.get('price_rub')))
                    st.write(item.get('reason', ''))
                    product_link(item.get('url', ''), f'local_rec_{i}')
        else:
            st.info('Подтверждённые смежные предложения не найдены.')
        st.caption('Связанные товары — отдельные предложения, не подтверждённые комплекты.')

with tab_analytics:
    st.subheader('Аналитика локальной демонстрации')
    st.caption('Только запросы текущего диалога, без записи в базу публичного сайта.')
    a, b, c = st.columns(3)
    a.metric('Поисковых обращений', len(turns))
    b.metric('Среднее время', f'{sum(t["result"].get("elapsed_seconds",0) for t in turns)/len(turns):.2f} с' if turns else '—')
    c.metric('Токенов Phi-4 Mini / LLM', sum(int(t['result']['intent'].get('usage', {}).get('total_tokens', 0))
                                            for t in turns))
    if turns:
        with st.expander('Поисковые обращения и ограничения'):
            st.json([{'query': t['query'],
                      'intent': t['result']['intent'].get('intent_summary', ''),
                      'constraints': t['result']['intent'].get('constraints', []),
                      'elapsed_seconds': t['result'].get('elapsed_seconds', 0)}
                     for t in turns], expanded=False)
