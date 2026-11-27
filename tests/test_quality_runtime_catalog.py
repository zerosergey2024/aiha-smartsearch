"""Smoke integration against the actual Softline SQLite feed (without live LLM)."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from intent import IntentResult
from quality_runtime import run_quality_turn

DB = Path(__file__).resolve().parents[1] / 'data' / 'catalog.sqlite'


def _products(ids):
    with sqlite3.connect(DB) as conn:
        products = []
        for sku in ids:
            row = conn.execute('''SELECT offer_id,name,category_name,url,price,available,vendor
                         FROM offers WHERE offer_id=?''', (sku,)).fetchone()
            assert row
            products.append({'offer_id':str(row[0]), 'name':row[1], 'category':row[2],
                'url':row[3], 'price_rub':float(row[4]) if row[4] else None,
                'available_flag':bool(row[5]),'vendor':row[6],
                'retrieval_score':1,'source':'семантический E5','checks':{}})
        return products


@pytest.mark.skipif(not DB.exists(), reason='Нужна реальная база Softline')
def test_catalog_crm_accepted_llm_ids_preserved():
    intent=IntentResult(original_query='Хочу видеть клиентов для 8 менеджеров',
         segment='business', intent_summary='CRM для бизнеса',category='CRM/ERP-системы',
         product_type='CRM',brand='',constraints=['8 пользователей',
         'Доступ через браузер без установки программы'],search_queries=['CRM'])
    ids=['420941','529819','514031','371375','14525']
    products=_products(ids)
    disc={'intent':intent.to_dict(),'candidates':products,
          'categories_examined':[], 'query_attempts':[]}
    quality={'fallback':False,'complete':True,'coverage':1,'usage':{},
            'primary':products[:4],'related':products[4:], 'rejected':[],
            'manual_review':[], 'reason':'Подтверждено'}
    with (patch('quality_runtime.interpret_buyer',return_value=intent),
          patch('quality_runtime.discover_hybrid',return_value=disc),
          patch('quality_runtime.rerank_quality',return_value=quality)):
        outcome=run_quality_turn('Хочу видеть клиентов для 8 менеджеров',
            provider='deepseek',search_mode='quality', db=DB,index=DB,top=6)
    shown={x['offer_id'] for x in outcome['consultation']['main_results']}
    assert shown and shown <= set(ids[:4])
    assert '14525' not in shown, 'Нельзя предлагать дополнение к CRM как основную CRM'
    assert all(x['url'].startswith('https://store.softline.ru/') for x in
               outcome['consultation']['main_results'])


@pytest.mark.skipif(not DB.exists(), reason='Нужна реальная база Softline')
def test_catalog_document_flow_core_after_valid_llm():
    intent=IntentResult(original_query='Нужен электронный документооборот',
         segment='business',intent_summary='Электронный документооборот',
         category='Программное обеспечение для работы с документами',
         product_type='СЭД электронный документооборот',brand='',constraints=[],
         search_queries=['электронный документооборот'])
    products=_products(['341010','475126','51302','433871'])
    disc={'intent':intent.to_dict(),'candidates':products,
          'categories_examined':[], 'query_attempts':[]}
    quality={'fallback':False,'complete':True,'coverage':1,'usage':{},
            'primary':products,'related':[], 'rejected':[],
            'manual_review':[], 'reason':'Подтверждено'}
    with (patch('quality_runtime.interpret_buyer',return_value=intent),
          patch('quality_runtime.discover_hybrid',return_value=disc),
          patch('quality_runtime.rerank_quality',return_value=quality)):
        result=run_quality_turn('Нужен электронный документооборот',
            provider='deepseek',search_mode='quality',db=DB,index=DB)
    titles=[r['name'] for r in result['consultation']['main_results']]
    assert titles and all(('документооборот' in x.casefold() or 'сэд' in x.casefold())
                           for x in titles)
