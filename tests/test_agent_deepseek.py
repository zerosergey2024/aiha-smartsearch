"""DeepSeek parser robustness tests: requests are mocked, NO paid API calls."""
import json

import agent


class FakeResponse:
    def __init__(self, content, tokens=50, finish_reason='stop'):
        self.content = content
        self.tokens = tokens
        self.finish_reason = finish_reason

    def raise_for_status(self):
        return None

    def json(self):
        return {
            'choices': [{'message': {'content': self.content}, 'finish_reason': self.finish_reason}],
            'usage': {'prompt_tokens': 20, 'completion_tokens': self.tokens-20, 'total_tokens': self.tokens},
        }


def test_json_response_and_thinking_disabled(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fake-key-not-sent')
    prompts = []

    def fake_post(url, headers, json, timeout):
        prompts.append(json)
        return FakeResponse('{"query":"microsoft office", "alternative_queries": ["мойофис"], "interpretation":"Офисный пакет", "clarification":""}', 91)

    monkeypatch.setattr(agent.requests, 'post', fake_post)
    result = agent.run_agent('Нужен офисный пакет для небольшой компании', provider='deepseek', segment='business')
    assert len(result.products) == 4
    assert all('кадровых услуг' not in p['name'].lower() for p in result.products)
    assert result.usage['total_tokens'] == 91
    assert prompts[0]['thinking'] == {'type': 'disabled'}
    assert prompts[0]['max_tokens'] >= 500
    assert not any(s['action'] == 'llm_fallback' for s in result.steps)


def test_bad_json_retried_then_success(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fake-key-not-sent')
    sequence = [FakeResponse(' ', 31), FakeResponse('{"query":"microsoft office", "alternative_queries": [], "interpretation":"Офис", "clarification":""}', 73)]

    def fake_post(*args, **kwargs):
        return sequence.pop(0)

    monkeypatch.setattr(agent.requests, 'post', fake_post)
    out, usage = agent.interpret_deepseek('Нужен офисный пакет', 'business')
    assert out['query'] == 'microsoft office'
    assert usage['total_tokens'] == 104
    assert not sequence


def test_malformed_twice_fallback_still_finds_office_suite(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fake-key-not-sent')
    attempts = []

    def fake_post(*args, **kwargs):
        attempts.append(1)
        return FakeResponse('        ', 70)

    monkeypatch.setattr(agent.requests, 'post', fake_post)
    result = agent.run_agent('Нужен офисный пакет для небольшой компании', provider='deepseek', segment='business')
    assert len(attempts) == 2
    assert len(result.products) == 4
    assert result.usage['total_tokens'] == 140
    assert any(s['action'] == 'llm_fallback' and s['details'] == 'empty_json' for s in result.steps)
    assert all(('офис' in p['category'].lower()) for p in result.products)
    assert all('кадровых услуг' not in p['name'].lower() for p in result.products)


def test_length_finish_reason_retried(monkeypatch):
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'fake-key-not-sent')
    seq = [FakeResponse('{"query":', 100, 'length'), FakeResponse('{"query":"сервер", "alternative_queries": [], "interpretation":"Оборудование", "clarification":""}', 60)]
    monkeypatch.setattr(agent.requests, 'post', lambda *a, **kw: seq.pop(0))
    parsed, usage = agent.interpret_deepseek('сервер', 'general')
    assert parsed['query'] == 'сервер'
    assert usage['total_tokens'] == 160
