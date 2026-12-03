"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from types import SimpleNamespace

import httpx
import openai
import pytest

from graphiti_core.cross_encoder.openai_reranker_client import (
    DEFAULT_MODEL,
    OpenAIRerankerClient,
)
from graphiti_core.llm_client import LLMConfig, RateLimitError


class DummyChatCompletions:
    def __init__(
        self, contents: dict[str, str | None] | None = None, error: Exception | None = None
    ):
        self.create_calls: list[dict] = []
        self._contents = contents or {}
        self._error = error

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        if self._error is not None:
            raise self._error
        if 'logprobs' in kwargs:
            prompt = kwargs['messages'][-1].content
            token = 'True' if 'relevant passage' in prompt else 'False'
            top = SimpleNamespace(token=token, logprob=-0.1)
            logprobs = SimpleNamespace(content=[SimpleNamespace(top_logprobs=[top])])
            return SimpleNamespace(choices=[SimpleNamespace(logprobs=logprobs)])
        prompt = kwargs['messages'][-1]['content']
        content = next(
            (answer for passage, answer in self._contents.items() if passage in prompt), None
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class DummyClient:
    def __init__(self, completions: DummyChatCompletions):
        self.chat = SimpleNamespace(completions=completions)


def _make_reranker(
    model: str | None = None, **kwargs
) -> tuple[OpenAIRerankerClient, DummyChatCompletions]:
    completions = DummyChatCompletions(**kwargs)
    reranker = OpenAIRerankerClient(
        config=LLMConfig(api_key='test', model=model),
        client=DummyClient(completions),  # type: ignore[arg-type]
    )
    return reranker, completions


def test_default_model_is_gpt_6_luna():
    assert DEFAULT_MODEL == 'gpt-6-luna'


@pytest.mark.asyncio
async def test_default_model_ranks_by_parsed_score():
    reranker, completions = _make_reranker(
        contents={'alpha text': '35', 'beta text': '100', 'gamma text': '0'}
    )

    results = await reranker.rank('query', ['alpha text', 'beta text', 'gamma text'])

    assert results == [('beta text', 1.0), ('alpha text', 0.35), ('gamma text', 0.0)]


@pytest.mark.asyncio
async def test_default_model_sends_options_gpt_6_luna_accepts():
    reranker, completions = _make_reranker(contents={'passage': '50'})

    await reranker.rank('query', ['passage'])

    call_args = completions.create_calls[0]
    assert call_args['model'] == 'gpt-6-luna'
    assert call_args['reasoning_effort'] == 'none'
    assert call_args['max_completion_tokens'] == 16
    assert call_args['extra_body'] == {'prompt_cache_options': {'mode': 'explicit'}}
    for rejected in ('max_tokens', 'logit_bias', 'logprobs', 'top_logprobs', 'temperature'):
        assert rejected not in call_args


@pytest.mark.asyncio
async def test_gpt_5_model_gets_minimal_effort_and_no_cache_options():
    reranker, completions = _make_reranker(model='gpt-5-mini', contents={'passage': '50'})

    await reranker.rank('query', ['passage'])

    call_args = completions.create_calls[0]
    assert call_args['reasoning_effort'] == 'minimal'
    assert 'extra_body' not in call_args


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('answer', 'expected'),
    [
        ('85', 0.85),
        (' Score: 7 ', 0.07),
        ('250', 1.0),
        ('not a number', 0.0),
        ('', 0.0),
        (None, 0.0),
    ],
)
async def test_score_parsing(answer, expected):
    reranker, _ = _make_reranker(contents={'passage': answer})

    results = await reranker.rank('query', ['passage'])

    assert results == [('passage', pytest.approx(expected))]


@pytest.mark.asyncio
async def test_non_reasoning_model_keeps_logprob_request():
    reranker, completions = _make_reranker(model='gpt-4.1-mini')

    results = await reranker.rank('query', ['other passage', 'relevant passage'])

    assert [passage for passage, _ in results] == ['relevant passage', 'other passage']
    call_args = completions.create_calls[0]
    assert call_args['model'] == 'gpt-4.1-mini'
    assert call_args['max_tokens'] == 1
    assert call_args['logit_bias'] == {'6432': 1, '7983': 1}
    assert call_args['logprobs'] is True
    assert 'reasoning_effort' not in call_args


@pytest.mark.asyncio
async def test_rate_limit_error_is_translated():
    request = httpx.Request('POST', 'https://api.openai.com/v1/chat/completions')
    error = openai.RateLimitError(
        'rate limited', response=httpx.Response(429, request=request), body=None
    )
    reranker, _ = _make_reranker(error=error)

    with pytest.raises(RateLimitError):
        await reranker.rank('query', ['passage'])
