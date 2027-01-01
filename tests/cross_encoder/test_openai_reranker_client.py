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

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import graphiti_core.cross_encoder.openai_reranker_client as openai_reranker_module
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.llm_client import LLMConfig


def create_mock_response(token: str, logprob: float) -> MagicMock:
    response = MagicMock()
    response.choices[0].logprobs.content[0].top_logprobs = [
        MagicMock(token=token, logprob=logprob),
    ]
    return response


@pytest.mark.asyncio
async def test_rank_passes_max_coroutines():
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        side_effect=[
            create_mock_response(' True', -0.2),
            create_mock_response(' False', -0.3),
        ]
    )
    client = OpenAIRerankerClient(
        config=LLMConfig(api_key='test_api_key', model='test-model'),
        client=mock_client,
        max_coroutines=3,
    )
    captured_limits = []

    async def gather_with_limit(*coroutines, max_coroutines=None):
        captured_limits.append(max_coroutines)
        return await asyncio.gather(*coroutines)

    with patch.object(openai_reranker_module, 'semaphore_gather', gather_with_limit):
        result = await client.rank('query', ['first passage', 'second passage'])

    assert len(result) == 2
    assert captured_limits == [3]


@pytest.mark.asyncio
async def test_default_model_sends_gpt_6_luna_request_options():
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=create_mock_response(' True', -0.2)
    )
    client = OpenAIRerankerClient(config=LLMConfig(), client=mock_client)

    await client.rank('query', ['passage'])

    call = mock_client.chat.completions.create.await_args.kwargs
    assert call['model'] == 'gpt-6-luna'
    assert call['max_completion_tokens'] == 16
    assert call['reasoning_effort'] == 'none'
    assert call['extra_body'] == {'prompt_cache_options': {'mode': 'explicit'}}
    assert call['logprobs'] is True
    assert call['top_logprobs'] == 2
    assert 'max_tokens' not in call
    assert 'logit_bias' not in call
    assert 'temperature' not in call


@pytest.mark.asyncio
async def test_configured_non_reasoning_model_keeps_the_existing_request():
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=create_mock_response(' True', -0.2)
    )
    client = OpenAIRerankerClient(
        config=LLMConfig(api_key='test_api_key', model='gpt-4.1-mini'),
        client=mock_client,
    )

    await client.rank('query', ['passage'])

    call = mock_client.chat.completions.create.await_args.kwargs
    assert call == {
        'model': 'gpt-4.1-mini',
        'messages': call['messages'],
        'temperature': 0,
        'max_tokens': 1,
        'logit_bias': {'6432': 1, '7983': 1},
        'logprobs': True,
        'top_logprobs': 2,
    }


def create_mock_response_without_logprobs() -> MagicMock:
    response = MagicMock()
    response.choices[0].logprobs = None
    return response


@pytest.mark.asyncio
async def test_rank_scores_passage_without_logprobs_as_zero():
    # A response with no logprobs must not drop out of the scores list:
    # that broke passage/score alignment and raised from the strict zip.
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        side_effect=[
            create_mock_response(' True', -0.2),
            create_mock_response_without_logprobs(),
            create_mock_response(' False', -0.3),
        ]
    )
    client = OpenAIRerankerClient(
        config=LLMConfig(api_key='test_api_key', model='gpt-4.1-mini'),
        client=mock_client,
    )

    result = await client.rank('query', ['first passage', 'second passage', 'third passage'])

    assert [passage for passage, _score in result] == [
        'first passage',
        'third passage',
        'second passage',
    ]
    assert result[0][1] == pytest.approx(0.8187, abs=1e-4)
    assert result[1][1] == pytest.approx(0.2592, abs=1e-4)
    assert result[2][1] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'response',
    [
        MagicMock(choices=[]),
        MagicMock(choices=[MagicMock(logprobs=MagicMock(content=[]))]),
        MagicMock(choices=[MagicMock(logprobs=MagicMock(content=None))]),
        create_mock_response_without_logprobs(),
    ],
)
async def test_rank_handles_response_without_usable_logprobs(response):
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=response)
    client = OpenAIRerankerClient(
        config=LLMConfig(api_key='test_api_key', model='gpt-4.1-mini'),
        client=mock_client,
    )

    assert await client.rank('query', ['only passage']) == [('only passage', 0.0)]


@pytest.mark.asyncio
async def test_rank_with_no_passages_returns_empty():
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock()
    client = OpenAIRerankerClient(
        config=LLMConfig(api_key='test_api_key', model='gpt-4.1-mini'),
        client=mock_client,
    )

    assert await client.rank('query', []) == []
    mock_client.chat.completions.create.assert_not_awaited()
