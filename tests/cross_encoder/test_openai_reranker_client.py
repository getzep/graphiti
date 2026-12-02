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
