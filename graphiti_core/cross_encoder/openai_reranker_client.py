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

import logging
import re
from typing import Any

import numpy as np
import openai
from openai import AsyncAzureOpenAI, AsyncOpenAI

from ..helpers import semaphore_gather
from ..llm_client import LLMConfig, OpenAIClient, RateLimitError
from ..llm_client.openai_base_client import BaseOpenAIClient
from ..prompts import Message
from .client import CrossEncoderClient

logger = logging.getLogger(__name__)

DEFAULT_MODEL = 'gpt-6-luna'
# gpt-6-luna at reasoning effort 'none' answers a 0-100 score in 4 completion tokens.
SCORE_MAX_COMPLETION_TOKENS = 16
SCORE_SYSTEM_PROMPT = (
    'You are an expert at rating passage relevance. Respond with only a number from 0-100.'
)


class OpenAIRerankerClient(CrossEncoderClient):
    def __init__(
        self,
        config: LLMConfig | None = None,
        client: AsyncOpenAI | AsyncAzureOpenAI | OpenAIClient | None = None,
    ):
        """
        Initialize the OpenAIRerankerClient with the provided configuration and client.

        This reranker scores each passage concurrently with the OpenAI API. How it scores depends
        on the model:

        - Reasoning models (GPT-5 and later, o1, o3), including the default gpt-6-luna, reject
          max_tokens and logit_bias, and gpt-6-luna returns saturated log-probabilities. The
          model rates each passage from 0 to 100 and the score is parsed from its answer.
        - Other models run a boolean classifier prompt, and the log-probability of the answer
          ranks the passages.

        Args:
            config (LLMConfig | None): The configuration for the LLM client, including API key, model, base URL, temperature, and max tokens.
            client (AsyncOpenAI | AsyncAzureOpenAI | OpenAIClient | None): An optional async client instance to use. If not provided, a new AsyncOpenAI client is created.
        """
        if config is None:
            config = LLMConfig()

        self.config = config
        if client is None:
            self.client = AsyncOpenAI(api_key=config.api_key, base_url=config.base_url)
        elif isinstance(client, OpenAIClient):
            self.client = client.client
        else:
            self.client = client

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        model = self.config.model or DEFAULT_MODEL
        try:
            if BaseOpenAIClient._is_reasoning_model(model):
                results = await self._rank_by_score(model, query, passages)
            else:
                results = await self._rank_by_logprobs(model, query, passages)
        except openai.RateLimitError as e:
            raise RateLimitError from e
        except Exception as e:
            logger.error(f'Error in generating LLM response: {e}')
            raise

        results.sort(reverse=True, key=lambda x: x[1])
        return results

    async def _rank_by_score(
        self, model: str, query: str, passages: list[str]
    ) -> list[tuple[str, float]]:
        request_kwargs: dict[str, Any] = {
            'model': model,
            'max_completion_tokens': SCORE_MAX_COMPLETION_TOKENS,
        }
        effort = BaseOpenAIClient._resolve_reasoning_effort(model, 'auto')
        if effort:
            request_kwargs['reasoning_effort'] = effort
        cache_options = BaseOpenAIClient._prompt_cache_options(model)
        if cache_options is not None:
            request_kwargs['extra_body'] = {'prompt_cache_options': cache_options}

        responses = await semaphore_gather(
            *[
                self.client.chat.completions.create(
                    messages=[
                        {'role': 'system', 'content': SCORE_SYSTEM_PROMPT},
                        {
                            'role': 'user',
                            'content': f"""Rate how well this passage answers or relates to the query. Use a scale from 0 to 100.

Query: {query}

Passage: {passage}

Provide only a number between 0 and 100 (no explanation, just the number):""",
                        },
                    ],
                    **request_kwargs,
                )
                for passage in passages
            ]
        )

        return [
            (passage, self._parse_score(response.choices[0].message.content))
            for passage, response in zip(passages, responses, strict=True)
        ]

    @staticmethod
    def _parse_score(content: str | None) -> float:
        """Return a 0-100 score from the model's answer as a value in [0, 1], or 0.0."""
        score_match = re.search(r'\b(\d{1,3})\b', content or '')
        if score_match is None:
            logger.warning(f'Could not extract numeric score from response: {content!r}')
            return 0.0
        return max(0.0, min(1.0, float(score_match.group(1)) / 100.0))

    async def _rank_by_logprobs(
        self, model: str, query: str, passages: list[str]
    ) -> list[tuple[str, float]]:
        openai_messages_list: Any = [
            [
                Message(
                    role='system',
                    content='You are an expert tasked with determining whether the passage is relevant to the query',
                ),
                Message(
                    role='user',
                    content=f"""
                           Respond with "True" if PASSAGE is relevant to QUERY and "False" otherwise.
                           <PASSAGE>
                           {passage}
                           </PASSAGE>
                           <QUERY>
                           {query}
                           </QUERY>
                           """,
                ),
            ]
            for passage in passages
        ]
        responses = await semaphore_gather(
            *[
                self.client.chat.completions.create(
                    model=model,
                    messages=openai_messages,
                    temperature=0,
                    max_tokens=1,
                    logit_bias={'6432': 1, '7983': 1},
                    logprobs=True,
                    top_logprobs=2,
                )
                for openai_messages in openai_messages_list
            ]
        )

        responses_top_logprobs = [
            response.choices[0].logprobs.content[0].top_logprobs
            if response.choices[0].logprobs is not None
            and response.choices[0].logprobs.content is not None
            else []
            for response in responses
        ]
        scores: list[float] = []
        for top_logprobs in responses_top_logprobs:
            if len(top_logprobs) == 0:
                continue
            norm_logprobs = np.exp(top_logprobs[0].logprob)
            if top_logprobs[0].token.strip().split(' ')[0].lower() == 'true':
                scores.append(norm_logprobs)
            else:
                scores.append(1 - norm_logprobs)

        return [(passage, score) for passage, score in zip(passages, scores, strict=True)]
