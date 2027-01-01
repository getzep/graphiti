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

# gpt-6-luna requires max_completion_tokens and does not accept logit_bias.
DEFAULT_MODEL = 'gpt-6-luna'


class OpenAIRerankerClient(CrossEncoderClient):
    def __init__(
        self,
        config: LLMConfig | None = None,
        client: AsyncOpenAI | AsyncAzureOpenAI | OpenAIClient | None = None,
        max_coroutines: int | None = None,
    ):
        """
        Initialize the OpenAIRerankerClient with the provided configuration and client.

        This reranker uses the OpenAI API to run a simple boolean classifier prompt concurrently
        for each passage. Log-probabilities are used to rank the passages.

        Args:
            config (LLMConfig | None): The configuration for the LLM client, including API key, model, base URL, temperature, and max tokens.
            client (AsyncOpenAI | AsyncAzureOpenAI | OpenAIClient | None): An optional async client instance to use. If not provided, a new AsyncOpenAI client is created.
        """
        if config is None:
            config = LLMConfig()

        self.config = config
        self.max_coroutines = max_coroutines
        if client is None:
            self.client = AsyncOpenAI(api_key=config.api_key, base_url=config.base_url)
        elif isinstance(client, OpenAIClient):
            self.client = client.client
        else:
            self.client = client

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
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
        model = self.config.model or DEFAULT_MODEL
        try:
            request_kwargs: dict[str, Any] = {
                'model': model,
                'logprobs': True,
                'top_logprobs': 2,
            }
            if BaseOpenAIClient._is_reasoning_model(model):
                request_kwargs['max_completion_tokens'] = 16
                reasoning_effort = BaseOpenAIClient._resolve_reasoning_effort(model, 'auto')
                if reasoning_effort:
                    request_kwargs['reasoning_effort'] = reasoning_effort
                cache_options = BaseOpenAIClient._prompt_cache_options(model)
                if cache_options is not None:
                    request_kwargs['extra_body'] = {'prompt_cache_options': cache_options}
            else:
                request_kwargs.update(
                    {
                        'temperature': 0,
                        'max_tokens': 1,
                        'logit_bias': {'6432': 1, '7983': 1},
                    }
                )
            responses = await semaphore_gather(
                *[
                    self.client.chat.completions.create(
                        messages=openai_messages,
                        **request_kwargs,
                    )
                    for openai_messages in openai_messages_list
                ],
                max_coroutines=self.max_coroutines,
            )

            responses_top_logprobs = [
                response.choices[0].logprobs.content[0].top_logprobs
                if response.choices
                and response.choices[0].logprobs is not None
                and response.choices[0].logprobs.content
                else []
                for response in responses
            ]
            scores: list[float] = []
            for top_logprobs in responses_top_logprobs:
                if len(top_logprobs) == 0:
                    # A response without logprobs scores 0 for its own passage
                    # instead of dropping out of `scores`, which would break
                    # the passage/score alignment for every other passage.
                    logger.warning('No logprobs in reranker response; scoring passage as 0')
                    scores.append(0.0)
                    continue
                norm_logprobs = np.exp(top_logprobs[0].logprob)
                if top_logprobs[0].token.strip().split(' ')[0].lower() == 'true':
                    scores.append(norm_logprobs)
                else:
                    scores.append(1 - norm_logprobs)

            results = [(passage, score) for passage, score in zip(passages, scores, strict=True)]
            results.sort(reverse=True, key=lambda x: x[1])
            return results
        except openai.RateLimitError as e:
            raise RateLimitError from e
        except Exception as e:
            logger.error(f'Error in generating LLM response: {e}')
            raise
