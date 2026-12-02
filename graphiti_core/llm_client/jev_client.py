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
import os
from typing import Any

import httpx
from pydantic import BaseModel

from graphiti_core.prompts.models import Message

from .config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize
from .decision_prompts import (
    CON_RULES,
    DUP_RULES,
    NODE_NONE,
    NODE_RULES,
    RULES_HEADER,
    _contra_strict,
    _encode_payload,
    _jev_edge_builder,
    _jev_node_builder,
    _user_text,
    assemble_edge_answers,
    assemble_node_answers,
    edge_e2,
    jev_prompt_overrides,
    node_n6,
    parse_list,
    shrink_state,
    tag,
)
from .decisions_client_base import DecisionsClientBase
from .errors import RateLimitError

_sleep = asyncio.sleep

__all__ = [
    'CON_RULES',
    'DUP_RULES',
    'JevClient',
    'JevInputTooLongError',
    'NODE_NONE',
    'NODE_RULES',
    'RULES_HEADER',
    '_contra_strict',
    '_encode_payload',
    '_jev_edge_builder',
    '_jev_node_builder',
    '_user_text',
    'assemble_edge_answers',
    'assemble_node_answers',
    'edge_e2',
    'jev_prompt_overrides',
    'node_n6',
    'parse_list',
    'shrink_state',
    'tag',
]


class JevInputTooLongError(Exception):
    """Raised when Jev cannot fit a single question after state shrinking."""


class _JevInputTooLongSignal(Exception):
    pass


class JevClient(DecisionsClientBase):
    """LLM client for Jev node dedupe and edge resolution."""

    provider = 'jev'
    _input_too_long_signal = _JevInputTooLongSignal

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        base_url: str = 'https://api.typesafe.ai/v1/systemone',
        duplicate_threshold: float = 0.7,
        contradiction_threshold: float = 0.8,
        timeout_seconds: float = 120.0,
        max_retries: int = 5,
        http_client: httpx.AsyncClient | None = None,
    ):
        source_config = config or LLMConfig()
        api_key = source_config.api_key or os.getenv('JEV_API_KEY')
        if not api_key:
            raise ValueError('JEV_API_KEY must be set or provided in LLMConfig.api_key')
        resolved_config = LLMConfig(
            api_key=api_key,
            model=source_config.model or 'jev-latest',
            base_url=source_config.base_url,
            temperature=source_config.temperature,
            max_tokens=source_config.max_tokens,
            small_model=source_config.small_model,
        )
        super().__init__(resolved_config)
        self.api_key = api_key
        self.base_url = base_url
        self.duplicate_threshold = duplicate_threshold
        self.contradiction_threshold = contradiction_threshold
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.http_client = (
            http_client if http_client is not None else httpx.AsyncClient(timeout=timeout_seconds)
        )

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None,
    ) -> dict[str, Any]:
        raise NotImplementedError('JevClient requires a dedupe prompt_name through LLMRuntime')

    def _parse_payload(
        self,
        payload: Any,
    ) -> tuple[str, str, dict[str, dict[str, Any]]]:
        state = payload['state']
        questions = payload['questions']
        return '', state, questions

    def _unsupported_prompt_error(self, prompt_name: str | None) -> ValueError:
        return ValueError(
            f'JevClient cannot serve prompt {prompt_name!r}; it serves only '
            'dedupe_nodes.nodes and dedupe_edges.resolve_edge via jev_prompt_overrides().'
        )

    def _model_not_set_error(self) -> ValueError:
        return ValueError('Jev model must be set')

    def _single_question_too_long_error(self) -> Exception:
        return JevInputTooLongError('Jev could not fit one question after shrinking the state.')

    async def _post_for_fit(
        self,
        instructions: str,
        state: str,
        questions: dict[str, dict[str, Any]],
        model: str,
    ) -> dict[str, Any]:
        return await self._post(state, questions, model)

    async def _post(
        self, state: str, questions: dict[str, dict[str, Any]], model: str
    ) -> dict[str, Any]:
        request_body = {'model': model, 'state': state, 'questions': questions}
        last_error: Exception | None = None
        retry_statuses = (429, 500, 502, 503, 504)

        for attempt in range(self.max_retries):
            try:
                response = await self.http_client.post(
                    self.base_url,
                    headers={
                        'Authorization': f'Bearer {self.api_key}',
                        'Content-Type': 'application/json',
                    },
                    json=request_body,
                    timeout=self.timeout_seconds,
                )
                if response.status_code == 400 and 'max_tokens_exceeded' in response.text:
                    raise _JevInputTooLongSignal(response.text)
                if response.status_code in retry_statuses or not 200 <= response.status_code < 300:
                    error = httpx.HTTPStatusError(
                        f'HTTP {response.status_code}: {response.text[:500]}',
                        request=response.request,
                        response=response,
                    )
                    raise error
                return response.json()
            except _JevInputTooLongSignal:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_error = error
            except httpx.HTTPStatusError as error:
                if error.response.status_code not in retry_statuses:
                    raise
                last_error = error

            if attempt < self.max_retries - 1:
                await _sleep(2**attempt)

        if isinstance(last_error, httpx.HTTPStatusError) and last_error.response.status_code == 429:
            raise RateLimitError(str(last_error)) from last_error
        if last_error is not None:
            raise last_error
        raise RuntimeError('Jev request did not run; max_retries must be greater than zero')
