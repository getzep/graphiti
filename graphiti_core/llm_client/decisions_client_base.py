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

import json
from abc import abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel

from graphiti_core.prompts.models import Message

from .client import LLMClient
from .config import ModelSize
from .decision_prompts import (
    _user_text,
    assemble_edge_answers,
    assemble_node_answers,
    parse_list,
    shrink_state,
    tag,
)


class DecisionsClientBase(LLMClient):
    """Shared request flow for decision clients."""

    provider: ClassVar[str]
    _input_too_long_signal: ClassVar[type[Exception]]

    duplicate_threshold: float
    contradiction_threshold: float

    @abstractmethod
    def _parse_payload(
        self, payload: Any
    ) -> tuple[str, str, dict[str, dict[str, Any]]]: ...

    @abstractmethod
    def _unsupported_prompt_error(self, prompt_name: str | None) -> ValueError: ...

    @abstractmethod
    def _model_not_set_error(self) -> ValueError: ...

    @abstractmethod
    def _single_question_too_long_error(self) -> Exception: ...

    @abstractmethod
    async def _post_for_fit(
        self,
        instructions: str,
        state: str,
        questions: dict[str, dict[str, Any]],
        model: str,
    ) -> dict[str, Any]: ...

    async def generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        model_size: ModelSize = ModelSize.medium,
        group_id: str | None = None,
        prompt_name: str | None = None,
        *,
        attribute_extraction: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        node_prompt = 'dedupe_nodes.nodes'
        edge_prompt = 'dedupe_edges.resolve_edge'
        if prompt_name not in (node_prompt, edge_prompt):
            raise self._unsupported_prompt_error(prompt_name)

        payload = json.loads(_user_text(messages))
        instructions, state, questions = self._parse_payload(payload)
        model_id = model or self.model
        if model_id is None:
            raise self._model_not_set_error()

        entities = parse_list(tag(state, 'ENTITIES')) if prompt_name == node_prompt else []
        existing_indices = (
            sorted(int(name[3:]) for name in questions if name.startswith('dup'))
            if prompt_name == edge_prompt
            else []
        )
        contradiction_indices = (
            sorted(int(name[3:]) for name in questions if name.startswith('con'))
            if prompt_name == edge_prompt
            else []
        )
        usage = {'input_tokens': 0, 'output_tokens': 0}
        if max_tokens is None:
            max_tokens = self.max_tokens

        with self.tracer.start_span('llm.generate') as span:
            span.add_attributes(
                {
                    'llm.provider': self.provider,
                    'model.size': model_size.value,
                    'max_tokens': max_tokens,
                    'prompt.name': prompt_name,
                }
            )
            try:
                answers = (
                    await self._call_fit(instructions, state, questions, model_id, usage)
                    if questions
                    else {}
                )
                if prompt_name == node_prompt:
                    return assemble_node_answers(answers, entities)
                return assemble_edge_answers(
                    answers,
                    existing_indices,
                    contradiction_indices,
                    self.duplicate_threshold,
                    self.contradiction_threshold,
                )
            except Exception as error:
                span.set_status('error', str(error))
                span.record_exception(error)
                raise
            finally:
                self.token_tracker.record(
                    prompt_name, usage['input_tokens'], usage['output_tokens']
                )

    async def _call_fit(
        self,
        instructions: str,
        state: str,
        questions: dict[str, dict[str, Any]],
        model: str,
        usage: dict[str, int],
    ) -> dict[str, Any]:
        try:
            response = await self._post_for_fit(instructions, state, questions, model)
        except self._input_too_long_signal as error:
            keys = list(questions)
            if len(keys) > 1:
                middle = len(keys) // 2
                first = await self._call_fit(
                    instructions,
                    state,
                    {key: questions[key] for key in keys[:middle]},
                    model,
                    usage,
                )
                second = await self._call_fit(
                    instructions,
                    state,
                    {key: questions[key] for key in keys[middle:]},
                    model,
                    usage,
                )
                return {**first, **second}
            smaller = shrink_state(state)
            if smaller is None:
                raise self._single_question_too_long_error() from error
            return await self._call_fit(instructions, smaller, questions, model, usage)

        response_usage = response.get('usage') or {}
        usage['input_tokens'] += int(response_usage.get('input_tokens', 0))
        usage['output_tokens'] += int(response_usage.get('output_tokens', 0))
        return response['answers']
