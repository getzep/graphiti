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
import logging
import re
import typing
from copy import deepcopy
from typing import Any, Literal

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from ..prompts.models import Message
from .client import LLMClient, get_extraction_language_instruction
from .config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize
from .errors import EmptyResponseError, RateLimitError
from .openai_base_client import BaseOpenAIClient

logger = logging.getLogger(__name__)

DEFAULT_MODEL = 'gpt-6-luna'

StructuredOutputMode = Literal['json_schema', 'json_object']


def _to_strict_json_schema(schema: Any) -> Any:
    """Recursively conform a JSON schema to OpenAI's strict subset, in place.

    Every object schema that declares ``properties`` gets ``additionalProperties: false``
    and ``required`` listing all of its keys. Object schemas without ``properties``
    (free-form maps, e.g. ``dict[str, str]``) are left alone — tightening those would
    narrow them to "no keys allowed".
    """
    if isinstance(schema, dict):
        properties = schema.get('properties')
        if isinstance(properties, dict):
            schema['additionalProperties'] = False
            schema['required'] = list(properties)
        for value in schema.values():
            _to_strict_json_schema(value)
    elif isinstance(schema, list):
        for item in schema:
            _to_strict_json_schema(item)
    return schema


class OpenAIGenericClient(LLMClient):
    """Send chat completion requests to an OpenAI-compatible endpoint.

    The default model is ``gpt-6-luna``. Set a model that the endpoint supports
    when this default is not available. The client requests ``json_schema`` output
    by default. Set ``structured_output_mode`` to ``json_object`` when the endpoint
    does not support ``json_schema``.

    Attributes:
        client (AsyncOpenAI): The OpenAI client used to interact with the API.
        model (str): The model name to use for generating responses.
        temperature (float): The temperature to use for generating responses.
        max_tokens (int): The maximum number of tokens to generate in a response.
        structured_output_mode (StructuredOutputMode): How structured output is requested.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        client: typing.Any = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        structured_output_mode: StructuredOutputMode = 'json_schema',
    ):
        """Initialize the client with its configuration and API client.

        Args:
            config: The API key, model, base URL, temperature, and token limit.
            client: An optional async API client. The client creates an ``AsyncOpenAI``
                instance when this value is not set.
            max_tokens: Maximum response tokens. The default is 16,384
                (``DEFAULT_MAX_TOKENS``).
            structured_output_mode: Use ``json_schema`` by default. Use ``json_object``
                when the endpoint does not support ``json_schema``.
        """
        super().__init__(config)

        self.max_tokens = max_tokens
        self.structured_output_mode: StructuredOutputMode = structured_output_mode

        if client is None:
            self.client = AsyncOpenAI(api_key=self.config.api_key, base_url=self.config.base_url)
        else:
            self.client = client

    def _build_response_format(self, response_model: type[BaseModel] | None) -> dict[str, Any]:
        """Build the ``response_format`` payload for the chat completion request.

        Uses native ``json_schema`` when a response model is provided and the client is in
        ``json_schema`` mode; otherwise falls back to ``json_object``. In ``json_object``
        mode the schema is not enforced by the API — ``generate_response`` injects it into
        the prompt instead.
        """
        if response_model is None or self.structured_output_mode == 'json_object':
            return {'type': 'json_object'}

        # Native json_schema. The raw model_json_schema() does not meet OpenAI's strict
        # subset, and endpoints that translate chat.completions into the Responses API for
        # gpt-5-family models reject it outright with 400 invalid_json_schema
        # ("'additionalProperties' is required to be supplied and to be false"). Conform the
        # schema to the strict subset so those endpoints accept it. "strict": true is still
        # omitted: it is not needed for acceptance, and leaving it off keeps adherence
        # best-effort for providers that treat the flag as a hard capability gate.
        return {
            'type': 'json_schema',
            'json_schema': {
                'name': getattr(response_model, '__name__', 'structured_response'),
                'schema': _to_strict_json_schema(
                    deepcopy(response_model.model_json_schema()),
                ),
            },
        }

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """Strip a wrapping markdown code fence from a JSON payload.

        OpenAI-compatible models served via Ollama/llama.cpp etc. frequently wrap their
        output in a ```json … ``` fence even when a json_schema/json_object response_format
        is requested, which breaks a bare ``json.loads``. No-op when there is no fence.
        """
        stripped = text.strip()
        if stripped.startswith('```'):
            stripped = re.sub(r'^```[a-zA-Z0-9_-]*[ \t]*\r?\n?', '', stripped)
            stripped = re.sub(r'\r?\n?```[ \t]*$', '', stripped)
        return stripped.strip()

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None,
    ) -> dict[str, typing.Any]:
        openai_messages: list[ChatCompletionMessageParam] = []
        for m in messages:
            m.content = self._clean_input(m.content)
            if m.role == 'user':
                openai_messages.append({'role': 'user', 'content': m.content})
            elif m.role == 'system':
                openai_messages.append({'role': 'system', 'content': m.content})
        model_name = model or self.model or DEFAULT_MODEL
        try:
            request_kwargs: dict[str, Any] = {
                'model': model_name,
                'messages': openai_messages,
                'max_tokens': max_tokens,
                'response_format': self._build_response_format(response_model),  # type: ignore[arg-type]
            }
            if BaseOpenAIClient._is_reasoning_model(model_name):
                request_kwargs['max_completion_tokens'] = request_kwargs.pop('max_tokens')
            if not BaseOpenAIClient._is_reasoning_model(model_name):
                request_kwargs['temperature'] = self.temperature
            cache_options = BaseOpenAIClient._prompt_cache_options(model_name)
            if cache_options is not None:
                request_kwargs['extra_body'] = {'prompt_cache_options': cache_options}

            response = await self.client.chat.completions.create(**request_kwargs)
            result = response.choices[0].message.content or ''
            # An empty body (refusal, length finish_reason, or a flaky endpoint) would make
            # json.loads raise a cryptic JSONDecodeError; surface a clear error instead.
            if not result:
                raise EmptyResponseError('LLM returned an empty response')
            # Many OpenAI-compatible/local models wrap JSON in a ```json fence even under a
            # structured response_format; strip it before parsing.
            return json.loads(self._strip_code_fences(result))
        except openai.RateLimitError as e:
            raise RateLimitError from e
        except Exception as e:
            logger.error(f'Error in generating LLM response: {e}')
            raise

    async def generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        model_size: ModelSize = ModelSize.medium,
        prompt_name: str | None = None,
        *,
        attribute_extraction: bool = False,
        model: str | None = None,
    ) -> dict[str, typing.Any]:
        self._apply_attribute_extraction_preamble(messages, attribute_extraction)
        if max_tokens is None:
            max_tokens = self.max_tokens

        # In json_object fallback mode the API does not enforce the schema, so embed it in
        # the prompt to guide the model. In json_schema mode the schema is enforced via
        # response_format, so no prompt injection is needed.
        if response_model is not None and self.structured_output_mode == 'json_object':
            serialized_model = json.dumps(response_model.model_json_schema())
            messages[
                -1
            ].content += (
                f'\n\nRespond with a JSON object in the following format:\n\n{serialized_model}'
            )

        # Add multilingual extraction instructions
        messages[0].content += get_extraction_language_instruction()

        # Wrap entire operation in tracing span
        with self.tracer.start_span('llm.generate') as span:
            attributes = {
                'llm.provider': 'openai',
                'model.size': model_size.value,
                'max_tokens': max_tokens,
            }
            if prompt_name:
                attributes['prompt.name'] = prompt_name
            span.add_attributes(attributes)

            try:
                # Delegate to the base tenacity wrapper so transient JSONDecodeError /
                # RateLimitError get backoff-retried (4 attempts) — most relevant in the
                # json_object fallback path for less-reliable providers. This is the clean
                # retry mechanism (same pattern as Gliner2Client); the old hand-rolled
                # re-prompt loop is intentionally not reinstated.
                return await self._generate_response_with_retry(
                    messages,
                    response_model,
                    max_tokens=max_tokens,
                    model_size=model_size,
                    model=model,
                )
            except Exception as e:
                span.set_status('error', str(e))
                span.record_exception(e)
                raise
