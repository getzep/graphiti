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
from abc import abstractmethod
from typing import Any, ClassVar

import openai
from openai.lib._parsing._responses import type_to_text_format_param
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from ..prompts.models import Message
from .client import LLMClient, get_extraction_language_instruction
from .config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize
from .errors import OutputTruncatedError, RateLimitError, RefusalError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = 'gpt-6-luna'
DEFAULT_SMALL_MODEL = 'gpt-6-luna'
# 'auto' is a sentinel meaning "pick a reasoning effort based on the model"
# (resolved by _resolve_reasoning_effort); it is never sent to the API.
DEFAULT_REASONING = 'auto'
DEFAULT_VERBOSITY = 'low'


class BaseOpenAIClient(LLMClient):
    """
    Base client class for OpenAI-compatible APIs (OpenAI and Azure OpenAI).

    This class contains shared logic for both OpenAI and Azure OpenAI clients,
    reducing code duplication while allowing for implementation-specific differences.
    """

    # Class-level constants
    MAX_RETRIES: ClassVar[int] = 2

    def __init__(
        self,
        config: LLMConfig | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning: str | None = DEFAULT_REASONING,
        verbosity: str | None = DEFAULT_VERBOSITY,
    ):
        super().__init__(config)
        self.max_tokens = max_tokens
        self.reasoning = reasoning
        self.verbosity = verbosity

    @abstractmethod
    async def _create_completion(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        max_tokens: int,
    ) -> Any:
        """Create a completion using the specific client implementation."""
        pass

    @abstractmethod
    async def _create_structured_completion(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        max_tokens: int,
        response_model: type[BaseModel],
        reasoning: str | None,
        verbosity: str | None,
    ) -> Any:
        """Create a structured completion using the specific client implementation."""
        pass

    def _convert_messages_to_openai_format(
        self, messages: list[Message]
    ) -> list[ChatCompletionMessageParam]:
        """Convert internal Message format to OpenAI ChatCompletionMessageParam format."""
        openai_messages: list[ChatCompletionMessageParam] = []
        for m in messages:
            m.content = self._clean_input(m.content)
            if m.role == 'user':
                openai_messages.append({'role': 'user', 'content': m.content})
            elif m.role == 'system':
                openai_messages.append({'role': 'system', 'content': m.content})
        return openai_messages

    def _get_model_for_size(
        self,
        model_size: ModelSize,
        *,
        model: str | None = None,
    ) -> str:
        """Get the appropriate model name based on the requested size."""
        if model is not None:
            return model
        if model_size == ModelSize.small:
            return self.small_model or DEFAULT_SMALL_MODEL
        else:
            return self.model or DEFAULT_MODEL

    @staticmethod
    def _is_reasoning_model(model: str) -> bool:
        """Return True for o3 models and GPT models with major version 5 or later."""
        if model.startswith('o3'):
            return True
        version = re.match(r'gpt-(\d+)', model)
        return version is not None and int(version.group(1)) >= 5

    @staticmethod
    def _prompt_cache_options(model: str) -> dict[str, str] | None:
        """gpt-6 writes prompts of 1,024+ tokens by default at 1.25x the input rate.

        Explicit mode without a breakpoint writes nothing. Other models reject the
        prompt_cache_options field.
        """
        return {'mode': 'explicit'} if model.startswith('gpt-6') else None

    @staticmethod
    def _resolve_reasoning_effort(model: str, reasoning: str | None) -> str | None:
        """Resolve the reasoning effort to send for a reasoning model.

        Auto selects ``'none'`` for GPT 5.1+ and later major versions. It selects
        ``'minimal'`` otherwise. Explicit values, including ``None``, pass through
        unchanged.
        """
        if reasoning != 'auto':
            return reasoning
        version = re.match(r'gpt-(\d+)(?:\.(\d+))?', model)
        if version is not None:
            major = int(version.group(1))
            minor = version.group(2)
            if major > 5 or (major == 5 and minor is not None and int(minor) >= 1):
                return 'none'
        return 'minimal'

    def _extract_usage_tokens(self, response: Any) -> tuple[int, int]:
        """Extract (input_tokens, output_tokens) from Responses or Chat Completions usage."""
        usage = getattr(response, 'usage', None)
        if not usage:
            return 0, 0
        if (
            getattr(usage, 'input_tokens', None) is not None
            or getattr(usage, 'output_tokens', None) is not None
        ):
            return (
                self._coerce_token_count(getattr(usage, 'input_tokens', 0)),
                self._coerce_token_count(getattr(usage, 'output_tokens', 0)),
            )
        return (
            self._coerce_token_count(getattr(usage, 'prompt_tokens', 0)),
            self._coerce_token_count(getattr(usage, 'completion_tokens', 0)),
        )

    @staticmethod
    def _structured_text_param(
        response_model: type[BaseModel], verbosity: str | None = None
    ) -> dict[str, Any]:
        """The ``text`` request param for a strict JSON-schema response.

        Sent through ``responses.create`` rather than ``responses.parse(text_format=...)``:
        the request is the same, but ``parse`` validates the output text before returning,
        so a reply cut off at ``max_output_tokens`` mid-JSON raised a pydantic error before
        ``_check_truncation`` and usage recording could see the response.
        """
        text: dict[str, Any] = {'format': type_to_text_format_param(response_model)}
        if verbosity is not None:
            text['verbosity'] = verbosity
        return text

    def _check_truncation(self, response: Any, max_tokens: int | None = None) -> None:
        """Raise OutputTruncatedError if an OpenAI/Azure response stopped at the token limit."""
        if getattr(response, 'status', None) == 'incomplete':
            reason = getattr(getattr(response, 'incomplete_details', None), 'reason', None)
            if reason == 'content_filter':
                raise RefusalError('Response incomplete due to content_filter')
            limit_text = f' ({max_tokens})' if max_tokens is not None else ''
            raise OutputTruncatedError(
                f'Output length exceeded max tokens{limit_text}',
                max_tokens=max_tokens,
            )
        choices = getattr(response, 'choices', None)
        if choices and getattr(choices[0], 'finish_reason', None) == 'length':
            limit_text = f' ({max_tokens})' if max_tokens is not None else ''
            raise OutputTruncatedError(
                f'Output length exceeded max tokens{limit_text}',
                max_tokens=max_tokens,
            )

    def _handle_structured_response(self, response: Any) -> tuple[dict[str, Any], int, int]:
        """Handle structured response parsing and validation.

        Returns:
            tuple: (parsed_response, input_tokens, output_tokens)
        """
        self._check_truncation(response)
        response_object = response.output_text

        input_tokens, output_tokens = self._extract_usage_tokens(response)

        if response_object:
            return json.loads(response_object), input_tokens, output_tokens
        elif hasattr(response, 'refusal') and response.refusal:
            raise RefusalError(response.refusal)
        else:
            raise Exception(f'Invalid response from LLM: {response}')

    def _handle_json_response(self, response: Any) -> tuple[dict[str, Any], int, int]:
        """Handle JSON response parsing.

        Returns:
            tuple: (parsed_response, input_tokens, output_tokens)
        """
        self._check_truncation(response)
        result = response.choices[0].message.content or '{}'

        input_tokens, output_tokens = self._extract_usage_tokens(response)

        return json.loads(result), input_tokens, output_tokens

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None,
    ) -> tuple[dict[str, Any], int, int]:
        """Generate a response using the appropriate client implementation.

        Returns:
            tuple: (response_dict, input_tokens, output_tokens)
        """
        openai_messages = self._convert_messages_to_openai_format(messages)
        resolved_model = self._get_model_for_size(model_size, model=model)
        resolved_max_tokens = max_tokens or self.max_tokens

        try:
            if response_model:
                response = await self._create_structured_completion(
                    model=resolved_model,
                    messages=openai_messages,
                    temperature=self.temperature,
                    max_tokens=resolved_max_tokens,
                    response_model=response_model,
                    reasoning=self.reasoning,
                    verbosity=self.verbosity,
                )
                input_tokens, output_tokens = self._extract_usage_tokens(response)
                self._record_attempt_usage(input_tokens, output_tokens)
                self._check_truncation(response, resolved_max_tokens)
                handled = self._handle_structured_response(response)
                if isinstance(handled, tuple):
                    return handled
                return handled, input_tokens, output_tokens
            else:
                response = await self._create_completion(
                    model=resolved_model,
                    messages=openai_messages,
                    temperature=self.temperature,
                    max_tokens=resolved_max_tokens,
                )
                input_tokens, output_tokens = self._extract_usage_tokens(response)
                self._record_attempt_usage(input_tokens, output_tokens)
                self._check_truncation(response, resolved_max_tokens)
                return self._handle_json_response(response)

        except openai.LengthFinishReasonError as e:
            completion = getattr(e, 'completion', None)
            if completion is not None:
                input_tokens, output_tokens = self._extract_usage_tokens(completion)
                self._record_attempt_usage(input_tokens, output_tokens)
            raise OutputTruncatedError(
                f'Output length exceeded max tokens ({resolved_max_tokens}): {e}',
                max_tokens=resolved_max_tokens,
            ) from e
        except openai.RateLimitError as e:
            raise RateLimitError from e
        except openai.AuthenticationError as e:
            logger.error(
                f'OpenAI Authentication Error: {e}. Please verify your API key is correct.'
            )
            raise
        except Exception as e:
            # Provide more context for connection errors
            error_msg = str(e)
            if 'Connection error' in error_msg or 'connection' in error_msg.lower():
                logger.error(
                    f'Connection error communicating with OpenAI API. Please check your network connection and API key. Error: {e}'
                )
            else:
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
        """Generate a response with retry logic and error handling.

        When ``attribute_extraction`` is True, prepend the shared attribute-extraction
        framing to the system message so the strict "field descriptions are not values"
        instruction reaches the model on this provider's native-structured-output path.
        """
        self._apply_attribute_extraction_preamble(messages, attribute_extraction)
        if max_tokens is None:
            max_tokens = self.max_tokens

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

            retry_count = 0
            last_error = None

            while retry_count <= self.MAX_RETRIES:
                try:
                    with self._track_attempt_usage(prompt_name) as recorded:
                        response, input_tokens, output_tokens = await self._generate_response(
                            messages,
                            response_model,
                            max_tokens,
                            model_size,
                            model=model,
                        )
                    if not recorded[0]:
                        self.token_tracker.record(prompt_name, input_tokens, output_tokens)

                    return response
                except (RateLimitError, RefusalError, OutputTruncatedError) as e:
                    # These errors should not trigger retries
                    span.set_status('error', str(e))
                    raise
                except (
                    openai.APITimeoutError,
                    openai.APIConnectionError,
                    openai.InternalServerError,
                ):
                    # Let OpenAI's client handle these retries
                    span.set_status('error', str(last_error))
                    raise
                except Exception as e:
                    last_error = e

                    # Don't retry if we've hit the max retries
                    if retry_count >= self.MAX_RETRIES:
                        logger.error(f'Max retries ({self.MAX_RETRIES}) exceeded. Last error: {e}')
                        span.set_status('error', str(e))
                        span.record_exception(e)
                        raise

                    retry_count += 1

                    # Construct a detailed error message for the LLM
                    error_context = (
                        f'The previous response attempt was invalid. '
                        f'Error type: {e.__class__.__name__}. '
                        f'Error details: {str(e)}. '
                        f'Please try again with a valid response, ensuring the output matches '
                        f'the expected format and constraints.'
                    )

                    error_message = Message(role='user', content=error_context)
                    messages.append(error_message)
                    logger.warning(
                        f'Retrying after application error (attempt {retry_count}/{self.MAX_RETRIES}): {e}'
                    )

            # If we somehow get here, raise the last error
            span.set_status('error', str(last_error))
            raise last_error or Exception('Max retries exceeded with no specific error')
