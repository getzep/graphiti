from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.errors import OutputTruncatedError
from graphiti_core.prompts.models import Message
from tests.llm_client.openai_fakes import DummyChat, DummyResponses


class DummyBeta:
    def __init__(self):
        self.chat = DummyChat()


class DummyAzureClient:
    def __init__(self):
        self.responses = DummyResponses()
        self.chat = DummyChat()
        self.beta = DummyBeta()


class DummyResponseModel(BaseModel):
    foo: str


def test_gpt_6_supports_reasoning_features():
    assert AzureOpenAILLMClient._is_reasoning_model('gpt-6-luna')


@pytest.mark.asyncio
async def test_structured_completion_strips_reasoning_for_unsupported_models():
    dummy_client = DummyAzureClient()
    client = AzureOpenAILLMClient(
        azure_client=dummy_client,
        config=LLMConfig(),
        reasoning='minimal',
        verbosity='low',
    )

    await client._create_structured_completion(
        model='gpt-4.1',
        messages=[],
        temperature=0.4,
        max_tokens=64,
        response_model=DummyResponseModel,
        reasoning='minimal',
        verbosity='low',
    )

    # For non-reasoning models, uses beta.chat.completions.parse
    assert len(dummy_client.beta.chat.completions.parse_calls) == 1
    call_args = dummy_client.beta.chat.completions.parse_calls[0]
    assert call_args['model'] == 'gpt-4.1'
    assert call_args['messages'] == []
    assert call_args['max_tokens'] == 64
    assert call_args['response_format'] is DummyResponseModel
    assert call_args['temperature'] == 0.4
    # Reasoning and verbosity parameters should not be passed for non-reasoning models
    assert 'reasoning' not in call_args
    assert 'verbosity' not in call_args
    assert 'text' not in call_args


@pytest.mark.asyncio
async def test_reasoning_fields_forwarded_for_supported_models():
    dummy_client = DummyAzureClient()
    client = AzureOpenAILLMClient(
        azure_client=dummy_client,
        config=LLMConfig(),
        reasoning='intense',
        verbosity='high',
    )

    await client._create_structured_completion(
        model='o3-custom',
        messages=[],
        temperature=0.7,
        max_tokens=128,
        response_model=DummyResponseModel,
        reasoning='intense',
        verbosity='high',
    )

    call_args = dummy_client.responses.create_calls[0]
    assert 'temperature' not in call_args
    assert call_args['reasoning'] == {'effort': 'intense'}
    assert call_args['text']['verbosity'] == 'high'
    assert call_args['text']['format']['type'] == 'json_schema'
    assert 'text_format' not in call_args

    await client._create_completion(
        model='o3-custom',
        messages=[],
        temperature=0.7,
        max_tokens=128,
    )

    create_args = dummy_client.chat.completions.create_calls[0]
    assert 'temperature' not in create_args


@pytest.mark.asyncio
async def test_azure_chat_finish_reason_length_raises_without_retry():
    dummy_client = DummyAzureClient()

    async def truncated_parse(**kwargs):
        dummy_client.beta.chat.completions.parse_calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason='length',
                    message=SimpleNamespace(parsed=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=18, completion_tokens=40),
        )

    dummy_client.beta.chat.completions.parse = truncated_parse  # type: ignore[method-assign]
    client = AzureOpenAILLMClient(azure_client=dummy_client, config=LLMConfig())

    with pytest.raises(OutputTruncatedError) as exc_info:
        await client.generate_response(
            [Message(role='user', content='hi')],
            response_model=DummyResponseModel,
            model='gpt-4.1',
            max_tokens=40,
            prompt_name='azure_prompt',
        )

    assert exc_info.value.max_tokens == 40
    assert len(dummy_client.beta.chat.completions.parse_calls) == 1
    usage = client.token_tracker.get_usage()['azure_prompt']
    assert usage.call_count == 1
    assert usage.total_input_tokens == 18
    assert usage.total_output_tokens == 40
