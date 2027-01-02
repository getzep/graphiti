from types import SimpleNamespace

import pytest
from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.prompts.models import Message
from pydantic import BaseModel


class DummyResponses:
    def __init__(self):
        self.parse_calls: list[dict] = []

    async def parse(self, **kwargs):
        self.parse_calls.append(kwargs)
        return SimpleNamespace(output_text='{}')


class DummyChatCompletions:
    def __init__(self):
        self.create_calls: list[dict] = []

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        message = SimpleNamespace(content='{}')
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class DummyChat:
    def __init__(self):
        self.completions = DummyChatCompletions()


class DummyOpenAIClient:
    def __init__(self):
        self.responses = DummyResponses()
        self.chat = DummyChat()


class DummyResponseModel(BaseModel):
    foo: str


def _breakpointed_message() -> Message:
    return Message(role='user', content='abcdefghij', cache_breakpoints=[4, 7])


def test_convert_splits_content_into_input_text_parts_for_structured():
    client = OpenAIClient(config=LLMConfig(), client=DummyOpenAIClient())

    converted = client._convert_messages_to_openai_format(
        [_breakpointed_message()], model='gpt-6-luna', structured=True
    )

    content = converted[0]['content']
    assert content == [
        {
            'type': 'input_text',
            'text': 'abcd',
            'prompt_cache_breakpoint': {'mode': 'explicit'},
        },
        {
            'type': 'input_text',
            'text': 'efg',
            'prompt_cache_breakpoint': {'mode': 'explicit'},
        },
        {'type': 'input_text', 'text': 'hij'},
    ]
    assert ''.join(part['text'] for part in content) == 'abcdefghij'


def test_convert_uses_text_parts_for_chat_completions():
    client = OpenAIClient(config=LLMConfig(), client=DummyOpenAIClient())

    converted = client._convert_messages_to_openai_format(
        [_breakpointed_message()], model='gpt-6-luna', structured=False
    )

    content = converted[0]['content']
    assert all(part['type'] == 'text' for part in content)
    assert 'prompt_cache_breakpoint' in content[0]
    assert 'prompt_cache_breakpoint' in content[1]
    assert 'prompt_cache_breakpoint' not in content[2]
    assert ''.join(part['text'] for part in content) == 'abcdefghij'


def test_convert_keeps_plain_string_for_models_without_cache_options():
    client = OpenAIClient(config=LLMConfig(), client=DummyOpenAIClient())

    converted = client._convert_messages_to_openai_format(
        [_breakpointed_message()], model='gpt-5.5', structured=True
    )

    assert converted[0]['content'] == 'abcdefghij'


def test_convert_keeps_plain_string_without_breakpoints():
    client = OpenAIClient(config=LLMConfig(), client=DummyOpenAIClient())

    converted = client._convert_messages_to_openai_format(
        [Message(role='user', content='abcdefghij')], model='gpt-6-luna', structured=True
    )

    assert converted[0]['content'] == 'abcdefghij'


def test_convert_clamps_breakpoint_past_cleaned_content():
    # A control character before the breakpoint is stripped by _clean_input,
    # so the raw offset runs past the end of the cleaned content. The parts
    # must still join to exactly the cleaned message text.
    client = OpenAIClient(config=LLMConfig(), client=DummyOpenAIClient())

    converted = client._convert_messages_to_openai_format(
        [Message(role='user', content='ab\x01cd', cache_breakpoints=[3])],
        model='gpt-6-luna',
        structured=False,
    )

    content = converted[0]['content']
    assert content == [
        {'type': 'text', 'text': 'ab', 'prompt_cache_breakpoint': {'mode': 'explicit'}},
        {'type': 'text', 'text': 'cd'},
    ]
    assert ''.join(part['text'] for part in content) == 'abcd'


def test_convert_breakpoint_at_content_end_has_no_empty_tail_part():
    client = OpenAIClient(config=LLMConfig(), client=DummyOpenAIClient())

    converted = client._convert_messages_to_openai_format(
        [Message(role='user', content='abcd', cache_breakpoints=[4])],
        model='gpt-6-luna',
        structured=False,
    )

    assert converted[0]['content'] == [
        {'type': 'text', 'text': 'abcd', 'prompt_cache_breakpoint': {'mode': 'explicit'}},
    ]


@pytest.mark.asyncio
async def test_generate_response_sends_parts_on_structured_path():
    dummy = DummyOpenAIClient()
    client = OpenAIClient(config=LLMConfig(), client=dummy)

    response, _, _ = await client._generate_response(
        [_breakpointed_message()],
        response_model=DummyResponseModel,
        model='gpt-6-luna',
    )

    assert response == {}
    assert len(dummy.responses.parse_calls) == 1
    call_args = dummy.responses.parse_calls[0]
    assert call_args['extra_body'] == {'prompt_cache_options': {'mode': 'explicit'}}
    user_message = call_args['input'][0]
    assert user_message['role'] == 'user'
    assert user_message['content'][0]['type'] == 'input_text'
    assert user_message['content'][0]['prompt_cache_breakpoint'] == {'mode': 'explicit'}
    assert ''.join(part['text'] for part in user_message['content']) == 'abcdefghij'


@pytest.mark.asyncio
async def test_generate_response_sends_parts_on_json_path():
    dummy = DummyOpenAIClient()
    client = OpenAIClient(config=LLMConfig(), client=dummy)

    response, _, _ = await client._generate_response(
        [_breakpointed_message()],
        model='gpt-6-luna',
    )

    assert response == {}
    assert len(dummy.chat.completions.create_calls) == 1
    call_args = dummy.chat.completions.create_calls[0]
    assert call_args['extra_body'] == {'prompt_cache_options': {'mode': 'explicit'}}
    user_message = call_args['messages'][0]
    assert user_message['content'][0]['type'] == 'text'
    assert user_message['content'][0]['prompt_cache_breakpoint'] == {'mode': 'explicit'}
    assert ''.join(part['text'] for part in user_message['content']) == 'abcdefghij'


@pytest.mark.asyncio
async def test_generate_response_keeps_plain_string_for_other_models():
    dummy = DummyOpenAIClient()
    client = OpenAIClient(config=LLMConfig(), client=dummy)

    await client._generate_response(
        [_breakpointed_message()],
        response_model=DummyResponseModel,
        model='gpt-5.5',
    )

    call_args = dummy.responses.parse_calls[0]
    assert 'extra_body' not in call_args
    assert call_args['input'][0]['content'] == 'abcdefghij'


def test_azure_client_keeps_plain_string_content():
    # The Azure client never sends prompt_cache_options, so it must not
    # split messages into breakpoint parts either.
    client = AzureOpenAILLMClient(SimpleNamespace(), config=LLMConfig())

    converted = client._convert_messages_to_openai_format(
        [_breakpointed_message()], model='gpt-6-luna', structured=True
    )

    assert converted[0]['content'] == 'abcdefghij'
