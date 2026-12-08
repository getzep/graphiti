import json
from types import SimpleNamespace

import openai
import pytest
from pydantic import BaseModel

from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.errors import EmptyResponseError, RateLimitError
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.prompts.models import Message


class DummyChatCompletions:
    def __init__(self, content: str = '{}', error: Exception | None = None):
        self.create_calls: list[dict] = []
        self._content = content
        self._error = error

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        if self._error is not None:
            raise self._error
        message = SimpleNamespace(content=self._content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


class DummyChat:
    def __init__(self, completions: DummyChatCompletions):
        self.completions = completions


class DummyClient:
    def __init__(self, completions: DummyChatCompletions):
        self.chat = DummyChat(completions)


class ResponseModel(BaseModel):
    foo: str


class Nested(BaseModel):
    label: str
    note: str | None = None


class NestedResponseModel(BaseModel):
    """Mirrors the real extraction models: a list of nested objects, so a $defs entry."""

    items: list[Nested]
    indices: list[int] = []
    mapping: dict[str, str] = {}


def _messages() -> list[Message]:
    return [
        Message(role='system', content='system message'),
        Message(role='user', content='user message'),
    ]


def _make_client(content: str = '{"foo": "bar"}', error: Exception | None = None, **kwargs):
    completions = DummyChatCompletions(content=content, error=error)
    client = OpenAIGenericClient(
        config=LLMConfig(api_key='test', model='test-model'),
        client=DummyClient(completions),
        **kwargs,
    )
    return client, completions


@pytest.mark.asyncio
async def test_defaults_to_json_schema_response_format():
    client, completions = _make_client()

    await client.generate_response(_messages(), response_model=ResponseModel)

    response_format = completions.create_calls[0]['response_format']
    assert response_format['type'] == 'json_schema'
    assert response_format['json_schema']['name'] == 'ResponseModel'
    # Conformed to OpenAI's strict subset: endpoints that translate chat.completions into
    # the Responses API reject a schema without additionalProperties: false with a 400.
    assert response_format['json_schema']['schema'] == {
        **ResponseModel.model_json_schema(),
        'additionalProperties': False,
        'required': ['foo'],
    }


@pytest.mark.asyncio
async def test_json_schema_is_conformed_recursively_and_non_destructively():
    client, completions = _make_client()

    await client.generate_response(_messages(), response_model=NestedResponseModel)

    schema = completions.create_calls[0]['response_format']['json_schema']['schema']
    # Nested $defs objects are conformed too, and every declared key becomes required
    # (including the ones that carry defaults on the Pydantic model).
    assert schema['additionalProperties'] is False
    assert schema['required'] == ['items', 'indices', 'mapping']
    nested = schema['$defs']['Nested']
    assert nested['additionalProperties'] is False
    assert nested['required'] == ['label', 'note']
    # A nullable optional stays nullable — anyOf with a null branch is strict-subset safe.
    assert {'type': 'null'} in nested['properties']['note']['anyOf']
    # A free-form map keeps its value schema; forcing additionalProperties: false there
    # would narrow it to "no keys allowed".
    assert schema['properties']['mapping']['additionalProperties'] == {'type': 'string'}
    # Pydantic caches model_json_schema(), so the transform must not mutate it in place.
    assert 'additionalProperties' not in NestedResponseModel.model_json_schema()


@pytest.mark.asyncio
async def test_json_schema_mode_does_not_inject_schema_into_prompt():
    client, completions = _make_client()
    messages = _messages()

    await client.generate_response(messages, response_model=ResponseModel)

    sent_user_content = completions.create_calls[0]['messages'][-1]['content']
    assert 'Respond with a JSON object in the following format' not in sent_user_content


@pytest.mark.asyncio
async def test_json_object_mode_uses_json_object_and_injects_schema():
    client, completions = _make_client(structured_output_mode='json_object')

    await client.generate_response(_messages(), response_model=ResponseModel)

    call = completions.create_calls[0]
    assert call['response_format'] == {'type': 'json_object'}
    # The schema must be injected into the prompt since the API will not enforce it.
    sent_user_content = call['messages'][-1]['content']
    assert 'Respond with a JSON object in the following format' in sent_user_content
    assert json.dumps(ResponseModel.model_json_schema()) in sent_user_content


@pytest.mark.asyncio
async def test_no_response_model_uses_json_object_without_injection():
    client, completions = _make_client(content='{"any": "thing"}')

    result = await client.generate_response(_messages())

    call = completions.create_calls[0]
    assert call['response_format'] == {'type': 'json_object'}
    assert (
        'Respond with a JSON object in the following format' not in call['messages'][-1]['content']
    )
    assert result == {'any': 'thing'}


@pytest.mark.asyncio
async def test_rate_limit_error_is_translated():
    rate_limit = openai.RateLimitError(
        message='slow down',
        response=SimpleNamespace(status_code=429, headers={}, request=None),
        body=None,
    )
    client, _ = _make_client(error=rate_limit)

    # Assert translation at the _generate_response level. Going through generate_response
    # would invoke the inherited tenacity retry wrapper (RateLimitError is retryable), which
    # adds real backoff sleeps and would make this unit test slow.
    with pytest.raises(RateLimitError):
        await client._generate_response(
            _messages(), response_model=ResponseModel, model=client.model
        )


@pytest.mark.asyncio
async def test_empty_content_raises_empty_response_error():
    # Empty body (flaky endpoint / refusal / length cutoff) must raise a clear error,
    # not a cryptic JSONDecodeError from json.loads(''). Asserted at _generate_response
    # level: EmptyResponseError is retryable, so generate_response would invoke the real
    # backoff retry and slow this unit test.
    client, _ = _make_client(content='')

    with pytest.raises(EmptyResponseError):
        await client._generate_response(
            _messages(), response_model=ResponseModel, model=client.model
        )


def test_empty_response_error_is_retryable():
    # An empty body is treated as a transient provider hiccup (common on local/compatible
    # endpoints), so the base retry wrapper retries it rather than failing on first try.
    from graphiti_core.llm_client.client import is_server_or_retry_error

    assert is_server_or_retry_error(EmptyResponseError('empty')) is True


@pytest.mark.parametrize(
    ('error_type', 'status_code', 'expected'),
    [
        (openai.InternalServerError, 500, True),
        (openai.InternalServerError, 503, True),
        (openai.BadRequestError, 400, False),
        (openai.AuthenticationError, 401, False),
    ],
)
def test_openai_status_error_retry_classification(error_type, status_code, expected):
    from graphiti_core.llm_client.client import is_server_or_retry_error

    error = error_type(
        message='provider error',
        response=SimpleNamespace(status_code=status_code, headers={}, request=None),
        body=None,
    )

    assert is_server_or_retry_error(error) is expected


@pytest.mark.asyncio
async def test_strips_markdown_code_fence_before_parsing():
    # Local/compatible models (e.g. Ollama/gemma) often wrap JSON in a ```json fence even
    # under a structured response_format; the client must strip it before json.loads.
    fenced = '```json\n{"foo": "bar"}\n```'
    client, _ = _make_client(content=fenced)

    result = await client.generate_response(_messages(), response_model=ResponseModel)

    assert result == {'foo': 'bar'}


@pytest.mark.asyncio
async def test_non_retryable_error_is_not_retried():
    # The old hand-rolled re-prompt loop is gone. Retry is now delegated to the base
    # tenacity wrapper, which only retries transient errors (RateLimitError /
    # JSONDecodeError). A non-retryable error (e.g. ValueError) propagates after a
    # single create call.
    client, completions = _make_client(error=ValueError('bad response'))

    with pytest.raises(ValueError):
        await client.generate_response(_messages(), response_model=ResponseModel)

    assert len(completions.create_calls) == 1


@pytest.mark.asyncio
async def test_default_model_uses_gpt_6_request_options():
    completions = DummyChatCompletions()
    client = OpenAIGenericClient(
        config=LLMConfig(api_key='test'),
        client=DummyClient(completions),
    )

    await client.generate_response(_messages(), response_model=ResponseModel)

    call = completions.create_calls[0]
    assert call['model'] == 'gpt-6-luna'
    assert 'max_completion_tokens' in call
    assert 'max_tokens' not in call
    assert 'temperature' not in call
    assert call['extra_body'] == {'prompt_cache_options': {'mode': 'explicit'}}


@pytest.mark.parametrize(
    ('model_name', 'token_parameter'),
    [
        ('gpt-5-mini', 'max_completion_tokens'),
        ('gpt-6-luna', 'max_completion_tokens'),
        ('gpt-4.1-mini', 'max_tokens'),
    ],
)
@pytest.mark.asyncio
async def test_model_uses_supported_token_parameter(model_name, token_parameter):
    completions = DummyChatCompletions()
    client = OpenAIGenericClient(
        config=LLMConfig(api_key='test', model=model_name),
        client=DummyClient(completions),
    )

    await client.generate_response(_messages(), response_model=ResponseModel)

    call = completions.create_calls[0]
    other_token_parameter = (
        'max_tokens' if token_parameter == 'max_completion_tokens' else 'max_completion_tokens'
    )
    assert token_parameter in call
    assert other_token_parameter not in call


@pytest.mark.asyncio
async def test_local_model_keeps_the_existing_request_options():
    completions = DummyChatCompletions()
    client = OpenAIGenericClient(
        config=LLMConfig(api_key='test', model='llama3.1', temperature=0.25),
        client=DummyClient(completions),
    )

    await client.generate_response(_messages(), response_model=ResponseModel)

    call = completions.create_calls[0]
    assert call['model'] == 'llama3.1'
    assert 'max_tokens' in call
    assert call['temperature'] == 0.25
    assert 'extra_body' not in call
