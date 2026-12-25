"""Structured Responses API calls through the real OpenAI SDK, with only HTTP mocked.

The other OpenAI client tests stub ``client.responses`` and so skip the SDK's own response
handling. These run the real SDK against ``httpx.MockTransport``, which is where a reply cut
off at ``max_output_tokens`` mid-JSON used to fail: ``responses.parse`` validated the partial
text itself and raised a pydantic error before Graphiti could see the cutoff.
"""

import json

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.errors import OutputTruncatedError
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.prompts.models import Message


class Answer(BaseModel):
    answer: str


def _response_body(status: str, text: str | None) -> dict:
    output = []
    if text is not None:
        output = [
            {
                'id': 'msg_1',
                'type': 'message',
                'role': 'assistant',
                'status': status,
                'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
            }
        ]
    return {
        'id': 'resp_1',
        'object': 'response',
        'created_at': 0,
        'status': status,
        'incomplete_details': {'reason': 'max_output_tokens'} if status == 'incomplete' else None,
        'model': 'gpt-6-luna',
        'output': output,
        'parallel_tool_calls': True,
        'tool_choice': 'auto',
        'tools': [],
        'usage': {
            'input_tokens': 14,
            'output_tokens': 32,
            'total_tokens': 46,
            'input_tokens_details': {'cached_tokens': 0},
            'output_tokens_details': {'reasoning_tokens': 0},
        },
    }


def _sdk(status: str, text: str | None, requests: list[dict]) -> AsyncOpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=_response_body(status, text))

    return AsyncOpenAI(
        api_key='test',
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )


def _openai_client(sdk: AsyncOpenAI) -> OpenAIClient:
    return OpenAIClient(config=LLMConfig(api_key='test', model='gpt-6-luna'), client=sdk)


def _azure_client(sdk: AsyncOpenAI) -> AzureOpenAILLMClient:
    return AzureOpenAILLMClient(azure_client=sdk, config=LLMConfig(model='gpt-6-luna'))


async def _generate(client):
    return await client.generate_response(
        [Message(role='system', content='s'), Message(role='user', content='u')],
        response_model=Answer,
        max_tokens=32,
        prompt_name='p',
    )


def _usage(client) -> tuple[int, int, int]:
    usage = client.token_tracker.get_usage()['p']
    return usage.call_count, usage.total_input_tokens, usage.total_output_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize('make_client', [_openai_client, _azure_client], ids=['openai', 'azure'])
async def test_complete_json_is_parsed(make_client):
    requests: list[dict] = []
    client = make_client(_sdk('completed', '{"answer":"ok"}', requests))

    assert await _generate(client) == {'answer': 'ok'}
    assert len(requests) == 1
    assert requests[0]['text']['format']['strict'] is True
    assert requests[0]['max_output_tokens'] == 32
    assert _usage(client) == (1, 14, 32)


@pytest.mark.asyncio
@pytest.mark.parametrize('make_client', [_openai_client, _azure_client], ids=['openai', 'azure'])
@pytest.mark.parametrize('text', [None, '{"answer":"cut'], ids=['no-text', 'partial-json'])
async def test_cutoff_raises_truncation_once_and_records_usage(make_client, text):
    requests: list[dict] = []
    client = make_client(_sdk('incomplete', text, requests))

    with pytest.raises(OutputTruncatedError):
        await _generate(client)

    assert len(requests) == 1
    assert _usage(client) == (1, 14, 32)
