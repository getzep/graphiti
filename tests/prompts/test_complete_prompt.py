"""Tests for GraphitiClients.complete_prompt facade."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.graphiti_types import GraphitiClients, resolve_prompt_messages
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.prompt_config import LLMTransport
from graphiti_core.prompts import create_prompt_library, default_chat_prompt_library
from graphiti_core.prompts.extract_nodes import ExtractedEntities
from graphiti_core.prompts.models import ChatPrompt, SystemMessage, UserMessage
from tests.llm_runtime_helpers import TEST_MODEL_ID, make_llm_runtime


def _clients(library=None, llm=None) -> GraphitiClients:
    llm_client = llm or MagicMock()
    if not hasattr(llm_client, 'generate_response') or not isinstance(
        llm_client.generate_response, AsyncMock
    ):
        llm_client.generate_response = AsyncMock(return_value={'extracted_entities': []})
    return GraphitiClients.model_construct(
        driver=MagicMock(),
        llm_runtime=make_llm_runtime(llm_client, library=library),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
    )


@pytest.mark.asyncio
async def test_complete_prompt_uses_fixed_schema():
    clients = _clients()
    await clients.complete_prompt(
        'extract_nodes.extract_message',
        {
            'episode_content': 'hi',
            'previous_episodes': [],
            'custom_extraction_instructions': '',
            'entity_types': [],
            'source_description': 't',
        },
    )
    kwargs = clients.llm_client.generate_response.await_args.kwargs
    assert kwargs['response_model'] is ExtractedEntities
    assert kwargs['prompt_name'] == 'extract_nodes.extract_message'
    assert kwargs['model'] == TEST_MODEL_ID


@pytest.mark.asyncio
async def test_complete_prompt_honors_chat_prompt_override():
    lib = create_prompt_library(
        {
            'extract_nodes': {
                'extract_message': lambda ctx: ChatPrompt(
                    system=SystemMessage(content='OVERRIDE'),
                    user=UserMessage(content='u'),
                )
            }
        }
    )
    clients = _clients(lib)
    await clients.complete_prompt(
        'extract_nodes.extract_message',
        {
            'episode_content': 'hi',
            'previous_episodes': [],
            'custom_extraction_instructions': '',
            'entity_types': [],
            'source_description': 't',
        },
    )
    messages = clients.llm_client.generate_response.await_args.args[0]
    assert messages[0].content.startswith('OVERRIDE')


@pytest.mark.asyncio
async def test_complete_prompt_rejects_wrong_schema():
    from pydantic import BaseModel

    class Other(BaseModel):
        x: int = 1

    clients = _clients()
    with pytest.raises(ValueError, match='schema overrides are not allowed'):
        await clients.complete_prompt(
            'extract_nodes.extract_message',
            {
                'episode_content': 'hi',
                'previous_episodes': [],
                'custom_extraction_instructions': '',
                'entity_types': [],
                'source_description': 't',
            },
            response_model=Other,
        )


@pytest.mark.asyncio
async def test_complete_prompt_passes_model_size_and_attribute_flag():
    from graphiti_core.llm_client.config import ModelSize

    clients = _clients()
    await clients.complete_prompt(
        'extract_nodes.extract_message',
        {
            'episode_content': 'hi',
            'previous_episodes': [],
            'custom_extraction_instructions': '',
            'entity_types': [],
            'source_description': 't',
        },
        model_size=ModelSize.small,
        attribute_extraction=True,
        group_id='g1',
    )
    kwargs = clients.llm_client.generate_response.await_args.kwargs
    assert kwargs['model_size'] is ModelSize.small
    assert kwargs['attribute_extraction'] is True
    assert kwargs['group_id'] == 'g1'


@pytest.mark.asyncio
async def test_complete_prompt_routes_to_runtime_transport():
    from graphiti_core.llm_client.llm_runtime import LLMRuntime

    transport_client = MagicMock(spec=LLMClient)
    transport_client.generate_response = AsyncMock(return_value={'extracted_entities': []})
    runtime = LLMRuntime(model=LLMTransport(transport_client).model('gpt-4.1'))
    clients = GraphitiClients.model_construct(
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
        llm_runtime=runtime,
    )
    await clients.complete_prompt(
        'extract_nodes.extract_message',
        {
            'episode_content': 'hi',
            'previous_episodes': [],
            'custom_extraction_instructions': '',
            'entity_types': [],
            'source_description': 't',
        },
    )
    transport_client.generate_response.assert_awaited_once()
    kwargs = transport_client.generate_response.await_args.kwargs
    assert kwargs['model'] == 'gpt-4.1'
    assert 'small_model' not in kwargs
    assert clients.llm_client is transport_client


def test_resolve_prompt_messages_uses_default_library_without_clients():
    context = {'saga_name': 'test saga', 'existing_summary': '', 'episodes': ['ep']}
    expected = default_chat_prompt_library.summarize_sagas.summarize_saga(context).as_messages()

    messages = resolve_prompt_messages(
        'summarize_sagas.summarize_saga',
        context,
    )

    assert messages == expected


def test_resolve_prompt_messages_uses_runtime_library_override():
    library = create_prompt_library(
        {
            'summarize_sagas': {
                'summarize_saga': lambda context: ChatPrompt(
                    system=SystemMessage(content='CUSTOM_SAGA_PROMPT'),
                    user=UserMessage(content=context['saga_name']),
                )
            }
        }
    )
    clients = _clients(library)

    messages = resolve_prompt_messages(
        'summarize_sagas.summarize_saga',
        {'saga_name': 'test saga'},
        clients=clients,
    )

    assert 'CUSTOM_SAGA_PROMPT' in messages[0].content
    assert messages[1].content == 'test saga'
