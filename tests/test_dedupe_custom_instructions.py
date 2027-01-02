from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import (
    ChatPrompt,
    SystemMessage,
    UserMessage,
    dedupe_edges,
    dedupe_nodes,
    default_chat_prompt_library,
)
from graphiti_core.utils.maintenance import edge_operations, node_operations
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupResolutionState,
    build_candidate_indexes,
)
from tests.llm_runtime_helpers import make_clients_for

INSTRUCTIONS = 'Atlas is the codename of a project, not the company Atlas Corp.'


def _clients(llm_client=None):
    if llm_client is None:
        llm_client = MagicMock()
        llm_client.max_tokens = 16384
    return make_clients_for(
        llm_client,
        library=default_chat_prompt_library,
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
    )


def _episode():
    return EpisodicNode(
        name='episode',
        group_id='group_1',
        source=EpisodeType.message,
        source_description='test',
        content='Atlas ships next week.',
        valid_at=datetime(2026, 3, 2, tzinfo=UTC),
    )


def _node_context(**extra):
    return {
        'extracted_nodes': [{'id': 0, 'name': 'Atlas'}],
        'existing_nodes': [{'candidate_id': 0, 'name': 'Atlas Corp'}],
        'episode_content': 'Atlas ships next week.',
        'previous_episodes': [],
        **extra,
    }


def _edge_context(**extra):
    return {
        'existing_edges': [{'idx': 0, 'fact': 'Atlas is led by Nadia'}],
        'new_edge': 'Atlas is led by Omar',
        'edge_invalidation_candidates': [],
        **extra,
    }


def _user_text(messages):
    return messages[1].content


@pytest.mark.parametrize(
    'prompt, context',
    [(dedupe_nodes.nodes, _node_context), (dedupe_edges.resolve_edge, _edge_context)],
)
def test_dedupe_prompts_include_the_instructions(prompt, context):
    assert INSTRUCTIONS in _user_text(prompt(context(custom_extraction_instructions=INSTRUCTIONS)))


@pytest.mark.parametrize(
    'prompt, context',
    [(dedupe_nodes.nodes, _node_context), (dedupe_edges.resolve_edge, _edge_context)],
)
def test_dedupe_prompts_are_unchanged_without_instructions(prompt, context):
    without_key = _user_text(prompt(context()))
    assert _user_text(prompt(context(custom_extraction_instructions=''))) == without_key
    assert _user_text(prompt(context(custom_extraction_instructions=None))) == without_key


@pytest.mark.asyncio
async def test_resolve_with_llm_sends_the_instructions(monkeypatch):
    captured: dict = {}

    def capture(context):
        captured.update(context)
        return ChatPrompt(system=SystemMessage(content='s'), user=UserMessage(content='u'))

    monkeypatch.setattr(default_chat_prompt_library.dedupe_nodes, 'nodes', capture)
    llm_client = MagicMock()
    llm_client.max_tokens = 16384
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [{'id': 0, 'name': 'Atlas', 'duplicate_candidate_id': -1}]
        }
    )
    candidate = EntityNode(name='Atlas Corp', group_id='group_1', labels=['Entity'])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    await node_operations._resolve_with_llm(
        [EntityNode(name='Atlas', group_id='group_1', labels=['Entity'])],
        build_candidate_indexes([candidate]),
        state,
        _episode(),
        [],
        None,
        clients=_clients(llm_client),
        custom_extraction_instructions=INSTRUCTIONS,
    )

    assert captured['custom_extraction_instructions'] == INSTRUCTIONS


@pytest.mark.asyncio
async def test_resolve_nodes_with_candidates_passes_the_instructions(monkeypatch):
    resolve_with_llm = AsyncMock()
    monkeypatch.setattr(node_operations, '_resolve_with_llm', resolve_with_llm)
    extracted = EntityNode(name='Atlas', group_id='group_1', labels=['Entity'])
    candidate = EntityNode(name='Orion', group_id='group_1', labels=['Entity'])

    await node_operations.resolve_nodes_with_candidates(
        _clients(),
        [extracted],
        [[candidate]],
        _episode(),
        [],
        custom_extraction_instructions=INSTRUCTIONS,
    )

    resolve_with_llm.assert_awaited_once()
    assert resolve_with_llm.await_args.kwargs['custom_extraction_instructions'] == INSTRUCTIONS


@pytest.mark.asyncio
async def test_decide_edge_against_candidates_sends_the_instructions(monkeypatch):
    prompt = AsyncMock(return_value={'duplicate_facts': [], 'contradicted_facts': []})
    monkeypatch.setattr(edge_operations, 'generate_prompt_response', prompt)

    def edge(uuid, fact):
        return EntityEdge(
            uuid=uuid,
            source_node_uuid='atlas',
            target_node_uuid='person',
            name='LED_BY',
            fact=fact,
            group_id='group_1',
            episodes=[],
            created_at=datetime(2026, 3, 2, tzinfo=UTC),
        )

    await edge_operations.decide_edge_against_candidates(
        edge('new', 'Atlas is led by Omar'),
        [edge('old', 'Atlas is led by Nadia')],
        [],
        clients=_clients(),
        custom_extraction_instructions=INSTRUCTIONS,
    )

    context = prompt.await_args.args[2]
    assert context['custom_extraction_instructions'] == INSTRUCTIONS
