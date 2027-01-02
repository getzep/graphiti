from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import graphiti_core.graphiti as graphiti_module
from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti import AddBulkEpisodeResults, AddEpisodeResults, AddTripletResults
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts import default_chat_prompt_library
from graphiti_core.utils.maintenance import edge_operations
from graphiti_core.utils.maintenance.edge_operations import resolve_extracted_edges
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.llm_runtime_helpers import make_clients_for

JAN = datetime(2026, 1, 5, tzinfo=UTC)
MAR = datetime(2026, 3, 2, tzinfo=UTC)


def _edge(uuid, fact, valid_at):
    return EntityEdge(
        uuid=uuid,
        source_node_uuid='alice',
        target_node_uuid='team',
        name='PART_OF',
        fact=fact,
        group_id='group_1',
        episodes=[],
        created_at=valid_at,
        valid_at=valid_at,
    )


def _episode():
    return EpisodicNode(
        uuid='episode',
        name='episode',
        group_id='group_1',
        source=EpisodeType.message,
        source_description='test',
        content='Alice is part of team B',
        valid_at=MAR,
    )


def _nodes():
    return [
        EntityNode(uuid='alice', name='Alice', group_id='group_1', labels=['Entity']),
        EntityNode(uuid='team', name='Team B', group_id='group_1', labels=['Entity']),
    ]


def _clients():
    return make_clients_for(
        MagicMock(),
        library=default_chat_prompt_library,
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
    )


@pytest.fixture
def no_search(monkeypatch):
    monkeypatch.setattr(edge_operations, 'create_entity_edge_embeddings', AsyncMock())
    monkeypatch.setattr(
        edge_operations, 'search', AsyncMock(return_value=SimpleNamespace(edges=[]))
    )


def _dedupe_returning(candidates):
    async def dedupe(extracted_edge, *_args, **_kwargs):
        return extracted_edge, [], candidates

    return dedupe


@pytest.mark.asyncio
async def test_resolve_extracted_edges_maps_each_invalidated_edge_to_its_replacement(
    monkeypatch, no_search
):
    old = _edge('team_a_fact', 'Alice is part of team A', JAN)
    new = _edge('team_b_fact', 'Alice is part of team B', MAR)
    monkeypatch.setattr(edge_operations, '_dedupe_extracted_edge', _dedupe_returning([old]))
    invalidated_by: dict[str, list[str]] = {}

    _, invalidated, _ = await resolve_extracted_edges(
        _clients(), [new], _episode(), _nodes(), {}, {}, invalidated_by=invalidated_by
    )

    assert invalidated == [old]
    assert invalidated_by == {'team_a_fact': ['team_b_fact']}


@pytest.mark.asyncio
async def test_resolve_extracted_edges_leaves_the_map_empty_without_contradictions(
    monkeypatch, no_search
):
    new = _edge('team_b_fact', 'Alice is part of team B', MAR)
    monkeypatch.setattr(edge_operations, '_dedupe_extracted_edge', _dedupe_returning([]))
    invalidated_by: dict[str, list[str]] = {}

    await resolve_extracted_edges(
        _clients(), [new], _episode(), _nodes(), {}, {}, invalidated_by=invalidated_by
    )

    assert invalidated_by == {}


@pytest.mark.asyncio
async def test_extract_and_resolve_edges_passes_invalidated_by_through(monkeypatch):
    new = _edge('team_b_fact', 'Alice is part of team B', MAR)
    monkeypatch.setattr(graphiti_module, 'extract_edges', AsyncMock(return_value=([new], [])))

    async def fake_resolve(*_args, invalidated_by=None, **_kwargs):
        invalidated_by['team_a_fact'] = ['team_b_fact']
        return [new], [], [new]

    monkeypatch.setattr(graphiti_module, 'resolve_extracted_edges', fake_resolve)
    invalidated_by: dict[str, list[str]] = {}

    await make_bare_graphiti()._extract_and_resolve_edges(
        _episode(),
        _nodes(),
        [],
        {},
        'group_1',
        None,
        _nodes(),
        {},
        clients=_clients(),
        invalidated_by=invalidated_by,
    )

    assert invalidated_by == {'team_a_fact': ['team_b_fact']}


@pytest.mark.parametrize('model', [AddEpisodeResults, AddBulkEpisodeResults, AddTripletResults])
def test_result_models_default_to_an_empty_invalidated_by(model):
    assert model.model_fields['invalidated_by'].default_factory() == {}
