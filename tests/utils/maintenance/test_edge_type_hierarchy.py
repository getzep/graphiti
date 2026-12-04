from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, create_model

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils.maintenance import edge_type_hierarchy as hierarchy
from tests.llm_runtime_helpers import make_llm_runtime


def _edge_type(name: str, parent: str | None = None, description: str | None = None):
    model = create_model(name)
    setattr(model, hierarchy.PARENT_EDGE_TYPE_ATTR, parent)
    model.__doc__ = description
    return model


def _edge_types() -> dict[str, type[BaseModel]]:
    return {
        'RELATED_TO': _edge_type('RELATED_TO', description='A relationship.'),
        'WORKS_FOR': _edge_type('WORKS_FOR', 'RELATED_TO', 'A work relationship.'),
        'MANAGES': _edge_type('MANAGES', 'RELATED_TO', 'A management relationship.'),
    }


def _edge(
    name: str = 'RELATED_TO',
    source_node_uuid: str = 'source',
    target_node_uuid: str = 'target',
) -> EntityEdge:
    return EntityEdge(
        source_node_uuid=source_node_uuid,
        target_node_uuid=target_node_uuid,
        fact='Mira works for Acme.',
        group_id='hierarchy-test',
        name=name,
        created_at=datetime.now(UTC),
    )


def _episode() -> EpisodicNode:
    return EpisodicNode(
        name='episode',
        group_id='hierarchy-test',
        source=EpisodeType.text,
        source_description='test',
        content='Mira works for Acme.',
        valid_at=datetime.now(UTC),
    )


def _clients() -> GraphitiClients:
    return GraphitiClients.model_construct(
        llm_runtime=make_llm_runtime(object()),
        max_coroutines=2,
    )


def test_edge_hierarchy_helpers_select_top_level_types():
    edge_types = _edge_types()

    assert hierarchy.parent_edge_type(edge_types['WORKS_FOR']) == 'RELATED_TO'
    assert hierarchy.build_edge_type_hierarchy(edge_types) == {
        'RELATED_TO': ['MANAGES', 'WORKS_FOR'],
    }
    assert hierarchy.top_level_edge_types(edge_types) == {
        'RELATED_TO': edge_types['RELATED_TO'],
    }
    assert hierarchy.is_strict_ancestor('RELATED_TO', 'WORKS_FOR', edge_types)
    assert not hierarchy.is_strict_ancestor('WORKS_FOR', 'WORKS_FOR', edge_types)


@pytest.mark.asyncio
async def test_edge_classifier_selects_a_subtype_and_checks_endpoint_types(monkeypatch):
    generate_prompt = AsyncMock(return_value={'subtype_index': 2})
    monkeypatch.setattr(hierarchy, 'generate_prompt_response', generate_prompt)
    source = EntityNode(name='Mira', group_id='hierarchy-test', labels=['Entity', 'Person'])
    target = EntityNode(name='Acme', group_id='hierarchy-test', labels=['Entity', 'Organization'])
    edge = _edge(source_node_uuid=source.uuid, target_node_uuid=target.uuid)

    await hierarchy.classify_edge_subtypes(
        _clients(),
        [edge],
        _episode(),
        {source.uuid: source, target.uuid: target},
        _edge_types(),
        {('Person', 'Organization'): ['RELATED_TO']},
    )

    assert edge.name == 'WORKS_FOR'
    generate_prompt.assert_awaited_once()
    args, kwargs = generate_prompt.await_args
    assert args[1] == 'classify_edge_subtype.classify'
    assert args[2]['source_entity_name'] == 'Mira'
    assert kwargs['group_id'] == edge.group_id


@pytest.mark.asyncio
async def test_edge_classifier_does_not_call_the_llm_without_valid_parents(monkeypatch):
    generate_prompt = AsyncMock()
    monkeypatch.setattr(hierarchy, 'generate_prompt_response', generate_prompt)
    edge_types = {
        'RELATED_TO': _edge_type('RELATED_TO'),
        'ORPHAN': _edge_type('ORPHAN', 'Missing'),
    }

    await hierarchy.classify_edge_subtypes(
        _clients(),
        [_edge()],
        _episode(),
        {},
        edge_types,
        {},
    )

    generate_prompt.assert_not_awaited()


@pytest.mark.asyncio
async def test_edge_classifier_stops_at_maximum_depth(monkeypatch):
    generate_prompt = AsyncMock(return_value={'subtype_index': 1})
    monkeypatch.setattr(hierarchy, 'generate_prompt_response', generate_prompt)
    edge_types = {
        f'Type{index}': _edge_type(
            f'Type{index}',
            f'Type{index - 1}' if index else None,
        )
        for index in range(hierarchy.MAX_EDGE_TYPE_SUBTYPE_DEPTH + 2)
    }
    edge = _edge('Type0')

    await hierarchy.classify_edge_subtypes(
        _clients(),
        [edge],
        _episode(),
        {},
        edge_types,
        {},
    )

    assert edge.name == f'Type{hierarchy.MAX_EDGE_TYPE_SUBTYPE_DEPTH}'
    assert generate_prompt.await_count == hierarchy.MAX_EDGE_TYPE_SUBTYPE_DEPTH
