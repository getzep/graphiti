from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import create_model

import graphiti_core.graphiti as graphiti_module
from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti import Graphiti
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils.maintenance import (
    edge_operations,
    edge_type_hierarchy,
    entity_type_hierarchy,
)
from tests.llm_runtime_helpers import make_llm_runtime


def _type(name: str, parent_attr: str, parent: str | None = None):
    model = create_model(name)
    setattr(model, parent_attr, parent)
    return model


@pytest.mark.asyncio
async def test_mocked_ingestion_classifies_entity_and_edge_subtypes(monkeypatch):
    person_type = _type('Person', entity_type_hierarchy.PARENT_ENTITY_TYPE_ATTR)
    employee_type = _type('Employee', entity_type_hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Person')
    organization_type = _type('Organization', entity_type_hierarchy.PARENT_ENTITY_TYPE_ATTR)
    company_type = _type('Company', entity_type_hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Organization')
    entity_types = {
        'Person': person_type,
        'Employee': employee_type,
        'Organization': organization_type,
        'Company': company_type,
    }
    related_type = _type('RELATED_TO', edge_type_hierarchy.PARENT_EDGE_TYPE_ATTR)
    works_for_type = _type('WORKS_FOR', edge_type_hierarchy.PARENT_EDGE_TYPE_ATTR, 'RELATED_TO')
    edge_types = {'RELATED_TO': related_type, 'WORKS_FOR': works_for_type}

    episode = EpisodicNode(
        name='episode',
        group_id='hierarchy-test',
        source=EpisodeType.text,
        source_description='test',
        content='Mira works for Acme.',
        valid_at=datetime.now(UTC),
    )
    source = EntityNode(name='Mira', group_id=episode.group_id, labels=['Entity', 'Person'])
    target = EntityNode(
        name='Acme',
        group_id=episode.group_id,
        labels=['Entity', 'Organization'],
    )
    nodes = [source, target]
    edge = EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        fact='Mira works for Acme.',
        group_id=episode.group_id,
        name='RELATED_TO',
        created_at=datetime.now(UTC),
    )
    clients = GraphitiClients.model_construct(
        driver=object(),
        llm_runtime=make_llm_runtime(object()),
        embedder=object(),
        cross_encoder=object(),
        tracer=object(),
        max_coroutines=2,
    )
    graphiti = Graphiti.__new__(Graphiti)
    graphiti.concurrent_ingestion = None
    graphiti._concurrent_ingestor = None
    graphiti.clients = clients

    monkeypatch.setattr(
        graphiti_module,
        'extract_nodes',
        AsyncMock(return_value=(nodes, {source.uuid: [0], target.uuid: [0]})),
    )
    monkeypatch.setattr(
        graphiti_module,
        'resolve_extracted_nodes',
        AsyncMock(return_value=(nodes, {}, [])),
    )
    entity_prompt = AsyncMock(return_value={'subtype_index': 1})
    monkeypatch.setattr(entity_type_hierarchy, 'generate_prompt_response', entity_prompt)

    resolved_nodes, uuid_map, _, _ = await graphiti._extract_and_resolve_nodes(
        episode,
        [],
        entity_types,
        None,
    )

    assert resolved_nodes[0].labels == ['Entity', 'Person', 'Employee']
    assert resolved_nodes[1].labels == ['Entity', 'Organization', 'Company']
    assert uuid_map == {}

    monkeypatch.setattr(
        graphiti_module,
        'extract_edges',
        AsyncMock(return_value=([edge], [])),
    )
    edge_prompt = AsyncMock(return_value={'subtype_index': 1})
    monkeypatch.setattr(edge_type_hierarchy, 'generate_prompt_response', edge_prompt)
    monkeypatch.setattr(
        edge_operations,
        'create_entity_edge_embeddings',
        AsyncMock(),
    )
    monkeypatch.setattr(
        edge_operations,
        'search',
        AsyncMock(return_value=SimpleNamespace(edges=[])),
    )

    async def keep_extracted_edge(_client, extracted_edge, *_args, **_kwargs):
        return extracted_edge, [], None

    monkeypatch.setattr(edge_operations, '_dedupe_extracted_edge', keep_extracted_edge)

    resolved_edges, _, new_edges = await graphiti._extract_and_resolve_edges(
        episode,
        resolved_nodes,
        [],
        {('Person', 'Organization'): ['RELATED_TO']},
        episode.group_id,
        edge_types,
        resolved_nodes,
        uuid_map,
        entity_types=entity_types,
        clients=clients,
    )

    assert resolved_edges[0].name == 'WORKS_FOR'
    assert new_edges == resolved_edges
    assert entity_prompt.await_count == 2
    edge_prompt.assert_awaited_once()
