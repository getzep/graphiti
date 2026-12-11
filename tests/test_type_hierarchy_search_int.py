from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from pydantic import create_model

from graphiti_core.embedder.client import EMBEDDING_DIM
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import node_fulltext_search
from graphiti_core.utils.maintenance import entity_type_hierarchy as hierarchy
from tests.helpers_test import GraphProvider, group_id
from tests.llm_runtime_helpers import make_llm_runtime

pytestmark = pytest.mark.integration


def _entity_type(name: str, parent: str | None = None):
    model = create_model(name)
    setattr(model, hierarchy.PARENT_ENTITY_TYPE_ATTR, parent)
    return model


@pytest.mark.asyncio
async def test_person_filter_returns_employee_node(graph_driver, monkeypatch):
    if graph_driver.provider not in (GraphProvider.NEO4J, GraphProvider.FALKORDB):
        pytest.skip('This test covers Neo4j and FalkorDB label filters.')

    entity_types = {
        'Person': _entity_type('Person'),
        'Employee': _entity_type('Employee', 'Person'),
    }
    node = EntityNode(
        name='Hierarchy Search Employee',
        group_id=group_id,
        labels=['Entity', 'Person'],
        summary='Mira is an employee.',
        name_embedding=[0.5] * EMBEDDING_DIM,
    )
    episode = EpisodicNode(
        name='episode',
        group_id=group_id,
        source=EpisodeType.text,
        source_description='test',
        content='Mira joined the platform team.',
        valid_at=datetime.now(UTC),
    )
    clients = GraphitiClients.model_construct(
        llm_runtime=make_llm_runtime(object()),
        max_coroutines=1,
    )
    monkeypatch.setattr(
        hierarchy,
        'generate_prompt_response',
        AsyncMock(return_value={'subtype_index': 1}),
    )

    await hierarchy.classify_entity_subtypes(
        clients,
        [node],
        [episode],
        {node.uuid: [0]},
        entity_types,
    )
    assert node.labels == ['Entity', 'Person', 'Employee']

    await graph_driver.build_indices_and_constraints()
    await graph_driver.entity_node_ops.save(graph_driver, node)
    try:
        results = await node_fulltext_search(
            graph_driver,
            'Hierarchy Search Employee',
            SearchFilters(node_labels=['Person']),
            group_ids=[group_id],
        )
        result_by_uuid = {result.uuid: result for result in results}
        assert node.uuid in result_by_uuid
        assert set(result_by_uuid[node.uuid].labels) == {'Entity', 'Person', 'Employee'}
    finally:
        await graph_driver.entity_node_ops.delete(graph_driver, node)
