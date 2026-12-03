from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from tests.helpers_test import GraphProvider, group_id, group_id_2
from tests.llm_runtime_helpers import make_llm_runtime


def _make_graphiti(driver, mock_embedder):
    return Graphiti(
        graph_driver=driver,
        llm_runtime=make_llm_runtime(Mock(spec=LLMClient)),
        embedder=mock_embedder,
        cross_encoder=Mock(spec=CrossEncoderClient),
    )


@pytest.mark.integration
async def test_namespace_reads_and_deletes_are_group_scoped(graph_driver, mock_embedder):
    if graph_driver.provider not in {GraphProvider.NEO4J, GraphProvider.FALKORDB}:
        pytest.skip('This test covers Neo4j and FalkorDB.')
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    graphiti = _make_graphiti(graph_driver, mock_embedder)
    now = datetime.now(timezone.utc)
    entity_a = EntityNode(name='Alice', group_id=group_id)
    entity_b = EntityNode(name='Bob', group_id=group_id_2)
    target_a = EntityNode(name='Bob', group_id=group_id)
    target_b = EntityNode(name='Alice', group_id=group_id_2)
    episode_a = EpisodicNode(
        name='Episode A',
        group_id=group_id,
        source=EpisodeType.text,
        source_description='test',
        content='group A',
        valid_at=now,
    )
    episode_b = EpisodicNode(
        name='Episode B',
        group_id=group_id_2,
        source=EpisodeType.text,
        source_description='test',
        content='group B',
        valid_at=now,
    )
    edge_a = EntityEdge(
        source_node_uuid=entity_a.uuid,
        target_node_uuid=target_a.uuid,
        group_id=group_id,
        name='likes',
        fact='Alice likes Bob',
        created_at=now,
        valid_at=now,
    )
    edge_b = EntityEdge(
        source_node_uuid=entity_b.uuid,
        target_node_uuid=target_b.uuid,
        group_id=group_id_2,
        name='likes',
        fact='Alice likes Bob',
        created_at=now,
        valid_at=now,
    )

    for entity in (entity_a, entity_b, target_a, target_b):
        await graphiti.nodes.entity.save(entity)
    for episode in (episode_a, episode_b):
        await graphiti.nodes.episode.save(episode)
    for edge in (edge_a, edge_b):
        await graphiti.edges.entity.save(edge)

    for namespace, foreign in (
        (graphiti.nodes.entity, entity_b),
        (graphiti.nodes.episode, episode_b),
    ):
        with pytest.raises(NodeNotFoundError):
            await namespace.get_by_uuid(foreign.uuid, group_id)
        assert await namespace.get_by_uuids([foreign.uuid], group_id) == []
        await namespace.delete(foreign.model_copy(update={'group_id': group_id}))
        assert await namespace.get_by_uuid(foreign.uuid, group_id_2)
        await namespace.delete_by_uuids([foreign.uuid], group_id)
        assert await namespace.get_by_uuid(foreign.uuid, group_id_2)

    with pytest.raises(EdgeNotFoundError):
        await graphiti.edges.entity.get_by_uuid(edge_b.uuid, group_id)
    assert await graphiti.edges.entity.get_by_uuids([edge_b.uuid], group_id) == []
    await graphiti.edges.entity.delete(edge_b.model_copy(update={'group_id': group_id}))
    assert await graphiti.edges.entity.get_by_uuid(edge_b.uuid, group_id_2)
    await graphiti.edges.entity.delete_by_uuids([edge_b.uuid], group_id)
    assert await graphiti.edges.entity.get_by_uuid(edge_b.uuid, group_id_2)
