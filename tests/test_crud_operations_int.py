from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    SagaNode,
)
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk
from tests.helpers_test import group_id, group_id_2
from tests.llm_runtime_helpers import make_llm_runtime

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
SUPPORTED_PROVIDERS = {GraphProvider.NEO4J, GraphProvider.FALKORDB}


def make_graphiti(graph_driver):
    embedder = Mock(spec=EmbedderClient)
    embedder.create = AsyncMock(return_value=[0.1] * 384)
    return Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(Mock(spec=LLMClient)),
        embedder=embedder,
        cross_encoder=Mock(spec=CrossEncoderClient),
    )


def for_group_database(graph_driver):
    if graph_driver.provider == GraphProvider.FALKORDB:
        return graph_driver.clone(database=group_id)
    return graph_driver


def make_episode(episode_group_id: str) -> EpisodicNode:
    return EpisodicNode(
        name=f'episode-{episode_group_id}',
        group_id=episode_group_id,
        source=EpisodeType.message,
        source_description='integration test',
        content='episode content',
        valid_at=NOW,
    )


async def save_entity_nodes(graphiti: Graphiti, nodes: list[EntityNode]) -> None:
    for node in nodes:
        await graphiti.nodes.entity.save(node)


@pytest.mark.integration
async def test_entity_node_update_round_trip(graph_driver):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    driver = for_group_database(graph_driver)
    graphiti = make_graphiti(driver)
    node = EntityNode(
        name='before',
        group_id=group_id,
        labels=['Person'],
        attributes={'old': True},
    )
    await graphiti.nodes.entity.save(node)

    updated = await graphiti.nodes.entity.update(
        node.uuid,
        group_id=group_id,
        name='after',
        summary='updated summary',
        attributes={'new': True},
    )
    stored = await graphiti.nodes.entity.get_by_uuid(node.uuid, group_id)
    stored_with_embeddings = await graphiti.nodes.entity.get_by_group_ids(
        [group_id], with_embeddings=True
    )
    stored_node = next(
        candidate for candidate in stored_with_embeddings if candidate.uuid == node.uuid
    )

    assert updated.name == 'after'
    assert stored.name == 'after'
    assert stored.summary == 'updated summary'
    assert stored.attributes == {'new': True}
    assert updated.name_embedding == [0.1] * 384
    assert stored_node.name_embedding == pytest.approx([0.1] * 384)


@pytest.mark.integration
async def test_entity_node_update_saves_embedding_for_unchanged_name(graph_driver):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    graphiti = make_graphiti(for_group_database(graph_driver))
    node = EntityNode(name='same', group_id=group_id, labels=['Person'])
    await graphiti.nodes.entity.save(node)

    updated = await graphiti.nodes.entity.update(
        node.uuid,
        group_id=group_id,
        summary='updated summary',
    )
    stored_nodes = await graphiti.nodes.entity.get_by_group_ids([group_id], with_embeddings=True)
    stored = next(candidate for candidate in stored_nodes if candidate.uuid == node.uuid)

    assert updated.name == 'same'
    assert updated.name_embedding == pytest.approx([0.1] * 384)
    assert stored.name_embedding == pytest.approx([0.1] * 384)


@pytest.mark.integration
async def test_entity_edge_update_round_trip(graph_driver):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    graphiti = make_graphiti(for_group_database(graph_driver))
    source = EntityNode(name='source', group_id=group_id, labels=['Person'])
    target = EntityNode(name='target', group_id=group_id, labels=['Person'])
    await save_entity_nodes(graphiti, [source, target])
    edge = EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='RELATES_TO',
        fact='before',
        group_id=group_id,
        created_at=NOW,
        attributes={'old': True},
    )
    await graphiti.edges.entity.save(edge)

    updated = await graphiti.edges.entity.update(
        edge.uuid,
        group_id=group_id,
        fact='after',
        attributes={'new': True},
    )
    stored = await graphiti.edges.entity.get_by_uuid(edge.uuid, group_id)
    stored_edges = await graphiti.edges.entity.get_by_group_ids([group_id], with_embeddings=True)
    stored_edge = next(candidate for candidate in stored_edges if candidate.uuid == edge.uuid)

    assert stored.fact == 'after'
    assert stored.attributes['new'] is True
    assert 'old' not in stored.attributes
    assert updated.fact_embedding == pytest.approx([0.1] * 384)
    assert stored_edge.fact_embedding == pytest.approx([0.1] * 384)


@pytest.mark.integration
async def test_entity_edge_update_saves_embedding_for_unchanged_fact(graph_driver):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    graphiti = make_graphiti(for_group_database(graph_driver))
    source = EntityNode(name='source', group_id=group_id, labels=['Person'])
    target = EntityNode(name='target', group_id=group_id, labels=['Person'])
    await save_entity_nodes(graphiti, [source, target])
    edge = EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='RELATES_TO',
        fact='same',
        group_id=group_id,
        created_at=NOW,
    )
    await graphiti.edges.entity.save(edge)

    updated = await graphiti.edges.entity.update(
        edge.uuid,
        group_id=group_id,
        attributes={'updated': True},
    )
    stored_edges = await graphiti.edges.entity.get_by_group_ids([group_id], with_embeddings=True)
    stored = next(candidate for candidate in stored_edges if candidate.uuid == edge.uuid)

    assert updated.fact == 'same'
    assert updated.fact_embedding == pytest.approx([0.1] * 384)
    assert stored.fact_embedding == pytest.approx([0.1] * 384)


@pytest.mark.integration
async def test_episode_update_round_trip(graph_driver):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    graphiti = make_graphiti(for_group_database(graph_driver))
    episode = make_episode(group_id)
    episode.episode_metadata = {'before': True}
    await graphiti.nodes.episode.save(episode)

    await graphiti.nodes.episode.update(
        episode.uuid,
        group_id=group_id,
        metadata={'after': True},
    )
    stored = await graphiti.nodes.episode.get_by_uuid(episode.uuid, group_id)

    assert stored.episode_metadata == {'after': True}


@pytest.mark.integration
async def test_bulk_episode_metadata_reingestion(graph_driver):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    driver = for_group_database(graph_driver)
    episode = make_episode(group_id)
    episode.episode_metadata = {'k': 'v'}
    embedder = Mock(spec=EmbedderClient)

    await driver.episode_node_ops.save(driver, episode)
    stored = await driver.episode_node_ops.get_by_uuid(driver, episode.uuid, group_id)
    assert stored.episode_metadata == {'k': 'v'}

    await add_nodes_and_edges_bulk(driver, [stored], [], [], [], embedder)
    reloaded = await driver.episode_node_ops.get_by_uuid(driver, episode.uuid, group_id)
    assert reloaded.episode_metadata == {'k': 'v'}

    await add_nodes_and_edges_bulk(driver, [reloaded], [], [], [], embedder)
    reloaded_again = await driver.episode_node_ops.get_by_uuid(driver, episode.uuid, group_id)
    assert reloaded_again.episode_metadata == {'k': 'v'}


@pytest.mark.integration
async def test_community_edge_save_bulk_round_trip(graph_driver):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    graphiti = make_graphiti(for_group_database(graph_driver))
    community = CommunityNode(name='community', group_id=group_id)
    entity = EntityNode(name='entity', group_id=group_id, labels=['Person'])
    await graphiti.nodes.community.save(community)
    await graphiti.nodes.entity.save(entity)
    edges = [
        CommunityEdge(
            group_id=group_id,
            source_node_uuid=community.uuid,
            target_node_uuid=entity.uuid,
            created_at=NOW,
        )
    ]

    await graphiti.edges.community.save_bulk(edges)
    stored = await graphiti.edges.community.get_by_uuids([edges[0].uuid], group_id)

    assert len(stored) == 1
    assert stored[0].uuid == edges[0].uuid


@pytest.mark.integration
async def test_falkordb_crud_methods_route_to_named_group(graph_driver):
    if graph_driver.provider != GraphProvider.FALKORDB:
        pytest.skip('This test requires FalkorDB')
    graphiti = make_graphiti(graph_driver)
    named_group_id = f'crud-routing-{uuid4().hex}'
    entity = EntityNode(name='entity', group_id=named_group_id, labels=['Person'])
    community = CommunityNode(name='community', group_id=named_group_id)
    await graphiti.nodes.entity.save(entity)
    await graphiti.nodes.community.save(community)

    updated = await graphiti.nodes.entity.update(
        entity.uuid,
        group_id=named_group_id,
        summary='updated summary',
    )
    edge = CommunityEdge(
        group_id=named_group_id,
        source_node_uuid=community.uuid,
        target_node_uuid=entity.uuid,
        created_at=NOW,
    )
    await graphiti.edges.community.save_bulk([edge])
    stored = await graphiti.edges.community.get_by_uuids([edge.uuid], named_group_id)
    await graphiti.edges.community.delete_by_group_id(named_group_id)
    remaining = await graphiti.edges.community.get_by_uuids([edge.uuid], named_group_id)
    await graphiti.nodes.entity.delete_by_group_id(named_group_id)
    await graphiti.nodes.community.delete_by_group_id(named_group_id)

    assert updated.summary == 'updated summary'
    assert len(stored) == 1
    assert remaining == []


@pytest.mark.integration
@pytest.mark.parametrize('kind', ['entity', 'episodic', 'community', 'has_episode', 'next_episode'])
@pytest.mark.parametrize('use_tx', [False, True])
async def test_edge_delete_by_group_id_preserves_other_group(graph_driver, kind, use_tx):
    if graph_driver.provider not in SUPPORTED_PROVIDERS:
        pytest.skip('This test requires Neo4j or FalkorDB')
    driver = for_group_database(graph_driver)
    graphiti = make_graphiti(driver)

    if kind == 'entity':
        source_a = EntityNode(name='source-a', group_id=group_id, labels=['Person'])
        target_a = EntityNode(name='target-a', group_id=group_id, labels=['Person'])
        source_b = EntityNode(name='source-b', group_id=group_id_2, labels=['Person'])
        target_b = EntityNode(name='target-b', group_id=group_id_2, labels=['Person'])
        await save_entity_nodes(graphiti, [source_a, target_a, source_b, target_b])
        edge_a = EntityEdge(
            source_node_uuid=source_a.uuid,
            target_node_uuid=target_a.uuid,
            name='RELATES_TO',
            fact='a',
            group_id=group_id,
            created_at=NOW,
        )
        edge_b = EntityEdge(
            source_node_uuid=source_b.uuid,
            target_node_uuid=target_b.uuid,
            name='RELATES_TO',
            fact='b',
            group_id=group_id_2,
            created_at=NOW,
        )
        namespace = graphiti.edges.entity
    elif kind == 'episodic':
        source_a, source_b = make_episode(group_id), make_episode(group_id_2)
        target_a = EntityNode(name='target-a', group_id=group_id, labels=['Person'])
        target_b = EntityNode(name='target-b', group_id=group_id_2, labels=['Person'])
        await graphiti.nodes.episode.save_bulk([source_a, source_b])
        await save_entity_nodes(graphiti, [target_a, target_b])
        edge_a = EpisodicEdge(
            source_node_uuid=source_a.uuid,
            target_node_uuid=target_a.uuid,
            group_id=group_id,
            created_at=NOW,
        )
        edge_b = EpisodicEdge(
            source_node_uuid=source_b.uuid,
            target_node_uuid=target_b.uuid,
            group_id=group_id_2,
            created_at=NOW,
        )
        namespace = graphiti.edges.episodic
    elif kind == 'community':
        source_a = CommunityNode(name='community-a', group_id=group_id)
        source_b = CommunityNode(name='community-b', group_id=group_id_2)
        target_a = EntityNode(name='entity-a', group_id=group_id, labels=['Person'])
        target_b = EntityNode(name='entity-b', group_id=group_id_2, labels=['Person'])
        await graphiti.nodes.community.save(source_a)
        await graphiti.nodes.community.save(source_b)
        await save_entity_nodes(graphiti, [target_a, target_b])
        edge_a = CommunityEdge(
            source_node_uuid=source_a.uuid,
            target_node_uuid=target_a.uuid,
            group_id=group_id,
            created_at=NOW,
        )
        edge_b = CommunityEdge(
            source_node_uuid=source_b.uuid,
            target_node_uuid=target_b.uuid,
            group_id=group_id_2,
            created_at=NOW,
        )
        namespace = graphiti.edges.community
    elif kind == 'has_episode':
        source_a = SagaNode(name='saga-a', group_id=group_id)
        source_b = SagaNode(name='saga-b', group_id=group_id_2)
        target_a, target_b = make_episode(group_id), make_episode(group_id_2)
        await graphiti.nodes.saga.save_bulk([source_a, source_b])
        await graphiti.nodes.episode.save_bulk([target_a, target_b])
        edge_a = HasEpisodeEdge(
            source_node_uuid=source_a.uuid,
            target_node_uuid=target_a.uuid,
            group_id=group_id,
            created_at=NOW,
        )
        edge_b = HasEpisodeEdge(
            source_node_uuid=source_b.uuid,
            target_node_uuid=target_b.uuid,
            group_id=group_id_2,
            created_at=NOW,
        )
        namespace = graphiti.edges.has_episode
    else:
        source_a, target_a = make_episode(group_id), make_episode(group_id)
        source_b, target_b = make_episode(group_id_2), make_episode(group_id_2)
        await graphiti.nodes.episode.save_bulk([source_a, target_a, source_b, target_b])
        edge_a = NextEpisodeEdge(
            source_node_uuid=source_a.uuid,
            target_node_uuid=target_a.uuid,
            group_id=group_id,
            created_at=NOW,
        )
        edge_b = NextEpisodeEdge(
            source_node_uuid=source_b.uuid,
            target_node_uuid=target_b.uuid,
            group_id=group_id_2,
            created_at=NOW,
        )
        namespace = graphiti.edges.next_episode

    await namespace.save(edge_a)
    await namespace.save(edge_b)
    if use_tx:
        async with driver.transaction() as tx:
            await namespace.delete_by_group_id(group_id, tx=tx, batch_size=1)
    else:
        await namespace.delete_by_group_id(group_id, batch_size=1)

    with pytest.raises(EdgeNotFoundError):
        await namespace.get_by_uuid(edge_a.uuid, group_id)
    assert (await namespace.get_by_uuid(edge_b.uuid, group_id_2)).uuid == edge_b.uuid
