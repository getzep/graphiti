from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from graphiti_core.edges import CommunityEdge, EntityEdge
from graphiti_core.errors import EdgeNotFoundError, GroupIdValidationError, NodeNotFoundError
from graphiti_core.namespaces.edges import (
    CommunityEdgeNamespace,
    EntityEdgeNamespace,
    EpisodicEdgeNamespace,
    HasEpisodeEdgeNamespace,
    NextEpisodeEdgeNamespace,
)
from graphiti_core.namespaces.nodes import EntityNodeNamespace, EpisodeNodeNamespace
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_episode() -> EpisodicNode:
    return EpisodicNode(
        name='episode',
        group_id='group',
        source=EpisodeType.message,
        source_description='test',
        content='test content',
        valid_at=NOW,
    )


def make_entity_node_namespace(node: EntityNode):
    driver = Mock()
    operations = Mock()
    operations.get_by_uuid = AsyncMock(return_value=node)
    operations.save = AsyncMock()
    operations.load_embeddings = AsyncMock()
    embedder = Mock()
    embedder.create = AsyncMock(return_value=[0.9])
    return EntityNodeNamespace(driver, operations, embedder), driver, operations, embedder


def make_episode_node_namespace(node: EpisodicNode):
    driver = Mock()
    operations = Mock()
    operations.get_by_uuid = AsyncMock(return_value=node)
    operations.save = AsyncMock()
    return EpisodeNodeNamespace(driver, operations), driver, operations


def make_entity_edge_namespace(edge: EntityEdge):
    driver = Mock()
    operations = Mock()
    operations.get_by_uuid = AsyncMock(return_value=edge)
    operations.save = AsyncMock()
    operations.load_embeddings = AsyncMock()
    embedder = Mock()
    embedder.create = AsyncMock(return_value=[0.9])
    return EntityEdgeNamespace(driver, operations, embedder), driver, operations, embedder


@pytest.mark.parametrize(
    ('namespace_type', 'needs_embedder'),
    [
        (EntityEdgeNamespace, True),
        (EpisodicEdgeNamespace, False),
        (CommunityEdgeNamespace, False),
        (HasEpisodeEdgeNamespace, False),
        (NextEpisodeEdgeNamespace, False),
    ],
)
async def test_edge_delete_by_group_id_validates_and_passes_tx(namespace_type, needs_embedder):
    driver = Mock()
    operations = Mock()
    operations.delete_by_group_id = AsyncMock()
    namespace = (
        namespace_type(driver, operations, Mock())
        if needs_embedder
        else namespace_type(driver, operations)
    )
    tx = Mock()

    await namespace.delete_by_group_id('group', tx=tx, batch_size=25)

    operations.delete_by_group_id.assert_awaited_once_with(driver, 'group', tx=tx, batch_size=25)
    with pytest.raises(GroupIdValidationError):
        await namespace.delete_by_group_id('')
    assert operations.delete_by_group_id.await_count == 1


async def test_community_edge_save_bulk_validates_and_passes_tx():
    driver = Mock()
    operations = Mock()
    operations.save_bulk = AsyncMock()
    namespace = CommunityEdgeNamespace(driver, operations)
    edge = CommunityEdge(
        group_id='group',
        source_node_uuid='community',
        target_node_uuid='entity',
        created_at=NOW,
    )
    tx = Mock()

    await namespace.save_bulk([edge], tx=tx, batch_size=25)

    operations.save_bulk.assert_awaited_once_with(driver, [edge], tx=tx, batch_size=25)
    invalid_edge = edge.model_copy(update={'group_id': ''})
    with pytest.raises(GroupIdValidationError):
        await namespace.save_bulk([invalid_edge])
    assert operations.save_bulk.await_count == 1


async def test_entity_update_generates_embedding_from_unchanged_name_for_attributes_only():
    node = EntityNode(
        name='before',
        group_id='group',
        summary='old summary',
        attributes={'old': True},
    )
    namespace, driver, operations, embedder = make_entity_node_namespace(node)
    tx = Mock()

    updated = await namespace.update(
        node.uuid,
        group_id='group',
        summary='new summary',
        attributes={'new': True},
        tx=tx,
    )

    assert updated is node
    assert node.name == 'before'
    assert node.summary == 'new summary'
    assert node.attributes == {'new': True}
    assert node.name_embedding == [0.9]
    embedder.create.assert_awaited_once_with(input_data=['before'])
    operations.load_embeddings.assert_not_awaited()
    operations.save.assert_awaited_once_with(driver, node, tx=tx)


async def test_entity_update_regenerates_embedding_when_name_changes():
    node = EntityNode(name='before', group_id='group', name_embedding=[0.1])
    namespace, _, operations, embedder = make_entity_node_namespace(node)

    await namespace.update(node.uuid, group_id='group', name='after')

    assert node.name == 'after'
    assert node.name_embedding == [0.9]
    embedder.create.assert_awaited_once_with(input_data=['after'])
    operations.load_embeddings.assert_not_awaited()


async def test_entity_update_propagates_not_found_and_rejects_empty_updates():
    node = EntityNode(name='before', group_id='group')
    namespace, _, operations, _ = make_entity_node_namespace(node)

    with pytest.raises(ValueError):
        await namespace.update(node.uuid, group_id='group')
    with pytest.raises(GroupIdValidationError):
        await namespace.update(node.uuid, group_id='', name='after')
    operations.get_by_uuid.assert_not_awaited()

    operations.get_by_uuid.side_effect = NodeNotFoundError(node.uuid)
    with pytest.raises(NodeNotFoundError):
        await namespace.update(node.uuid, group_id='group', name='after')


async def test_episode_update_maps_metadata_and_passes_tx():
    node = make_episode()
    node.episode_metadata = {'old': True}
    namespace, driver, operations = make_episode_node_namespace(node)
    tx = Mock()

    updated = await namespace.update(
        node.uuid,
        group_id='group',
        metadata={'new': True},
        tx=tx,
    )

    assert updated is node
    assert node.episode_metadata == {'new': True}
    operations.save.assert_awaited_once_with(driver, node, tx=tx)


async def test_episode_update_validates_and_propagates_not_found():
    node = make_episode()
    namespace, _, operations = make_episode_node_namespace(node)

    with pytest.raises(ValueError):
        await namespace.update(node.uuid, group_id='group')
    with pytest.raises(GroupIdValidationError):
        await namespace.update(node.uuid, group_id='', metadata={})
    operations.get_by_uuid.assert_not_awaited()

    operations.get_by_uuid.side_effect = NodeNotFoundError(node.uuid)
    with pytest.raises(NodeNotFoundError):
        await namespace.update(node.uuid, group_id='group', metadata={})


async def test_entity_edge_update_generates_embedding_from_unchanged_fact_for_attributes_only():
    edge = EntityEdge(
        source_node_uuid='source',
        target_node_uuid='target',
        name='RELATES_TO',
        fact='old fact',
        group_id='group',
        created_at=NOW,
        attributes={'old': True},
    )
    namespace, driver, operations, embedder = make_entity_edge_namespace(edge)
    tx = Mock()

    updated = await namespace.update(
        edge.uuid,
        group_id='group',
        attributes={'new': True},
        tx=tx,
    )

    assert updated is edge
    assert edge.fact == 'old fact'
    assert edge.attributes == {'new': True}
    assert edge.fact_embedding == [0.9]
    embedder.create.assert_awaited_once_with(input_data=['old fact'])
    operations.load_embeddings.assert_not_awaited()
    operations.save.assert_awaited_once_with(driver, edge, tx=tx)


async def test_entity_edge_update_regenerates_embedding_when_fact_changes():
    edge = EntityEdge(
        source_node_uuid='source',
        target_node_uuid='target',
        name='RELATES_TO',
        fact='old fact',
        group_id='group',
        created_at=NOW,
        fact_embedding=[0.1],
    )
    namespace, _, operations, embedder = make_entity_edge_namespace(edge)

    await namespace.update(edge.uuid, group_id='group', fact='new fact')

    assert edge.fact == 'new fact'
    assert edge.fact_embedding == [0.9]
    embedder.create.assert_awaited_once_with(input_data=['new fact'])
    operations.load_embeddings.assert_not_awaited()


async def test_entity_edge_update_propagates_not_found_and_rejects_empty_updates():
    edge = EntityEdge(
        source_node_uuid='source',
        target_node_uuid='target',
        name='RELATES_TO',
        fact='fact',
        group_id='group',
        created_at=NOW,
    )
    namespace, _, operations, _ = make_entity_edge_namespace(edge)

    with pytest.raises(ValueError):
        await namespace.update(edge.uuid, group_id='group')
    with pytest.raises(GroupIdValidationError):
        await namespace.update(edge.uuid, group_id='', fact='new')
    operations.get_by_uuid.assert_not_awaited()

    operations.get_by_uuid.side_effect = EdgeNotFoundError(edge.uuid)
    with pytest.raises(EdgeNotFoundError):
        await namespace.update(edge.uuid, group_id='group', fact='new')
