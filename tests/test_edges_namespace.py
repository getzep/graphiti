from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.namespaces.edges import EdgeNamespace, EntityEdgeNamespace


def make_edge_namespace():
    driver = Mock()
    driver.graph_operations_interface = None
    operations = {}
    for name in (
        'entity_edge_ops',
        'episodic_edge_ops',
        'community_edge_ops',
        'has_episode_edge_ops',
        'next_episode_edge_ops',
    ):
        ops = Mock()
        for method in ('delete', 'delete_by_uuids', 'get_by_uuid', 'get_by_uuids', 'save'):
            setattr(ops, method, AsyncMock(return_value=[]))
        operations[name] = ops
        setattr(driver, name, ops)
    embedder = Mock()
    embedder.create = AsyncMock(return_value=[0.1])
    return driver, operations, EdgeNamespace(driver, embedder)


@pytest.mark.asyncio
async def test_entity_edge_namespace_load_fact_embedding_uses_operations():
    driver = Mock()
    driver.graph_operations_interface = None
    operations = Mock()
    operations.load_embeddings = AsyncMock()
    namespace = EntityEdgeNamespace(driver, operations, Mock())
    edge = Mock()

    await namespace.load_fact_embedding(edge, group_id='group')

    operations.load_embeddings.assert_awaited_once_with(driver, edge, group_id='group')


@pytest.mark.asyncio
async def test_edge_namespace_save_uses_typed_namespace():
    driver, operations, namespace = make_edge_namespace()
    edge = EntityEdge(
        source_node_uuid='source',
        target_node_uuid='target',
        fact='source relates to target',
        name='RELATES_TO',
        group_id='group',
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    result = await namespace.save(edge)

    assert result is edge
    assert edge.fact_embedding == [0.1]
    operations['entity_edge_ops'].save.assert_awaited_once_with(driver, edge, tx=None)


@pytest.mark.asyncio
async def test_edge_namespace_delete_uses_typed_delete_operations():
    driver, operations, namespace = make_edge_namespace()
    edge = EntityEdge(
        source_node_uuid='source',
        target_node_uuid='target',
        fact='source relates to target',
        name='RELATES_TO',
        group_id='group',
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    await namespace.delete(edge)

    for name in ('entity_edge_ops', 'episodic_edge_ops', 'community_edge_ops'):
        operations[name].delete_by_uuids.assert_awaited_once_with(
            driver, [edge.uuid], group_id='group', tx=None
        )


@pytest.mark.asyncio
async def test_edge_namespace_delete_passes_transaction_to_typed_operation():
    driver, operations, namespace = make_edge_namespace()
    edge = EntityEdge(
        source_node_uuid='source',
        target_node_uuid='target',
        fact='source relates to target',
        name='RELATES_TO',
        group_id='group',
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    tx = Mock()

    await namespace.delete(edge, tx=tx)

    operations['entity_edge_ops'].delete.assert_awaited_once_with(driver, edge, tx=tx)
    operations['entity_edge_ops'].delete_by_uuids.assert_not_awaited()


@pytest.mark.asyncio
async def test_edge_namespace_get_by_uuid_uses_each_namespace_until_found():
    driver, operations, namespace = make_edge_namespace()
    expected_edge = Mock()
    operations['entity_edge_ops'].get_by_uuid.side_effect = EdgeNotFoundError('uuid')
    operations['episodic_edge_ops'].get_by_uuid.return_value = expected_edge

    result = await namespace.get_by_uuid('uuid', group_id='group')

    assert result is expected_edge
    operations['entity_edge_ops'].get_by_uuid.assert_awaited_once_with(driver, 'uuid', 'group')
    operations['episodic_edge_ops'].get_by_uuid.assert_awaited_once_with(driver, 'uuid', 'group')


@pytest.mark.asyncio
async def test_edge_namespace_get_by_uuids_combines_typed_results():
    _, operations, namespace = make_edge_namespace()
    entity = Mock()
    episodic = Mock()
    community = Mock()
    has_episode = Mock()
    next_episode = Mock()
    for name, edge in (
        ('entity_edge_ops', entity),
        ('episodic_edge_ops', episodic),
        ('community_edge_ops', community),
        ('has_episode_edge_ops', has_episode),
        ('next_episode_edge_ops', next_episode),
    ):
        operations[name].get_by_uuids.return_value = [edge]

    result = await namespace.get_by_uuids(['uuid'], group_id='group')

    assert result == [entity, episodic, community, has_episode, next_episode]


@pytest.mark.asyncio
async def test_edge_namespace_delete_by_uuids_calls_typed_operations():
    driver, operations, namespace = make_edge_namespace()

    await namespace.delete_by_uuids(['uuid'], group_id='group')

    for name in (
        'entity_edge_ops',
        'episodic_edge_ops',
        'community_edge_ops',
        'has_episode_edge_ops',
        'next_episode_edge_ops',
    ):
        operation = operations[name].delete_by_uuids
        operation.assert_awaited_once()
        assert operation.await_args.args[:2] == (driver, ['uuid'])


@pytest.mark.asyncio
async def test_edge_namespace_delete_by_uuids_skips_unavailable_saga_operations():
    driver, operations, _ = make_edge_namespace()
    driver.has_episode_edge_ops = None
    driver.next_episode_edge_ops = None
    namespace = EdgeNamespace(driver, Mock())

    await namespace.delete_by_uuids(['uuid'], 'group')

    for name in ('entity_edge_ops', 'episodic_edge_ops', 'community_edge_ops'):
        operation = operations[name].delete_by_uuids
        operation.assert_awaited_once()
        assert operation.await_args.args[:2] == (driver, ['uuid'])
        assert operation.await_args.kwargs['group_id'] == 'group'
    assert 'has_episode' not in namespace.__dict__
    assert 'next_episode' not in namespace.__dict__
