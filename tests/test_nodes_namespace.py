from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.namespaces.nodes import EntityNodeNamespace, NodeNamespace
from graphiti_core.nodes import NODE_DEDUP_CANDIDATE_LIMIT, EntityNode, SagaNode


class FalkorScopeDriver:
    provider = GraphProvider.FALKORDB

    def __init__(self, database='default_db'):
        self._database = database
        self.clone_calls = []

    def clone(self, database):
        self.clone_calls.append(database)
        return FalkorScopeDriver(database)


@pytest.mark.asyncio
async def test_entity_namespace_get_by_names_uses_operations():
    driver = Mock()
    driver.graph_operations_interface = None
    operations = Mock()
    operations.get_by_names = AsyncMock(return_value=[])
    namespace = EntityNodeNamespace(driver, operations, Mock())

    result = await namespace.get_by_names(['Alice'], ['group'])

    assert result == []
    operations.get_by_names.assert_awaited_once_with(driver, ['Alice'], ['group'])


@pytest.mark.asyncio
async def test_entity_namespace_routes_group_lookup_to_named_falkor_graph():
    driver = FalkorScopeDriver()
    seen_databases = []

    async def get_by_uuid(executor, uuid, group_id):
        seen_databases.append(executor._database)
        return EntityNode(uuid=uuid, name='Alice', group_id=group_id)

    operations = SimpleNamespace(get_by_uuid=AsyncMock(side_effect=get_by_uuid))
    namespace = EntityNodeNamespace(driver, operations, Mock())

    result = await namespace.get_by_uuid('node-a', group_id='tenant-a')

    assert result.group_id == 'tenant-a'
    assert driver.clone_calls == ['tenant-a']
    assert seen_databases == ['tenant-a']


@pytest.mark.asyncio
async def test_entity_namespace_runs_group_reads_in_each_falkor_graph():
    driver = FalkorScopeDriver()
    seen_calls = []

    async def get_by_group_ids(executor, group_ids, limit, uuid_cursor, with_embeddings=False):
        seen_calls.append((executor._database, group_ids))
        return [EntityNode(name=gid, group_id=gid) for gid in group_ids]

    operations = SimpleNamespace(get_by_group_ids=AsyncMock(side_effect=get_by_group_ids))
    namespace = EntityNodeNamespace(driver, operations, Mock())

    result = await namespace.get_by_group_ids(['tenant-a', 'tenant-b'])

    assert [node.group_id for node in result] == ['tenant-a', 'tenant-b']
    assert driver.clone_calls == ['tenant-a', 'tenant-b']
    assert seen_calls == [('tenant-a', ['tenant-a']), ('tenant-b', ['tenant-b'])]


@pytest.mark.asyncio
async def test_entity_namespace_load_name_embedding_uses_operations():
    driver = Mock()
    driver.graph_operations_interface = None
    operations = Mock()
    operations.load_embeddings = AsyncMock()
    namespace = EntityNodeNamespace(driver, operations, Mock())
    node = Mock()

    await namespace.load_name_embedding(node, group_id='group')

    operations.load_embeddings.assert_awaited_once_with(driver, node, group_id='group')


@pytest.mark.asyncio
async def test_entity_namespace_get_by_attribute_values_uses_operations():
    driver = Mock()
    driver.graph_operations_interface = None
    operations = Mock()
    operations.get_by_attribute_values = AsyncMock(return_value=[])
    namespace = EntityNodeNamespace(driver, operations, Mock())

    result = await namespace.get_by_attribute_values('group', {'email': 'a@example.com'})

    assert result == []
    operations.get_by_attribute_values.assert_awaited_once_with(
        driver,
        'group',
        {'email': 'a@example.com'},
        None,
        NODE_DEDUP_CANDIDATE_LIMIT,
    )


def make_node_namespace():
    driver = Mock()
    driver.graph_operations_interface = None
    operations = {}
    for name in ('entity_node_ops', 'episode_node_ops', 'community_node_ops', 'saga_node_ops'):
        ops = Mock()
        for method in (
            'delete_by_group_id',
            'delete_by_uuids',
            'delete',
            'get_by_uuid',
            'get_by_uuids',
            'save',
        ):
            setattr(ops, method, AsyncMock(return_value=[]))
        ops.get_by_uuid.side_effect = NodeNotFoundError('uuid')
        operations[name] = ops
        setattr(driver, name, ops)
    embedder = Mock()
    embedder.create = AsyncMock(return_value=[0.1])
    return driver, operations, NodeNamespace(driver, embedder)


@pytest.mark.asyncio
async def test_node_namespace_save_uses_typed_namespace():
    driver, operations, namespace = make_node_namespace()
    node = EntityNode(name='Alice', group_id='group')

    result = await namespace.save(node)

    assert result is node
    assert node.name_embedding == [0.1]
    operations['entity_node_ops'].save.assert_awaited_once_with(driver, node, tx=None)


@pytest.mark.asyncio
async def test_node_namespace_get_by_uuid_uses_each_namespace_until_found():
    driver, operations, namespace = make_node_namespace()
    expected_node = Mock()
    expected_node.group_id = 'group'
    operations['entity_node_ops'].get_by_uuid.side_effect = NodeNotFoundError('uuid')
    operations['episode_node_ops'].get_by_uuid.side_effect = None
    operations['episode_node_ops'].get_by_uuid.return_value = expected_node

    result = await namespace.get_by_uuid('uuid', group_id='group')

    assert result is expected_node
    operations['entity_node_ops'].get_by_uuid.assert_awaited_once_with(driver, 'uuid', 'group')
    operations['episode_node_ops'].get_by_uuid.assert_awaited_once_with(driver, 'uuid', 'group')


@pytest.mark.asyncio
async def test_node_namespace_get_by_uuids_combines_typed_results():
    _, operations, namespace = make_node_namespace()
    entity = Mock(group_id='group')
    episode = Mock(group_id='group')
    community = Mock(group_id='group')
    operations['entity_node_ops'].get_by_uuids.return_value = [entity]
    operations['episode_node_ops'].get_by_uuids.return_value = [episode]
    operations['community_node_ops'].get_by_uuids.return_value = [community]

    result = await namespace.get_by_uuids(['uuid'], group_id='group')

    assert result == [entity, episode, community]


@pytest.mark.asyncio
async def test_node_namespace_gets_saga_nodes():
    driver, operations, _ = make_node_namespace()
    saga = SagaNode(name='Saga', group_id='group')
    saga_operations = Mock()
    saga_operations.get_by_uuid = AsyncMock(return_value=saga)
    saga_operations.get_by_uuids = AsyncMock(return_value=[saga])
    driver.saga_node_ops = saga_operations
    namespace = NodeNamespace(driver, Mock())

    for ops in operations.values():
        ops.get_by_uuid.side_effect = NodeNotFoundError(saga.uuid)

    assert await namespace.get_by_uuid(saga.uuid, group_id='group') is saga
    assert await namespace.get_by_uuids([saga.uuid], group_id='group') == [saga]


@pytest.mark.asyncio
async def test_node_namespace_delete_by_group_id_calls_each_typed_operation():
    driver, operations, namespace = make_node_namespace()

    await namespace.delete_by_group_id('group', batch_size=25)

    for ops in operations.values():
        ops.delete_by_group_id.assert_awaited_once_with(driver, 'group', tx=None, batch_size=25)


@pytest.mark.asyncio
async def test_node_namespace_delete_uses_typed_delete_operations():
    driver, operations, namespace = make_node_namespace()
    node = EntityNode(name='Alice', group_id='group')

    await namespace.delete(node)

    for ops in operations.values():
        ops.delete_by_uuids.assert_awaited_once_with(
            driver, [node.uuid], group_id='group', tx=None, batch_size=100
        )


@pytest.mark.asyncio
async def test_node_namespace_delete_passes_transaction_to_typed_operation():
    driver, operations, namespace = make_node_namespace()
    node = EntityNode(name='Alice', group_id='group')
    tx = Mock()

    await namespace.delete(node, tx=tx)

    operations['entity_node_ops'].delete.assert_awaited_once_with(driver, node, tx=tx)
    operations['entity_node_ops'].delete_by_uuids.assert_not_awaited()


@pytest.mark.asyncio
async def test_node_namespace_delete_by_uuids_calls_each_typed_operation():
    driver, operations, namespace = make_node_namespace()

    await namespace.delete_by_uuids(['uuid'], group_id='group', batch_size=25)

    for ops in operations.values():
        ops.delete_by_uuids.assert_awaited_once_with(
            driver, ['uuid'], group_id='group', tx=None, batch_size=25
        )
