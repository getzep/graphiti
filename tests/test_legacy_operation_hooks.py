"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from datetime import datetime, timezone
from inspect import signature
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.neo4j.operations.community_edge_ops import Neo4jCommunityEdgeOperations
from graphiti_core.driver.neo4j.operations.community_node_ops import Neo4jCommunityNodeOperations
from graphiti_core.driver.neo4j.operations.entity_edge_ops import Neo4jEntityEdgeOperations
from graphiti_core.driver.neo4j.operations.entity_node_ops import Neo4jEntityNodeOperations
from graphiti_core.driver.neo4j.operations.episode_node_ops import Neo4jEpisodeNodeOperations
from graphiti_core.driver.neo4j.operations.episodic_edge_ops import Neo4jEpisodicEdgeOperations
from graphiti_core.driver.neo4j.operations.has_episode_edge_ops import Neo4jHasEpisodeEdgeOperations
from graphiti_core.driver.neo4j.operations.next_episode_edge_ops import (
    Neo4jNextEpisodeEdgeOperations,
)
from graphiti_core.driver.neo4j.operations.saga_node_ops import Neo4jSagaNodeOperations
from graphiti_core.driver.operation_utils import (
    require_community_edge_ops,
    require_community_node_ops,
    require_entity_edge_ops,
    require_entity_node_ops,
    require_episode_node_ops,
    require_episodic_edge_ops,
    require_has_episode_edge_ops,
    require_next_episode_edge_ops,
    require_saga_node_ops,
)
from graphiti_core.driver.relate.graph_operations_interface import RelateGraphOperationsInterface
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode, SagaNode

_NAMESPACE_CONFIG = {
    'entity_node': (
        'entity_node_ops',
        require_entity_node_ops,
        Neo4jEntityNodeOperations,
        EntityNode,
    ),
    'episode_node': (
        'episode_node_ops',
        require_episode_node_ops,
        Neo4jEpisodeNodeOperations,
        EpisodicNode,
    ),
    'community_node': (
        'community_node_ops',
        require_community_node_ops,
        Neo4jCommunityNodeOperations,
        CommunityNode,
    ),
    'saga_node': (
        'saga_node_ops',
        require_saga_node_ops,
        Neo4jSagaNodeOperations,
        SagaNode,
    ),
    'entity_edge': (
        'entity_edge_ops',
        require_entity_edge_ops,
        Neo4jEntityEdgeOperations,
        EntityEdge,
    ),
    'episodic_edge': (
        'episodic_edge_ops',
        require_episodic_edge_ops,
        Neo4jEpisodicEdgeOperations,
        EpisodicEdge,
    ),
    'community_edge': (
        'community_edge_ops',
        require_community_edge_ops,
        Neo4jCommunityEdgeOperations,
        CommunityEdge,
    ),
    'has_episode_edge': (
        'has_episode_edge_ops',
        require_has_episode_edge_ops,
        Neo4jHasEpisodeEdgeOperations,
        HasEpisodeEdge,
    ),
    'next_episode_edge': (
        'next_episode_edge_ops',
        require_next_episode_edge_ops,
        Neo4jNextEpisodeEdgeOperations,
        NextEpisodeEdge,
    ),
}

_EXPECTED_LEGACY_HOOKS = [
    (
        'entity_node',
        'delete',
        'node_delete',
        ('node', 'driver'),
        (),
    ),
    (
        'entity_node',
        'delete_by_group_id',
        'node_delete_by_group_id',
        ('cls', 'driver', 'group_id', 'batch_size'),
        (),
    ),
    (
        'entity_node',
        'delete_by_uuids',
        'node_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (('group_id', None), ('batch_size', 'batch_size')),
    ),
    ('entity_node', 'save', 'node_save', ('node', 'driver'), ()),
    (
        'entity_node',
        'get_by_uuid',
        'node_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'entity_node',
        'get_by_uuids',
        'node_get_by_uuids',
        ('cls', 'driver', 'uuids', 'group_id'),
        (),
    ),
    (
        'entity_node',
        'get_by_names',
        'node_get_by_names',
        ('cls', 'driver', 'names', 'group_ids'),
        (),
    ),
    (
        'entity_node',
        'get_by_attribute_values',
        'node_get_by_attribute_values',
        ('cls', 'driver', 'group_id', 'attributes', 'node_labels', 'limit'),
        (),
    ),
    (
        'entity_node',
        'get_by_group_ids',
        'node_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    ('entity_node', 'load_embeddings', 'node_load_embeddings', ('node', 'driver'), ()),
    (
        'episode_node',
        'delete',
        'node_delete',
        ('node', 'driver'),
        (),
    ),
    (
        'episode_node',
        'delete_by_group_id',
        'node_delete_by_group_id',
        ('cls', 'driver', 'group_id', 'batch_size'),
        (),
    ),
    (
        'episode_node',
        'delete_by_uuids',
        'node_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (('group_id', None), ('batch_size', 'batch_size')),
    ),
    ('episode_node', 'save', 'episodic_node_save', ('node', 'driver'), ()),
    (
        'episode_node',
        'get_by_uuid',
        'episodic_node_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'episode_node',
        'get_by_uuids',
        'episodic_node_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'episode_node',
        'get_by_group_ids',
        'episodic_node_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    (
        'episode_node',
        'get_by_entity_node_uuid',
        'episodic_node_get_by_entity_node_uuid',
        ('cls', 'driver', 'entity_node_uuid'),
        (),
    ),
    (
        'community_node',
        'delete',
        'node_delete',
        ('node', 'driver'),
        (),
    ),
    (
        'community_node',
        'delete_by_group_id',
        'node_delete_by_group_id',
        ('cls', 'driver', 'group_id', 'batch_size'),
        (),
    ),
    (
        'community_node',
        'delete_by_uuids',
        'node_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (('group_id', None), ('batch_size', 'batch_size')),
    ),
    ('community_node', 'save', 'community_node_save', ('node', 'driver'), ()),
    (
        'community_node',
        'get_by_uuid',
        'community_node_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'community_node',
        'get_by_uuids',
        'community_node_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'community_node',
        'get_by_group_ids',
        'community_node_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    (
        'community_node',
        'load_name_embedding',
        'community_node_load_name_embedding',
        ('node', 'driver'),
        (),
    ),
    (
        'saga_node',
        'delete',
        'saga_node_delete',
        ('node', 'driver'),
        (),
    ),
    (
        'saga_node',
        'delete_by_group_id',
        'node_delete_by_group_id',
        ('cls', 'driver', 'group_id', 'batch_size'),
        (),
    ),
    (
        'saga_node',
        'delete_by_uuids',
        'node_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (('group_id', None), ('batch_size', 'batch_size')),
    ),
    ('saga_node', 'save', 'saga_node_save', ('node', 'driver'), ()),
    (
        'saga_node',
        'get_by_uuid',
        'saga_node_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'saga_node',
        'get_by_uuids',
        'saga_node_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'saga_node',
        'get_by_group_ids',
        'saga_node_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    ('entity_edge', 'delete', 'edge_delete', ('edge', 'driver'), ()),
    (
        'entity_edge',
        'delete_by_uuids',
        'edge_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    ('entity_edge', 'save', 'edge_save', ('edge', 'driver'), ()),
    (
        'entity_edge',
        'get_by_uuid',
        'edge_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'entity_edge',
        'get_by_uuids',
        'edge_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'entity_edge',
        'get_by_group_ids',
        'edge_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    (
        'entity_edge',
        'get_between_nodes',
        'edge_get_between_nodes',
        ('cls', 'driver', 'source_node_uuid', 'target_node_uuid'),
        (),
    ),
    (
        'entity_edge',
        'get_by_node_uuid',
        'edge_get_by_node_uuid',
        ('cls', 'driver', 'node_uuid'),
        (),
    ),
    ('entity_edge', 'load_embeddings', 'edge_load_embeddings', ('edge', 'driver'), ()),
    ('episodic_edge', 'delete', 'edge_delete', ('edge', 'driver'), ()),
    (
        'episodic_edge',
        'delete_by_uuids',
        'edge_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    ('episodic_edge', 'save', 'episodic_edge_save', ('edge', 'driver'), ()),
    (
        'episodic_edge',
        'get_by_uuid',
        'episodic_edge_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'episodic_edge',
        'get_by_uuids',
        'episodic_edge_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'episodic_edge',
        'get_by_group_ids',
        'episodic_edge_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    ('community_edge', 'delete', 'edge_delete', ('edge', 'driver'), ()),
    (
        'community_edge',
        'delete_by_uuids',
        'edge_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    ('community_edge', 'save', 'community_edge_save', ('edge', 'driver'), ()),
    (
        'community_edge',
        'get_by_uuid',
        'community_edge_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'community_edge',
        'get_by_uuids',
        'community_edge_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'community_edge',
        'get_by_group_ids',
        'community_edge_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    (
        'has_episode_edge',
        'delete',
        'has_episode_edge_delete',
        ('edge', 'driver'),
        (),
    ),
    (
        'has_episode_edge',
        'delete_by_uuids',
        'edge_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    ('has_episode_edge', 'save', 'has_episode_edge_save', ('edge', 'driver'), ()),
    (
        'has_episode_edge',
        'get_by_uuid',
        'has_episode_edge_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'has_episode_edge',
        'get_by_uuids',
        'has_episode_edge_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'has_episode_edge',
        'get_by_group_ids',
        'has_episode_edge_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
    (
        'next_episode_edge',
        'delete',
        'next_episode_edge_delete',
        ('edge', 'driver'),
        (),
    ),
    (
        'next_episode_edge',
        'delete_by_uuids',
        'edge_delete_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    ('next_episode_edge', 'save', 'next_episode_edge_save', ('edge', 'driver'), ()),
    (
        'next_episode_edge',
        'get_by_uuid',
        'next_episode_edge_get_by_uuid',
        ('cls', 'driver', 'uuid'),
        (),
    ),
    (
        'next_episode_edge',
        'get_by_uuids',
        'next_episode_edge_get_by_uuids',
        ('cls', 'driver', 'uuids'),
        (),
    ),
    (
        'next_episode_edge',
        'get_by_group_ids',
        'next_episode_edge_get_by_group_ids',
        ('cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'),
        (),
    ),
]


@pytest.mark.asyncio
async def test_legacy_save_hook_receives_supported_transaction():
    tx = object()
    received = []

    class Operations:
        async def save(self, driver, node, tx=None):
            return None

    async def node_save(node, driver, tx):
        received.append((node, driver, tx))

    driver = SimpleNamespace(
        graph_operations_interface=SimpleNamespace(node_save=node_save),
        entity_node_ops=Operations(),
    )
    node = EntityNode(name='Alice', group_id='group')

    await require_entity_node_ops(driver).save(driver, node, tx=tx)

    assert received == [(node, driver, tx)]


@pytest.mark.parametrize(
    ('operation_name', 'hook_name'), [('save', 'node_save'), ('delete', 'node_delete')]
)
@pytest.mark.asyncio
async def test_legacy_write_hook_without_transaction_uses_operation(operation_name, hook_name):
    tx = object()
    operation_calls = []
    hook_calls = []

    class Operations:
        async def save(self, driver, node, tx=None):
            operation_calls.append((driver, node, tx))

        async def delete(self, driver, node, tx=None):
            operation_calls.append((driver, node, tx))

    async def legacy_hook(node, driver):
        hook_calls.append((node, driver))

    driver = SimpleNamespace(
        graph_operations_interface=SimpleNamespace(**{hook_name: legacy_hook}),
        entity_node_ops=Operations(),
    )
    node = EntityNode(name='Alice', group_id='group')

    await getattr(require_entity_node_ops(driver), operation_name)(driver, node, tx=tx)

    assert operation_calls == [(driver, node, tx)]
    assert hook_calls == []


@pytest.mark.parametrize(
    ('require_operations', 'operations_attribute'),
    [
        (require_entity_node_ops, 'entity_node_ops'),
        (require_entity_edge_ops, 'entity_edge_ops'),
    ],
)
@pytest.mark.asyncio
async def test_relate_group_hooks_forward_embedding_requests(
    require_operations, operations_attribute
):
    operations = SimpleNamespace(get_by_group_ids=AsyncMock(return_value=[]))
    driver = SimpleNamespace(
        graph_operations_interface=RelateGraphOperationsInterface(),
        **{operations_attribute: operations},
    )

    await require_operations(driver).get_by_group_ids(
        driver,
        ['group'],
        with_embeddings=True,
    )

    operations.get_by_group_ids.assert_awaited_once_with(driver, ['group'], None, None, True)


_OPERATION_ARGUMENTS = {
    'group_id': 'group-a',
    'uuids': ['uuid-a', 'uuid-b'],
    'batch_size': 17,
    'uuid': 'uuid-a',
    'group_ids': ['group-a', 'group-b'],
    'limit': 8,
    'uuid_cursor': 'uuid-z',
    'with_embeddings': True,
    'names': ['node-a'],
    'attributes': {'name': 'node-a'},
    'labels': None,
    'entity_node_uuid': 'entity-a',
    'source_node_uuid': 'source-a',
    'target_node_uuid': 'target-a',
    'node_uuid': 'node-a',
    'tx': None,
}


async def test_legacy_save_hooks_run_before_operations():
    interface = SimpleNamespace(
        saga_node_save=AsyncMock(),
        node_save=AsyncMock(),
        edge_save=AsyncMock(),
    )
    driver = cast(
        GraphDriver,
        SimpleNamespace(
            graph_operations_interface=interface,
            saga_node_ops=Neo4jSagaNodeOperations(),
            entity_node_ops=Neo4jEntityNodeOperations(),
            entity_edge_ops=Neo4jEntityEdgeOperations(),
        ),
    )
    saga = SagaNode(name='saga', group_id='group')
    node = EntityNode(name='entity', group_id='group')
    edge = EntityEdge(
        source_node_uuid='source',
        target_node_uuid='target',
        name='RELATES_TO',
        fact='fact',
        group_id='group',
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    await require_saga_node_ops(driver).save(driver, saga)
    await require_entity_node_ops(driver).save(driver, node)
    await require_entity_edge_ops(driver).save(driver, edge)

    interface.saga_node_save.assert_awaited_once_with(saga, driver)
    interface.node_save.assert_awaited_once_with(node, driver)
    interface.edge_save.assert_awaited_once_with(edge, driver)


async def test_legacy_save_hook_falls_back_when_not_implemented():
    interface = SimpleNamespace(saga_node_save=AsyncMock(side_effect=NotImplementedError))
    driver = cast(
        GraphDriver,
        SimpleNamespace(
            graph_operations_interface=interface,
            saga_node_ops=Neo4jSagaNodeOperations(),
            execute_query=AsyncMock(),
        ),
    )
    saga = SagaNode(name='saga', group_id='group')

    await require_saga_node_ops(driver).save(driver, saga)

    interface.saga_node_save.assert_awaited_once_with(saga, driver)
    driver.execute_query.assert_awaited_once()


@pytest.mark.parametrize(
    (
        'namespace_type',
        'operation_name',
        'hook_name',
        'positional_arguments',
        'keyword_arguments',
    ),
    _EXPECTED_LEGACY_HOOKS,
    ids=[f'{namespace}.{operation}' for namespace, operation, *_ in _EXPECTED_LEGACY_HOOKS],
)
async def test_legacy_hook_dispatch_matches_removed_model_calls(
    namespace_type: str,
    operation_name: str,
    hook_name: str,
    positional_arguments: tuple[str, ...],
    keyword_arguments: tuple[tuple[str, str | None], ...],
):
    operations_attribute, require_operations, operations_class, model_class = _NAMESPACE_CONFIG[
        namespace_type
    ]
    operations = operations_class()
    model = object()
    result = object()
    hook = AsyncMock(return_value=result)
    interface = SimpleNamespace(**{hook_name: hook})
    driver = cast(
        GraphDriver,
        SimpleNamespace(
            graph_operations_interface=interface,
            **{operations_attribute: operations},
        ),
    )
    operation = getattr(operations, operation_name)
    operation_values = {
        **_OPERATION_ARGUMENTS,
        'executor': driver,
        'node': model,
        'edge': model,
    }
    operation_arguments = tuple(
        operation_values[parameter.name] for parameter in signature(operation).parameters.values()
    )
    expected_values = {
        **_OPERATION_ARGUMENTS,
        'cls': model_class,
        'driver': driver,
        'node': model,
        'edge': model,
        'node_labels': [],
    }

    result_from_hook = await getattr(require_operations(driver), operation_name)(
        *operation_arguments
    )

    expected_arguments = tuple(expected_values[name] for name in positional_arguments)
    expected_keywords = {
        name: None if value is None else expected_values[value] for name, value in keyword_arguments
    }
    hook.assert_awaited_once_with(*expected_arguments, **expected_keywords)
    assert result_from_hook is result


def test_legacy_hook_expectation_table_covers_all_operations():
    expected_operations = {
        (namespace, operation) for namespace, operation, *_ in _EXPECTED_LEGACY_HOOKS
    }

    assert len(_EXPECTED_LEGACY_HOOKS) == 66
    assert len(expected_operations) == len(_EXPECTED_LEGACY_HOOKS)
