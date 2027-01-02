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

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from graphiti_core.driver.falkordb.operations.entity_edge_ops import FalkorEntityEdgeOperations
from graphiti_core.driver.falkordb.operations.saga_node_ops import FalkorSagaNodeOperations
from graphiti_core.driver.neo4j.operations.entity_edge_ops import Neo4jEntityEdgeOperations
from graphiti_core.driver.neo4j.operations.saga_node_ops import Neo4jSagaNodeOperations
from graphiti_core.driver.neptune.operations.entity_edge_ops import NeptuneEntityEdgeOperations
from graphiti_core.driver.neptune.operations.saga_node_ops import NeptuneSagaNodeOperations
from graphiti_core.driver.relate.operations.entity_edge_ops import RelateEntityEdgeOperations
from graphiti_core.driver.relate.operations.saga_node_ops import RelateSagaNodeOperations
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import SagaNode

_SAGA_OPERATIONS = [
    Neo4jSagaNodeOperations,
    FalkorSagaNodeOperations,
    NeptuneSagaNodeOperations,
    RelateSagaNodeOperations,
]
_ENTITY_EDGE_OPERATIONS = [
    Neo4jEntityEdgeOperations,
    FalkorEntityEdgeOperations,
    NeptuneEntityEdgeOperations,
    RelateEntityEdgeOperations,
]


@pytest.mark.parametrize('operations_type', _SAGA_OPERATIONS)
@pytest.mark.parametrize('bulk', [False, True])
async def test_saga_save_passes_all_query_parameters(operations_type, bulk):
    created_at = datetime(2026, 1, 1, tzinfo=UTC)
    summarized_at = datetime(2026, 1, 2, tzinfo=UTC)
    summarized_valid_at = datetime(2026, 1, 3, tzinfo=UTC)
    summarized_episode_uuid = 'summarized-episode'
    saga = SagaNode(
        uuid=str(uuid4()),
        name='saga',
        group_id='group',
        created_at=created_at,
        summary='summary',
        first_episode_uuid='first',
        last_episode_uuid='last',
        last_summarized_at=summarized_at,
        last_summarized_episode_uuid=summarized_episode_uuid,
        last_summarized_episode_valid_at=summarized_valid_at,
    )
    executor = SimpleNamespace(execute_query=AsyncMock())
    operations = operations_type()

    if bulk:
        await operations.save_bulk(executor, [saga])
    else:
        await operations.save(executor, saga)

    expected = {
        'uuid': saga.uuid,
        'name': saga.name,
        'group_id': saga.group_id,
        'created_at': saga.created_at,
        'summary': saga.summary,
        'first_episode_uuid': saga.first_episode_uuid,
        'last_episode_uuid': saga.last_episode_uuid,
        'last_summarized_at': saga.last_summarized_at,
        'last_summarized_episode_uuid': saga.last_summarized_episode_uuid,
        'last_summarized_episode_valid_at': saga.last_summarized_episode_valid_at,
    }
    assert executor.execute_query.await_count == 1
    assert executor.execute_query.await_args.kwargs == expected


def _contains_reference_time(value, reference_time):
    if isinstance(value, dict):
        return value.get('reference_time') == reference_time or any(
            _contains_reference_time(item, reference_time) for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_reference_time(item, reference_time) for item in value)
    return False


@pytest.mark.parametrize('operations_type', _ENTITY_EDGE_OPERATIONS)
@pytest.mark.parametrize('bulk', [False, True])
async def test_entity_edge_save_passes_reference_time(operations_type, bulk):
    reference_time = datetime(2026, 1, 1, tzinfo=UTC)
    edge = EntityEdge(
        uuid=str(uuid4()),
        source_node_uuid=str(uuid4()),
        target_node_uuid=str(uuid4()),
        name='RELATES_TO',
        fact='fact',
        group_id='group',
        created_at=reference_time,
        reference_time=reference_time,
    )
    executor = SimpleNamespace(execute_query=AsyncMock())
    operations = operations_type()

    if bulk:
        await operations.save_bulk(executor, [edge])
    else:
        await operations.save(executor, edge)

    assert executor.execute_query.await_count == 1
    assert _contains_reference_time(executor.execute_query.await_args.kwargs, reference_time)
