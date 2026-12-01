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
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.neo4j.operations.entity_edge_ops import Neo4jEntityEdgeOperations
from graphiti_core.driver.neo4j.operations.entity_node_ops import Neo4jEntityNodeOperations
from graphiti_core.driver.neo4j.operations.saga_node_ops import Neo4jSagaNodeOperations
from graphiti_core.driver.operation_utils import (
    require_entity_edge_ops,
    require_entity_node_ops,
    require_saga_node_ops,
)
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode, SagaNode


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
