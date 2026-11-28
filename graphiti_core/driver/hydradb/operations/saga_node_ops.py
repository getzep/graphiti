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

from graphiti_core.driver.hydradb.cypher import SAGA_NODE_FIELDS
from graphiti_core.driver.hydradb.store import (
    delete_label_by_groups,
    delete_vertices,
    read_nodes_by_groups,
    read_nodes_by_uuids,
    require_node,
    saga_from_record,
    write_saga_nodes,
)
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.nodes import SagaNode

_READ_FIELDS = SAGA_NODE_FIELDS


class HydraDBSagaNodeOperations(SagaNodeOperations):
    async def save(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        await write_saga_nodes(executor, [node], tx, create=True)

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[SagaNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await write_saga_nodes(executor, nodes, tx, create=True)

    async def delete(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        await delete_vertices(executor, tx, [node.uuid])

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await delete_label_by_groups(executor, tx, 'Saga', [group_id])

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await delete_vertices(executor, tx, uuids)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str) -> SagaNode:
        records = await read_nodes_by_uuids(executor, 'Saga', [uuid], _READ_FIELDS)
        return require_node(records, uuid, saga_from_record)

    async def get_by_uuids(self, executor: QueryExecutor, uuids: list[str]) -> list[SagaNode]:
        records = await read_nodes_by_uuids(executor, 'Saga', uuids, _READ_FIELDS)
        return [saga_from_record(record) for record in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[SagaNode]:
        records = await read_nodes_by_groups(
            executor,
            'Saga',
            group_ids,
            _READ_FIELDS,
            limit=limit,
            uuid_cursor=uuid_cursor,
        )
        return [saga_from_record(record) for record in records]
