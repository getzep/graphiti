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

from graphiti_core.driver.hydradb.cypher import (
    COMMUNITY_NODE_FIELDS,
    decode_embedding,
    fill_where,
    node_read_query,
)
from graphiti_core.driver.hydradb.store import (
    community_from_record,
    delete_label_by_groups,
    delete_vertices,
    execute,
    read_nodes_by_groups,
    read_nodes_by_uuids,
    require_node,
    write_community_nodes,
)
from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.nodes import CommunityNode

_READ_FIELDS = ('uuid', 'name', 'group_id', 'summary', 'created_at', 'name_embedding')


class HydraDBCommunityNodeOperations(CommunityNodeOperations):
    async def save(
        self,
        executor: QueryExecutor,
        node: CommunityNode,
        tx: Transaction | None = None,
    ) -> None:
        await write_community_nodes(executor, [node], tx, create=True)

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[CommunityNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await write_community_nodes(executor, nodes, tx, create=True)

    async def delete(
        self,
        executor: QueryExecutor,
        node: CommunityNode,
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
        await delete_label_by_groups(executor, tx, 'Community', [group_id])

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await delete_vertices(executor, tx, uuids)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str) -> CommunityNode:
        records = await read_nodes_by_uuids(executor, 'Community', [uuid], _READ_FIELDS)
        return require_node(records, uuid, community_from_record)

    async def get_by_uuids(self, executor: QueryExecutor, uuids: list[str]) -> list[CommunityNode]:
        records = await read_nodes_by_uuids(executor, 'Community', uuids, _READ_FIELDS)
        return [community_from_record(record) for record in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[CommunityNode]:
        records = await read_nodes_by_groups(
            executor,
            'Community',
            group_ids,
            _READ_FIELDS,
            limit=limit,
            uuid_cursor=uuid_cursor,
        )
        return [community_from_record(record) for record in records]

    async def load_name_embedding(self, executor: QueryExecutor, node: CommunityNode) -> None:
        query = fill_where(
            node_read_query('Community', ('uuid', 'name_embedding')),
            'n.uuid = $uuid',
        )
        records = await execute(executor, query, uuid=node.uuid)
        loaded = require_node(records, node.uuid, lambda record: record)
        node.name_embedding = decode_embedding(loaded['name_embedding'])


COMMUNITY_SAVE_FIELDS = COMMUNITY_NODE_FIELDS
