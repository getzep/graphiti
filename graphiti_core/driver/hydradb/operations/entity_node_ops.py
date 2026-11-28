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

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from graphiti_core.driver.hydradb.cypher import (
    ENTITY_NODE_READ_FIELDS,
    HydraDBCapabilityError,
    decode_embedding,
    encode_datetime,
    equality_any,
    fill_where,
    identifier,
    node_read_query,
)
from graphiti_core.driver.hydradb.store import (
    delete_label_by_groups,
    delete_vertices,
    entity_from_record,
    entity_record_from_node,
    execute,
    read_nodes_by_groups,
    read_nodes_by_uuids,
    require_node,
    write_entity_records,
)
from graphiti_core.driver.operations.entity_node_ops import EntityNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.nodes import EntityNode


class HydraDBEntityNodeOperations(EntityNodeOperations):
    async def save(
        self,
        executor: QueryExecutor,
        node: EntityNode,
        tx: Transaction | None = None,
    ) -> None:
        await write_entity_records(executor, [entity_record_from_node(node)], tx, create=True)

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await self.save_bulk_records(
            executor, [entity_record_from_node(node) for node in nodes], tx
        )

    async def save_bulk_records(
        self,
        executor: QueryExecutor,
        records: Sequence[Mapping[str, Any]],
        tx: Transaction | None = None,
    ) -> None:
        await write_entity_records(executor, records, tx, create=True)

    async def update_bulk_records(
        self,
        executor: QueryExecutor,
        records: Sequence[Mapping[str, Any]],
        tx: Transaction | None = None,
    ) -> None:
        """Update nodes that exist. ``UNWIND MATCH SET`` cannot write, so each row is a MATCH."""
        await write_entity_records(executor, records, tx, create=False)

    async def delete(
        self,
        executor: QueryExecutor,
        node: EntityNode,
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
        await delete_label_by_groups(executor, tx, 'Entity', [group_id])

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await delete_vertices(executor, tx, uuids)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str) -> EntityNode:
        records = await read_nodes_by_uuids(executor, 'Entity', [uuid], ENTITY_NODE_READ_FIELDS)
        return require_node(records, uuid, entity_from_record)

    async def get_by_uuids(self, executor: QueryExecutor, uuids: list[str]) -> list[EntityNode]:
        records = await read_nodes_by_uuids(executor, 'Entity', uuids, ENTITY_NODE_READ_FIELDS)
        return [entity_from_record(record) for record in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EntityNode]:
        records = await read_nodes_by_groups(
            executor,
            'Entity',
            group_ids,
            ENTITY_NODE_READ_FIELDS,
            limit=limit,
            uuid_cursor=uuid_cursor,
        )
        return [entity_from_record(record) for record in records]

    async def get_by_attribute_values(
        self,
        executor: QueryExecutor,
        group_id: str,
        attributes: dict[str, Any],
        node_labels: list[str] | None = None,
        limit: int = 100,
    ) -> list[EntityNode]:
        if not attributes:
            return []
        where_parts = ['n.group_id = $group_id']
        params: dict[str, Any] = {'group_id': group_id, 'limit': limit}
        for index, (name, value) in enumerate(attributes.items()):
            identifier(str(name))
            if isinstance(value, (list, dict)):
                raise HydraDBCapabilityError(
                    'HydraDB compares scalar properties only. List and map attributes '
                    'are stored in attributes_json and cannot be filtered in WHERE.'
                )
            key = f'attribute_{index}'
            where_parts.append(f'n.{name} = ${key}')
            params[key] = encode_datetime(value) if isinstance(value, datetime) else value
        query = fill_where(
            node_read_query('Entity', ENTITY_NODE_READ_FIELDS, limit=True),
            ' AND '.join(where_parts),
        )
        records = await execute(executor, query, **params)
        nodes = [entity_from_record(record) for record in records]
        if node_labels:
            # A node pattern takes one label. Extra labels are stored on the node
            # and checked here instead of with ``n:A|B``, which is rejected.
            wanted = set(node_labels)
            nodes = [node for node in nodes if wanted.intersection(node.labels)]
        return nodes

    async def load_embeddings(self, executor: QueryExecutor, node: EntityNode) -> None:
        where, params = equality_any('n.uuid', [node.uuid], 'uuid')
        query = fill_where(
            node_read_query('Entity', ('uuid', 'name_embedding')),
            where,
        )
        records = await execute(executor, query, **params)
        loaded = require_node(records, node.uuid, lambda record: record)
        node.name_embedding = decode_embedding(loaded['name_embedding'])

    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
        batch_size: int = 100,
    ) -> None:
        del batch_size
        if not nodes:
            return
        records = await read_nodes_by_uuids(
            executor, 'Entity', [node.uuid for node in nodes], ('uuid', 'name_embedding')
        )
        found = {record['uuid']: decode_embedding(record['name_embedding']) for record in records}
        for node in nodes:
            if node.uuid in found:
                node.name_embedding = found[node.uuid]
