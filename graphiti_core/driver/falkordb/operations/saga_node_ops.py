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

import logging
from typing import Any

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.models.nodes.node_db_queries import SAGA_NODE_RETURN, get_saga_node_save_query
from graphiti_core.nodes import SagaNode, get_saga_node_from_record

logger = logging.getLogger(__name__)


def _saga_node_from_record(record: Any) -> SagaNode:
    return get_saga_node_from_record(record)


class FalkorSagaNodeOperations(SagaNodeOperations):
    async def save(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        query = get_saga_node_save_query(GraphProvider.FALKORDB)
        params: dict[str, Any] = {
            'uuid': node.uuid,
            'name': node.name,
            'group_id': node.group_id,
            'created_at': node.created_at,
            'summary': node.summary,
            'first_episode_uuid': node.first_episode_uuid,
            'last_episode_uuid': node.last_episode_uuid,
            'last_summarized_at': node.last_summarized_at,
            'last_summarized_episode_uuid': node.last_summarized_episode_uuid,
            'last_summarized_episode_valid_at': node.last_summarized_episode_valid_at,
        }
        if tx is not None:
            await tx.run(query, **params)
        else:
            await executor.execute_query(query, **params)

        logger.debug(f'Saved Saga Node to Graph: {node.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[SagaNode],
        tx: Transaction | None = None,
    ) -> None:
        for node in nodes:
            await self.save(executor, node, tx=tx)

    async def delete(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None:
        query = """
            MATCH (n:Saga {uuid: $uuid, group_id: $group_id})
            DETACH DELETE n
        """
        if tx is not None:
            await tx.run(query, uuid=node.uuid, group_id=node.group_id)
        else:
            await executor.execute_query(query, uuid=node.uuid, group_id=node.group_id)

        logger.debug(f'Deleted Node: {node.uuid}')

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,  # noqa: ARG002
    ) -> None:
        query = """
            MATCH (n:Saga {group_id: $group_id})
            DETACH DELETE n
        """
        if tx is not None:
            await tx.run(query, group_id=group_id)
        else:
            await executor.execute_query(query, group_id=group_id)

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,  # noqa: ARG002
    ) -> None:
        query = """
            MATCH (n:Saga)
            WHERE n.uuid IN $uuids AND n.group_id = $group_id
            DETACH DELETE n
        """
        if tx is not None:
            await tx.run(query, uuids=uuids, group_id=group_id)
        else:
            await executor.execute_query(query, uuids=uuids, group_id=group_id)

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
        group_id: str,
    ) -> SagaNode:
        query = (
            """
            MATCH (s:Saga {uuid: $uuid, group_id: $group_id})
            RETURN
            """
            + SAGA_NODE_RETURN
        )
        records, _, _ = await executor.execute_query(query, uuid=uuid, group_id=group_id)
        nodes = [_saga_node_from_record(r) for r in records]
        if len(nodes) == 0:
            raise NodeNotFoundError(uuid)
        return nodes[0]

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[SagaNode]:
        query = (
            """
            MATCH (s:Saga)
            WHERE s.uuid IN $uuids AND s.group_id = $group_id
            RETURN
            """
            + SAGA_NODE_RETURN
        )
        records, _, _ = await executor.execute_query(query, uuids=uuids, group_id=group_id)
        return [_saga_node_from_record(r) for r in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[SagaNode]:
        # For FalkorDB, route each group_id to its own graph database. The
        # namespace/ops path receives the base driver (default_db), so a
        # single-group read must be cloned to the group's graph or it queries
        # an empty default database and returns nothing.
        if (
            isinstance(executor, GraphDriver)
            and executor.provider == GraphProvider.FALKORDB
            and group_ids
        ):
            if len(group_ids) == 1:
                executor = executor.clone(database=group_ids[0])
            else:
                all_nodes: list[SagaNode] = []
                for gid in group_ids:
                    partial = await self.get_by_group_ids(
                        executor.clone(database=gid), [gid], limit, uuid_cursor
                    )
                    all_nodes.extend(partial)
                all_nodes.sort(key=lambda n: n.uuid, reverse=True)
                if limit is not None:
                    all_nodes = all_nodes[:limit]
                return all_nodes

        cursor_clause = 'AND s.uuid < $uuid' if uuid_cursor else ''
        limit_clause = 'LIMIT $limit' if limit is not None else ''
        query = (
            """
            MATCH (s:Saga)
            WHERE s.group_id IN $group_ids
            """
            + cursor_clause
            + """
            RETURN
            """
            + SAGA_NODE_RETURN
            + """
            ORDER BY s.uuid DESC
            """
            + limit_clause
        )
        records, _, _ = await executor.execute_query(
            query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
        )
        return [_saga_node_from_record(r) for r in records]
