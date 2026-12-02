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
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import EpisodicEdge
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.helpers import parse_db_date
from graphiti_core.models.edges.edge_db_queries import (
    EPISODIC_EDGE_RETURN,
    EPISODIC_EDGE_SAVE,
    get_episodic_edge_save_bulk_query,
)

logger = logging.getLogger(__name__)


def _episodic_edge_from_record(record: Any) -> EpisodicEdge:
    return EpisodicEdge(
        uuid=record['uuid'],
        group_id=record['group_id'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        created_at=parse_db_date(record['created_at']),  # type: ignore[arg-type]
    )


class FalkorEpisodicEdgeOperations(EpisodicEdgeOperations):
    async def save(
        self,
        executor: QueryExecutor,
        edge: EpisodicEdge,
        tx: Transaction | None = None,
    ) -> None:
        params: dict[str, Any] = {
            'episode_uuid': edge.source_node_uuid,
            'entity_uuid': edge.target_node_uuid,
            'uuid': edge.uuid,
            'group_id': edge.group_id,
            'created_at': edge.created_at,
        }
        if tx is not None:
            await tx.run(EPISODIC_EDGE_SAVE, **params)
        else:
            await executor.execute_query(EPISODIC_EDGE_SAVE, **params)

        logger.debug(f'Saved Edge to Graph: {edge.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EpisodicEdge],
        tx: Transaction | None = None,
        batch_size: int = 100,  # noqa: ARG002
    ) -> None:
        query = get_episodic_edge_save_bulk_query(GraphProvider.FALKORDB)
        edge_dicts = [e.model_dump() for e in edges]
        if tx is not None:
            await tx.run(query, episodic_edges=edge_dicts)
        else:
            await executor.execute_query(query, episodic_edges=edge_dicts)

    async def delete(
        self,
        executor: QueryExecutor,
        edge: EpisodicEdge,
        tx: Transaction | None = None,
    ) -> None:
        query = """
            MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER {uuid: $uuid, group_id: $group_id}]->(m)
            DELETE e
        """
        if tx is not None:
            await tx.run(query, uuid=edge.uuid, group_id=edge.group_id)
        else:
            await executor.execute_query(query, uuid=edge.uuid, group_id=edge.group_id)

        logger.debug(f'Deleted Edge: {edge.uuid}')

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        query = """
            MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER]->(m)
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            DELETE e
        """
        if tx is not None:
            await tx.run(query, uuids=uuids, group_id=group_id)
        else:
            await executor.execute_query(query, uuids=uuids, group_id=group_id)

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,  # noqa: ARG002
    ) -> None:
        query = """
            MATCH ()-[r:MENTIONS]->()
            WHERE r.group_id = $group_id
            DELETE r
        """
        if tx is not None:
            await tx.run(query, group_id=group_id)
        else:
            await executor.execute_query(query, group_id=group_id)

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
        group_id: str,
    ) -> EpisodicEdge:
        query = (
            """
            MATCH (n:Episodic)-[e:MENTIONS {uuid: $uuid, group_id: $group_id}]->(m:Entity)
            RETURN
            """
            + EPISODIC_EDGE_RETURN
        )
        records, _, _ = await executor.execute_query(query, uuid=uuid, group_id=group_id)
        edges = [_episodic_edge_from_record(r) for r in records]
        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[EpisodicEdge]:
        query = (
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            RETURN
            """
            + EPISODIC_EDGE_RETURN
        )
        records, _, _ = await executor.execute_query(query, uuids=uuids, group_id=group_id)
        return [_episodic_edge_from_record(r) for r in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EpisodicEdge]:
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
                all_edges: list[EpisodicEdge] = []
                for gid in group_ids:
                    partial = await self.get_by_group_ids(
                        executor.clone(database=gid), [gid], limit, uuid_cursor
                    )
                    all_edges.extend(partial)
                all_edges.sort(key=lambda e: e.uuid, reverse=True)
                if limit is not None:
                    all_edges = all_edges[:limit]
                return all_edges

        cursor_clause = 'AND e.uuid < $uuid' if uuid_cursor else ''
        limit_clause = 'LIMIT $limit' if limit is not None else ''
        query = (
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.group_id IN $group_ids
            """
            + cursor_clause
            + """
            RETURN
            """
            + EPISODIC_EDGE_RETURN
            + """
            ORDER BY e.uuid DESC
            """
            + limit_clause
        )
        records, _, _ = await executor.execute_query(
            query,
            group_ids=group_ids,
            uuid=uuid_cursor,
            limit=limit,
        )
        return [_episodic_edge_from_record(r) for r in records]
