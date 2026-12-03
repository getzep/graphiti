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


class EpisodicEdgeOperationsBase(EpisodicEdgeOperations):
    def __init__(
        self,
        provider: GraphProvider,
        return_query: str = EPISODIC_EDGE_RETURN,
        *,
        route_reads: bool = False,
        route_falkordb_groups: bool = False,
        skip_empty_bulk_save: bool = False,
        skip_empty_uuids: bool = False,
    ):
        self._provider = provider
        self._return_query = return_query
        self._route_reads = route_reads
        self._route_falkordb_groups = route_falkordb_groups
        self._skip_empty_bulk_save = skip_empty_bulk_save
        self._skip_empty_uuids = skip_empty_uuids

    @staticmethod
    async def _run(
        executor: QueryExecutor,
        tx: Transaction | None,
        query: str,
        **params: Any,
    ) -> Any:
        if tx is not None:
            return await tx.run(query, **params)
        return await executor.execute_query(query, **params)

    @staticmethod
    def _edge_from_record(record: Any) -> EpisodicEdge:
        return EpisodicEdge(
            uuid=record['uuid'],
            group_id=record['group_id'],
            source_node_uuid=record['source_node_uuid'],
            target_node_uuid=record['target_node_uuid'],
            created_at=parse_db_date(record['created_at']),  # type: ignore[arg-type]
        )

    def _routing_params(self) -> dict[str, str]:
        return {'routing_': 'r'} if self._route_reads else {}

    async def save(
        self,
        executor: QueryExecutor,
        edge: EpisodicEdge,
        tx: Transaction | None = None,
    ) -> None:
        await self._run(
            executor,
            tx,
            EPISODIC_EDGE_SAVE,
            episode_uuid=edge.source_node_uuid,
            entity_uuid=edge.target_node_uuid,
            uuid=edge.uuid,
            group_id=edge.group_id,
            created_at=edge.created_at,
        )
        logger.debug(f'Saved Edge to Graph: {edge.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EpisodicEdge],
        tx: Transaction | None = None,
        batch_size: int = 100,  # noqa: ARG002
    ) -> None:
        if not edges and self._skip_empty_bulk_save:
            return

        records = [edge.model_dump() for edge in edges]
        await self.save_bulk_records(executor, records, tx)

    async def save_bulk_records(
        self,
        executor: QueryExecutor,
        records: list[dict[str, Any]],
        tx: Transaction | None = None,
    ) -> None:
        if not records and self._skip_empty_bulk_save:
            return
        query = get_episodic_edge_save_bulk_query(self._provider)
        await self._run(executor, tx, query, episodic_edges=records)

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
        await self._run(executor, tx, query, uuid=edge.uuid, group_id=edge.group_id)
        logger.debug(f'Deleted Edge: {edge.uuid}')

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        if not uuids and self._skip_empty_uuids:
            return
        query = """
            MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER]->(m)
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            DELETE e
        """
        await self._run(executor, tx, query, uuids=uuids, group_id=group_id)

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
        await self._run(executor, tx, query, group_id=group_id)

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
            + self._return_query
        )
        records, _, _ = await executor.execute_query(
            query,
            uuid=uuid,
            group_id=group_id,
            **self._routing_params(),
        )
        edges = [self._edge_from_record(record) for record in records]
        if not edges:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[EpisodicEdge]:
        if not uuids and self._skip_empty_uuids:
            return []
        query = (
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            RETURN
            """
            + self._return_query
        )
        records, _, _ = await executor.execute_query(
            query,
            uuids=uuids,
            group_id=group_id,
            **self._routing_params(),
        )
        return [self._edge_from_record(record) for record in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EpisodicEdge]:
        if (
            self._route_falkordb_groups
            and isinstance(executor, GraphDriver)
            and executor.provider == GraphProvider.FALKORDB
            and group_ids
        ):
            if len(group_ids) == 1:
                executor = executor.clone(database=group_ids[0])
            else:
                edges: list[EpisodicEdge] = []
                for group_id in group_ids:
                    edges.extend(
                        await self.get_by_group_ids(
                            executor.clone(database=group_id),
                            [group_id],
                            limit,
                            uuid_cursor,
                        )
                    )
                edges.sort(key=lambda edge: edge.uuid, reverse=True)
                return edges[:limit] if limit is not None else edges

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
            + self._return_query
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
            **self._routing_params(),
        )
        return [self._edge_from_record(record) for record in records]
