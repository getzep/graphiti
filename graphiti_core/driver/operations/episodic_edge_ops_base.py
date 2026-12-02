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

from typing import Any

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import EpisodicEdge
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.helpers import parse_db_date
from graphiti_core.models.edges.edge_db_queries import (
    EPISODIC_EDGE_SAVE,
    get_episodic_edge_save_bulk_query,
)


class EpisodicEdgeOperationsBase(EpisodicEdgeOperations):
    def __init__(
        self,
        provider: GraphProvider,
        return_query: str,
        *,
        route_falkordb_groups: bool = False,
    ):
        self._provider = provider
        self._return_query = return_query
        self._route_falkordb_groups = route_falkordb_groups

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

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EpisodicEdge],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not edges:
            return

        query = get_episodic_edge_save_bulk_query(self._provider)
        records = [edge.model_dump() for edge in edges]
        for start in range(0, len(records), batch_size):
            await self._run(
                executor,
                tx,
                query,
                episodic_edges=records[start : start + batch_size],
            )

    async def delete(
        self,
        executor: QueryExecutor,
        edge: EpisodicEdge,
        tx: Transaction | None = None,
    ) -> None:
        query = """
            MATCH (n:Episodic)-[e:MENTIONS {uuid: $uuid}]->(m:Entity)
            DELETE e
        """
        await self._run(executor, tx, query, uuid=edge.uuid)

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
    ) -> None:
        if not uuids:
            return
        query = """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.uuid IN $uuids
            DELETE e
        """
        await self._run(executor, tx, query, uuids=uuids)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str) -> EpisodicEdge:
        query = (
            """
            MATCH (n:Episodic)-[e:MENTIONS {uuid: $uuid}]->(m:Entity)
            RETURN
            """
            + self._return_query
        )
        records, _, _ = await executor.execute_query(query, uuid=uuid)
        edges = [self._edge_from_record(record) for record in records]
        if not edges:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
    ) -> list[EpisodicEdge]:
        if not uuids:
            return []
        query = (
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE e.uuid IN $uuids
            RETURN
            """
            + self._return_query
        )
        records, _, _ = await executor.execute_query(query, uuids=uuids)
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

        conditions = ['e.group_id IN $group_ids']
        params: dict[str, Any] = {'group_ids': group_ids}
        if uuid_cursor is not None:
            conditions.append('e.uuid < $uuid')
            params['uuid'] = uuid_cursor
        if limit is not None:
            params['limit'] = limit

        query = (
            """
            MATCH (n:Episodic)-[e:MENTIONS]->(m:Entity)
            WHERE """
            + ' AND '.join(conditions)
            + '\nRETURN\n'
            + self._return_query
            + '\nORDER BY e.uuid DESC'
        )
        if limit is not None:
            query += '\nLIMIT $limit'

        records, _, _ = await executor.execute_query(query, **params)
        return [self._edge_from_record(record) for record in records]
