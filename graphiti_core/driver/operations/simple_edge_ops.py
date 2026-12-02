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

from __future__ import annotations

from typing import Any, Generic, TypeVar

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import HasEpisodeEdge, NextEpisodeEdge
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.helpers import parse_db_date
from graphiti_core.models.edges.edge_db_queries import (
    HAS_EPISODE_EDGE_SAVE_BULK,
    NEXT_EPISODE_EDGE_SAVE_BULK,
)

EdgeT = TypeVar('EdgeT', HasEpisodeEdge, NextEpisodeEdge)


class SimpleEdgeOperations(Generic[EdgeT]):
    edge_type: type[EdgeT]
    relationship_type: str
    source_label: str
    target_label: str
    source_param: str
    target_param: str
    save_query: str
    save_bulk_query: str
    return_query: str
    route_reads = False
    route_falkordb_groups = False

    async def _run(
        self,
        executor: QueryExecutor,
        tx: Transaction | None,
        query: str,
        **params: Any,
    ) -> Any:
        if tx is not None:
            return await tx.run(query, **params)
        return await executor.execute_query(query, **params)

    def _edge_from_record(self, record: Any) -> EdgeT:
        return self.edge_type(
            uuid=record['uuid'],
            group_id=record['group_id'],
            source_node_uuid=record['source_node_uuid'],
            target_node_uuid=record['target_node_uuid'],
            created_at=parse_db_date(record['created_at']),  # type: ignore[arg-type]
        )

    def _routing_params(self) -> dict[str, str]:
        return {'routing_': 'r'} if self.route_reads else {}

    def _match_query(self, where: str) -> str:
        return (
            f'MATCH (n:{self.source_label})-[e:{self.relationship_type}]->'
            f'(m:{self.target_label})\n{where}'
        )

    async def save(
        self,
        executor: QueryExecutor,
        edge: EdgeT,
        tx: Transaction | None = None,
    ) -> None:
        params: dict[str, Any] = {
            self.source_param: edge.source_node_uuid,
            self.target_param: edge.target_node_uuid,
            'uuid': edge.uuid,
            'group_id': edge.group_id,
            'created_at': edge.created_at,
        }
        await self._run(executor, tx, self.save_query, **params)

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EdgeT],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not edges:
            return

        edge_records = [
            {
                self.source_param: edge.source_node_uuid,
                self.target_param: edge.target_node_uuid,
                'uuid': edge.uuid,
                'group_id': edge.group_id,
                'created_at': edge.created_at,
            }
            for edge in edges
        ]
        for start in range(0, len(edge_records), batch_size):
            await self._run(
                executor,
                tx,
                self.save_bulk_query,
                edges=edge_records[start : start + batch_size],
            )

    async def delete(
        self,
        executor: QueryExecutor,
        edge: EdgeT,
        tx: Transaction | None = None,
    ) -> None:
        query = self._match_query('WHERE e.uuid = $uuid\nDELETE e')
        await self._run(executor, tx, query, uuid=edge.uuid)

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
    ) -> None:
        if not uuids:
            return
        query = self._match_query('WHERE e.uuid IN $uuids\nDELETE e')
        await self._run(executor, tx, query, uuids=uuids)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str) -> EdgeT:
        query = self._match_query('WHERE e.uuid = $uuid') + '\nRETURN\n' + self.return_query
        records, _, _ = await executor.execute_query(
            query,
            uuid=uuid,
            **self._routing_params(),
        )
        edges = [self._edge_from_record(record) for record in records]
        if not edges:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    async def get_by_uuids(self, executor: QueryExecutor, uuids: list[str]) -> list[EdgeT]:
        if not uuids:
            return []
        query = self._match_query('WHERE e.uuid IN $uuids') + '\nRETURN\n' + self.return_query
        records, _, _ = await executor.execute_query(
            query,
            uuids=uuids,
            **self._routing_params(),
        )
        return [self._edge_from_record(record) for record in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EdgeT]:
        if (
            self.route_falkordb_groups
            and isinstance(executor, GraphDriver)
            and executor.provider == GraphProvider.FALKORDB
            and group_ids
        ):
            if len(group_ids) == 1:
                executor = executor.clone(database=group_ids[0])
            else:
                edges: list[EdgeT] = []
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
            self._match_query('WHERE ' + ' AND '.join(conditions))
            + '\nRETURN\n'
            + self.return_query
            + '\nORDER BY e.uuid DESC'
        )
        if limit is not None:
            query += '\nLIMIT $limit'

        records, _, _ = await executor.execute_query(
            query,
            **params,
            **self._routing_params(),
        )
        return [self._edge_from_record(record) for record in records]


class HasEpisodeEdgeOperationsBase(SimpleEdgeOperations[HasEpisodeEdge]):
    edge_type = HasEpisodeEdge
    relationship_type = 'HAS_EPISODE'
    source_label = 'Saga'
    target_label = 'Episodic'
    source_param = 'saga_uuid'
    target_param = 'episode_uuid'
    save_bulk_query = HAS_EPISODE_EDGE_SAVE_BULK
    return_query = """
        e.uuid AS uuid,
        e.group_id AS group_id,
        n.uuid AS source_node_uuid,
        m.uuid AS target_node_uuid,
        e.created_at AS created_at
    """


class NextEpisodeEdgeOperationsBase(SimpleEdgeOperations[NextEpisodeEdge]):
    edge_type = NextEpisodeEdge
    relationship_type = 'NEXT_EPISODE'
    source_label = 'Episodic'
    target_label = 'Episodic'
    source_param = 'source_episode_uuid'
    target_param = 'target_episode_uuid'
    save_bulk_query = NEXT_EPISODE_EDGE_SAVE_BULK
    return_query = """
        e.uuid AS uuid,
        e.group_id AS group_id,
        n.uuid AS source_node_uuid,
        m.uuid AS target_node_uuid,
        e.created_at AS created_at
    """
