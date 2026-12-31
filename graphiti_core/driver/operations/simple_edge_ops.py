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

import logging
from typing import Any, Generic, TypeVar

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.operations.query_runner import _run
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import HasEpisodeEdge, NextEpisodeEdge
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.helpers import parse_db_date
from graphiti_core.models.edges.edge_db_queries import (
    HAS_EPISODE_EDGE_SAVE,
    NEXT_EPISODE_EDGE_SAVE,
    SIMPLE_EDGE_RETURN,
)

logger = logging.getLogger(__name__)

EdgeT = TypeVar('EdgeT', HasEpisodeEdge, NextEpisodeEdge)


class SimpleEdgeOperations(Generic[EdgeT]):
    edge_type: type[EdgeT]
    relationship_type: str
    source_label: str
    target_label: str
    source_param: str
    target_param: str
    save_query: str
    return_query: str
    route_reads = False
    route_falkordb_groups = False
    skip_empty_uuids = False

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
        await _run(executor, tx, self.save_query, **params)
        logger.debug(f'Saved Edge to Graph: {edge.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EdgeT],
        tx: Transaction | None = None,
    ) -> None:
        for edge in edges:
            await self.save(executor, edge, tx=tx)

    async def delete(
        self,
        executor: QueryExecutor,
        edge: EdgeT,
        tx: Transaction | None = None,
    ) -> None:
        query = f"""
            MATCH (n:{self.source_label})-[e:{self.relationship_type} {{uuid: $uuid, group_id: $group_id}}]->(m:{self.target_label})
            DELETE e
        """
        await _run(executor, tx, query, uuid=edge.uuid, group_id=edge.group_id)
        logger.debug(f'Deleted Edge: {edge.uuid}')

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        if not uuids and self.skip_empty_uuids:
            return
        query = f"""
            MATCH (n:{self.source_label})-[e:{self.relationship_type}]->(m:{self.target_label})
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            DELETE e
        """
        await _run(executor, tx, query, uuids=uuids, group_id=group_id)

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,  # noqa: ARG002
    ) -> None:
        query = f"""
            MATCH (:{self.source_label})-[r:{self.relationship_type}]->(:{self.target_label})
            WHERE r.group_id = $group_id
            DELETE r
        """
        await _run(executor, tx, query, group_id=group_id)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str, group_id: str) -> EdgeT:
        query = (
            f"""
            MATCH (n:{self.source_label})-[e:{self.relationship_type} {{uuid: $uuid, group_id: $group_id}}]->(m:{self.target_label})
            RETURN
            """
            + self.return_query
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
    ) -> list[EdgeT]:
        if not uuids and self.skip_empty_uuids:
            return []
        query = (
            f"""
            MATCH (n:{self.source_label})-[e:{self.relationship_type}]->(m:{self.target_label})
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            RETURN
            """
            + self.return_query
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

        cursor_clause = 'AND e.uuid < $uuid' if uuid_cursor else ''
        limit_clause = 'LIMIT $limit' if limit is not None else ''
        query = (
            f"""
            MATCH (n:{self.source_label})-[e:{self.relationship_type}]->(m:{self.target_label})
            WHERE e.group_id IN $group_ids
            """
            + cursor_clause
            + """
            RETURN
            """
            + self.return_query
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


class HasEpisodeEdgeOperationsBase(SimpleEdgeOperations[HasEpisodeEdge]):
    edge_type = HasEpisodeEdge
    relationship_type = 'HAS_EPISODE'
    source_label = 'Saga'
    target_label = 'Episodic'
    source_param = 'saga_uuid'
    target_param = 'episode_uuid'
    save_query = HAS_EPISODE_EDGE_SAVE
    return_query = SIMPLE_EDGE_RETURN


class NextEpisodeEdgeOperationsBase(SimpleEdgeOperations[NextEpisodeEdge]):
    edge_type = NextEpisodeEdge
    relationship_type = 'NEXT_EPISODE'
    source_label = 'Episodic'
    target_label = 'Episodic'
    source_param = 'source_episode_uuid'
    target_param = 'target_episode_uuid'
    save_query = NEXT_EPISODE_EDGE_SAVE
    return_query = SIMPLE_EDGE_RETURN

    async def delete_between(
        self,
        executor: QueryExecutor,
        source_node_uuid: str,
        target_node_uuid: str,
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        query = """
            MATCH (source:Episodic {uuid: $source_node_uuid, group_id: $group_id})
                  -[e:NEXT_EPISODE {group_id: $group_id}]->
                  (target:Episodic {uuid: $target_node_uuid, group_id: $group_id})
            DELETE e
        """
        await _run(
            executor,
            tx,
            query,
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            group_id=group_id,
        )
        logger.debug(f'Deleted NEXT_EPISODE edge between {source_node_uuid} and {target_node_uuid}')
