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

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neo4j.operations.utils import execute_batched_relationship_delete
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.driver.record_parsers import entity_edge_from_record
from graphiti_core.edges import EntityEdge, entity_edge_attributes_without_endpoint_keys
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.models.edges.edge_db_queries import (
    get_entity_edge_return_query,
    get_entity_edge_save_bulk_query,
    get_entity_edge_save_query,
)

logger = logging.getLogger(__name__)


class Neo4jEntityEdgeOperations(EntityEdgeOperations):
    async def save(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        tx: Transaction | None = None,
    ) -> None:
        edge_data: dict[str, Any] = {
            'uuid': edge.uuid,
            'source_uuid': edge.source_node_uuid,
            'target_uuid': edge.target_node_uuid,
            'name': edge.name,
            'fact': edge.fact,
            'authority': edge.authority,
            'fact_embedding': edge.fact_embedding,
            'group_id': edge.group_id,
            'episodes': edge.episodes,
            'created_at': edge.created_at,
            'expired_at': edge.expired_at,
            'valid_at': edge.valid_at,
            'invalid_at': edge.invalid_at,
            'reference_time': edge.reference_time,
        }
        edge_data.update(entity_edge_attributes_without_endpoint_keys(edge))

        query = get_entity_edge_save_query(GraphProvider.NEO4J)
        if tx is not None:
            await tx.run(query, edge_data=edge_data)
        else:
            await executor.execute_query(query, edge_data=edge_data)

        logger.debug(f'Saved Edge to Graph: {edge.uuid}')

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        tx: Transaction | None = None,
    ) -> None:
        prepared: list[dict[str, Any]] = []
        for edge in edges:
            edge_data: dict[str, Any] = {
                'uuid': edge.uuid,
                'source_node_uuid': edge.source_node_uuid,
                'target_node_uuid': edge.target_node_uuid,
                'name': edge.name,
                'fact': edge.fact,
                'authority': edge.authority,
                'fact_embedding': edge.fact_embedding,
                'group_id': edge.group_id,
                'episodes': edge.episodes,
                'created_at': edge.created_at,
                'expired_at': edge.expired_at,
                'valid_at': edge.valid_at,
                'invalid_at': edge.invalid_at,
                'reference_time': edge.reference_time,
            }
            edge_data.update(entity_edge_attributes_without_endpoint_keys(edge))
            prepared.append(edge_data)

        query = get_entity_edge_save_bulk_query(GraphProvider.NEO4J)
        if tx is not None:
            await tx.run(query, entity_edges=prepared)
        else:
            await executor.execute_query(query, entity_edges=prepared)

    async def delete(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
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
        batch_size: int = 100,
    ) -> None:
        match_query = """
            MATCH ()-[r:RELATES_TO]->()
            WHERE r.group_id = $group_id
        """
        await execute_batched_relationship_delete(
            executor, tx, match_query, batch_size, group_id=group_id
        )

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
        group_id: str,
    ) -> EntityEdge:
        query = """
            MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid, group_id: $group_id}]->(m:Entity)
            RETURN
            """
        query += get_entity_edge_return_query(GraphProvider.NEO4J)
        records, _, _ = await executor.execute_query(
            query, uuid=uuid, group_id=group_id, routing_='r'
        )
        edges = [entity_edge_from_record(r) for r in records]
        edges = [edge for edge in edges if edge.group_id == group_id]
        if len(edges) == 0:
            raise EdgeNotFoundError(uuid)
        return edges[0]

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[EntityEdge]:
        if not uuids:
            return []
        query = """
            MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            RETURN
            """
        query += get_entity_edge_return_query(GraphProvider.NEO4J)
        records, _, _ = await executor.execute_query(
            query, uuids=uuids, group_id=group_id, routing_='r'
        )
        edges = [entity_edge_from_record(r) for r in records]
        edges = [edge for edge in edges if edge.group_id == group_id]
        return edges

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[EntityEdge]:
        cursor_clause = 'AND e.uuid < $uuid' if uuid_cursor else ''
        limit_clause = 'LIMIT $limit' if limit is not None else ''
        with_embeddings_clause = (
            """,
                e.fact_embedding AS fact_embedding
                """
            if with_embeddings
            else ''
        )
        query = (
            """
            MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
            WHERE e.group_id IN $group_ids
            """
            + cursor_clause
            + """
            RETURN
            """
            + get_entity_edge_return_query(GraphProvider.NEO4J)
            + with_embeddings_clause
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
            routing_='r',
        )
        return [entity_edge_from_record(r) for r in records]

    async def get_between_nodes(
        self,
        executor: QueryExecutor,
        source_node_uuid: str,
        target_node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]:
        query = """
            MATCH (n:Entity {uuid: $source_node_uuid})-[e:RELATES_TO]->(m:Entity {uuid: $target_node_uuid})
            WHERE e.group_id = $group_id
            RETURN
            """ + get_entity_edge_return_query(GraphProvider.NEO4J)
        records, _, _ = await executor.execute_query(
            query,
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            group_id=group_id,
            routing_='r',
        )
        return [entity_edge_from_record(r) for r in records]

    async def get_by_node_uuid(
        self,
        executor: QueryExecutor,
        node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]:
        query = """
            MATCH (n:Entity {uuid: $node_uuid})-[e:RELATES_TO]-(m:Entity)
            WHERE e.group_id = $group_id
            RETURN
            """ + get_entity_edge_return_query(GraphProvider.NEO4J)
        records, _, _ = await executor.execute_query(
            query, node_uuid=node_uuid, group_id=group_id, routing_='r'
        )
        return [entity_edge_from_record(r) for r in records]

    async def load_embeddings(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        group_id: str,
    ) -> None:
        query = """
            MATCH (n:Entity)-[e:RELATES_TO {uuid: $uuid, group_id: $group_id}]->(m:Entity)
            RETURN e.fact_embedding AS fact_embedding
        """
        records, _, _ = await executor.execute_query(
            query, uuid=edge.uuid, group_id=group_id, routing_='r'
        )
        if len(records) == 0:
            raise EdgeNotFoundError(edge.uuid)
        edge.fact_embedding = records[0]['fact_embedding']

    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        group_id: str,
    ) -> None:
        uuids = [e.uuid for e in edges]
        query = """
            MATCH (n:Entity)-[e:RELATES_TO]-(m:Entity)
            WHERE e.uuid IN $edge_uuids AND e.group_id = $group_id
            RETURN DISTINCT e.uuid AS uuid, e.fact_embedding AS fact_embedding
        """
        records, _, _ = await executor.execute_query(
            query, edge_uuids=uuids, group_id=group_id, routing_='r'
        )
        embedding_map = {r['uuid']: r['fact_embedding'] for r in records}
        for edge in edges:
            if edge.uuid in embedding_map:
                edge.fact_embedding = embedding_map[edge.uuid]

    async def remove_episode_from_edges(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        episode_uuid: str,
        group_id: str,
    ) -> list[str]:
        if not uuids:
            return []
        # SET and REMOVE take a write lock on each edge before its episodes are read.
        records, _, _ = await executor.execute_query(
            """
            MATCH (:Entity)-[e:RELATES_TO]->(:Entity)
            WHERE e.uuid IN $uuids AND e.group_id = $group_id
            SET e._remove_episode_lock = true
            REMOVE e._remove_episode_lock
            WITH e
            WHERE $episode_uuid IN e.episodes
            SET e.episodes = [episode IN e.episodes WHERE episode <> $episode_uuid]
            WITH e, e.uuid AS uuid
            WHERE size(e.episodes) = 0
            DELETE e
            RETURN uuid
            """,
            uuids=uuids,
            episode_uuid=episode_uuid,
            group_id=group_id,
        )
        return [record['uuid'] for record in records]
