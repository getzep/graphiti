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

from graphiti_core.driver.hydradb.cypher import (
    ENTITY_NODE_READ_FIELDS,
    INDEX_UNSUPPORTED,
    equality_any,
)
from graphiti_core.driver.hydradb.store import (
    community_from_record,
    delete_all_of_label,
    delete_label_by_groups,
    entity_from_record,
    execute,
    read_nodes_by_groups,
    read_nodes_by_uuids,
)
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode

logger = logging.getLogger(__name__)

_SCHEMA_NOTE_LOGGED = False
_LABELS = ('Entity', 'Episodic', 'Community', 'Saga')


def _log_schema_once() -> None:
    global _SCHEMA_NOTE_LOGGED
    if _SCHEMA_NOTE_LOGGED:
        return
    _SCHEMA_NOTE_LOGGED = True
    logger.info(INDEX_UNSUPPORTED)


class HydraDBGraphMaintenanceOperations(GraphMaintenanceOperations):
    async def clear_data(
        self,
        executor: QueryExecutor,
        group_ids: list[str] | None = None,
    ) -> None:
        if group_ids is None:
            for label in _LABELS:
                await delete_all_of_label(executor, None, label)
            return
        for label in _LABELS:
            await delete_label_by_groups(executor, None, label, group_ids)

    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
    ) -> None:
        del executor, delete_existing
        # No DDL is sent. See INDEX_UNSUPPORTED.
        _log_schema_once()

    async def delete_all_indexes(self, executor: QueryExecutor) -> None:
        del executor
        _log_schema_once()

    async def remove_communities(
        self,
        executor: QueryExecutor,
        group_ids: list[str] | None = None,
    ) -> None:
        # The base implementation uses ``WHERE c.group_id IN $group_ids``, which
        # HydraDB rejects. Delete by equality instead.
        if group_ids:
            await delete_label_by_groups(executor, None, 'Community', group_ids)
            return
        await delete_all_of_label(executor, None, 'Community')

    async def get_community_clusters(
        self,
        executor: QueryExecutor,
        group_ids: list[str] | None = None,
    ) -> list[list[EntityNode]]:
        resolved = list(group_ids) if group_ids is not None else await _distinct_group_ids(executor)
        clusters: list[list[EntityNode]] = []
        for group_id in resolved:
            records = await read_nodes_by_groups(
                executor, 'Entity', [group_id], ENTITY_NODE_READ_FIELDS
            )
            nodes = [entity_from_record(record) for record in records]
            projection: dict[str, list[Neighbor]] = {node.uuid: [] for node in nodes}
            known = set(projection)
            for node in nodes:
                neighbors = await _neighbor_counts(executor, node.uuid, group_id)
                projection[node.uuid] = [
                    neighbor for neighbor in neighbors if neighbor.node_uuid in known
                ]
            for cluster in label_propagation(projection):
                if not cluster:
                    continue
                cluster_records = await read_nodes_by_uuids(
                    executor, 'Entity', cluster, ENTITY_NODE_READ_FIELDS
                )
                clusters.append([entity_from_record(record) for record in cluster_records])
        return clusters

    async def determine_entity_community(
        self,
        executor: QueryExecutor,
        entity: EntityNode,
    ) -> None:
        # Same control flow as the Neo4j operation: return when the entity is
        # already a member, otherwise read the communities of its neighbors.
        # The read does not assign a community.
        member = await execute(
            executor,
            'MATCH (c:Community)-[:HAS_MEMBER]->(n:Entity)\n'
            'WHERE n.uuid = $uuid\n'
            'RETURN c.uuid AS uuid\n'
            'LIMIT 1',
            uuid=entity.uuid,
        )
        if member:
            return
        await execute(
            executor,
            'MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)-[:RELATES_TO]->(n:Entity)\n'
            'WHERE n.uuid = $uuid\n'
            'RETURN c.uuid AS uuid',
            uuid=entity.uuid,
        )
        await execute(
            executor,
            'MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)<-[:RELATES_TO]-(n:Entity)\n'
            'WHERE n.uuid = $uuid\n'
            'RETURN c.uuid AS uuid',
            uuid=entity.uuid,
        )

    async def get_mentioned_nodes(
        self,
        executor: QueryExecutor,
        episodes: list[EpisodicNode],
    ) -> list[EntityNode]:
        uuids = [episode.uuid for episode in episodes]
        if not uuids:
            return []
        where, params = equality_any('episode.uuid', uuids, 'episode')
        projection = ',\n    '.join(f'n.{field} AS {field}' for field in ENTITY_NODE_READ_FIELDS)
        records = await execute(
            executor,
            'MATCH (episode:Episodic)-[:MENTIONS]->(n:Entity)\n'
            f'WHERE {where}\n'
            f'RETURN DISTINCT\n    {projection}',
            **params,
        )
        unique = {record['uuid']: entity_from_record(record) for record in records}
        return list(unique.values())

    async def get_communities_by_nodes(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
    ) -> list[CommunityNode]:
        uuids = [node.uuid for node in nodes]
        if not uuids:
            return []
        where, params = equality_any('m.uuid', uuids, 'uuid')
        records = await execute(
            executor,
            'MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)\n'
            f'WHERE {where}\n'
            'RETURN DISTINCT c.uuid AS uuid, c.name AS name, c.group_id AS group_id, '
            'c.summary AS summary, c.created_at AS created_at, '
            'c.name_embedding AS name_embedding',
            **params,
        )
        unique = {record['uuid']: community_from_record(record) for record in records}
        return list(unique.values())


async def _distinct_group_ids(executor: QueryExecutor) -> list[str]:
    records = await execute(
        executor,
        'MATCH (n:Entity)\nRETURN DISTINCT n.group_id AS group_id',
    )
    return [record['group_id'] for record in records if record['group_id'] is not None]


async def _neighbor_counts(executor: QueryExecutor, uuid: str, group_id: str) -> list[Neighbor]:
    counts: dict[str, int] = {}
    queries = (
        'MATCH (n:Entity)-[:RELATES_TO]->(m:Entity)\n'
        'WHERE n.uuid = $uuid AND m.group_id = $group_id\n'
        'RETURN m.uuid AS uuid, count(*) AS edge_count',
        'MATCH (m:Entity)-[:RELATES_TO]->(n:Entity)\n'
        'WHERE n.uuid = $uuid AND m.group_id = $group_id\n'
        'RETURN m.uuid AS uuid, count(*) AS edge_count',
    )
    for query in queries:
        records = await execute(executor, query, uuid=uuid, group_id=group_id)
        for record in records:
            key = record['uuid']
            counts[key] = counts.get(key, 0) + int(record['edge_count'])
    return [Neighbor(node_uuid=key, edge_count=count) for key, count in counts.items()]
