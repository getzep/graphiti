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

from collections import defaultdict
from datetime import datetime
from typing import TYPE_CHECKING, LiteralString

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.episode_node_ops import serialize_episode_metadata
from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.edges import EpisodicEdge
from graphiti_core.helpers import semaphore_gather
from graphiti_core.models.edges.edge_db_queries import (
    get_entity_edge_save_bulk_query,
    get_entity_edge_update_bulk_query,
    get_episodic_edge_save_bulk_query,
)
from graphiti_core.models.nodes.node_db_queries import (
    COMMUNITY_NODE_RETURN,
    EPISODIC_NODE_RETURN,
    EPISODIC_NODE_RETURN_NEPTUNE,
    get_entity_node_return_query,
    get_entity_node_save_bulk_query,
    get_entity_node_update_bulk_query,
    get_episode_node_save_bulk_query,
)
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    get_community_node_from_record,
    get_entity_node_from_record,
    get_episodic_node_from_record,
)

if TYPE_CHECKING:
    from graphiti_core.driver.driver import GraphDriver, GraphDriverSession


class GraphMaintenanceOperations:
    async def clear_data(
        self,
        driver: GraphDriver,
        group_ids: list[str] | None = None,
    ) -> None:
        async with driver.session() as session:

            async def delete_all(tx):
                await tx.run('MATCH (n) DETACH DELETE n')

            async def delete_group_ids(tx):
                labels = ['Entity', 'Episodic', 'Community', 'Saga']

                for label in labels:
                    await tx.run(
                        f"""
                        MATCH (n:{label})
                        WHERE n.group_id IN $group_ids
                        DETACH DELETE n
                        """,
                        group_ids=group_ids,
                    )

            if group_ids is None:
                await session.execute_write(delete_all)
            else:
                await session.execute_write(delete_group_ids)

    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
    ) -> None:
        raise NotImplementedError

    async def delete_all_indexes(
        self,
        executor: QueryExecutor,
    ) -> None:
        raise NotImplementedError

    async def get_community_clusters(
        self,
        driver: GraphDriver,
        group_ids: list[str] | None,
        max_coroutines: int | None = None,
    ) -> list[list[EntityNode]]:
        from graphiti_core.driver.operation_utils import require_entity_node_ops

        community_clusters: list[list[EntityNode]] = []

        if group_ids is None:
            group_id_values, _, _ = await driver.execute_query(
                """
                MATCH (n:Entity)
                WHERE n.group_id IS NOT NULL
                RETURN
                    collect(DISTINCT n.group_id) AS group_ids
                """
            )

            group_ids = group_id_values[0]['group_ids'] if group_id_values else []

        group_ids = group_ids or []

        for group_id in group_ids:
            projection: dict[str, list[Neighbor]] = {}
            nodes = await require_entity_node_ops(driver).get_by_group_ids(driver, [group_id])
            for node in nodes:
                match_query = """
                    MATCH (n:Entity {group_id: $group_id, uuid: $uuid})-[e:RELATES_TO]-(m: Entity {group_id: $group_id})
                """
                records, _, _ = await driver.execute_query(
                    match_query
                    + """
                    WITH count(e) AS count, m.uuid AS uuid
                    RETURN
                        uuid,
                        count
                    """,
                    uuid=node.uuid,
                    group_id=group_id,
                )

                projection[node.uuid] = [
                    Neighbor(node_uuid=record['uuid'], edge_count=record['count'])
                    for record in records
                ]

            cluster_uuids = label_propagation(projection)

            community_clusters.extend(
                list(
                    await semaphore_gather(
                        *[
                            require_entity_node_ops(driver).get_by_uuids(
                                driver, cluster, group_id=group_id
                            )
                            for cluster in cluster_uuids
                        ],
                        max_coroutines=max_coroutines,
                    )
                )
            )

        return community_clusters

    async def remove_communities(
        self,
        executor: QueryExecutor,
        group_ids: list[str] | None = None,
    ) -> None:
        """Delete communities, optionally restricted to the provided groups."""
        if group_ids:
            await executor.execute_query(
                """
                MATCH (c:Community)
                WHERE c.group_id IN $group_ids
                DETACH DELETE c
                """,
                group_ids=group_ids,
            )
        else:
            await executor.execute_query(
                """
                MATCH (c:Community)
                DETACH DELETE c
                """
            )

    async def determine_entity_community(
        self,
        driver: GraphDriver,
        entity: EntityNode,
    ) -> tuple[CommunityNode | None, bool]:
        records, _, _ = await driver.execute_query(
            """
            MATCH (c:Community)-[:HAS_MEMBER]->(n:Entity {uuid: $entity_uuid})
            RETURN
            """
            + COMMUNITY_NODE_RETURN,
            entity_uuid=entity.uuid,
        )

        if len(records) > 0:
            return get_community_node_from_record(records[0]), False

        match_query = """
            MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)-[:RELATES_TO]-(n:Entity {uuid: $entity_uuid})
        """
        records, _, _ = await driver.execute_query(
            match_query
            + """
            RETURN
            """
            + COMMUNITY_NODE_RETURN,
            entity_uuid=entity.uuid,
        )

        communities: list[CommunityNode] = [
            get_community_node_from_record(record) for record in records
        ]

        community_map: dict[str, int] = defaultdict(int)
        for community in communities:
            community_map[community.uuid] += 1

        community_uuid = None
        max_count = 0
        for uuid, count in community_map.items():
            if count > max_count:
                community_uuid = uuid
                max_count = count

        if max_count == 0:
            return None, False

        for community in communities:
            if community.uuid == community_uuid:
                return community, True

        return None, False

    async def get_mentioned_nodes(
        self,
        driver: GraphDriver,
        episodes: list[EpisodicNode],
    ) -> list[EntityNode]:
        episode_uuids = [episode.uuid for episode in episodes]

        records, _, _ = await driver.execute_query(
            """
            MATCH (episode:Episodic)-[:MENTIONS]->(n:Entity)
            WHERE episode.uuid IN $uuids
            RETURN DISTINCT
            """
            + get_entity_node_return_query(driver.provider),
            uuids=episode_uuids,
            routing_='r',
        )

        nodes = [get_entity_node_from_record(record, driver.provider) for record in records]

        return nodes

    async def get_communities_by_nodes(
        self,
        driver: GraphDriver,
        nodes: list[EntityNode],
    ) -> list[CommunityNode]:
        node_uuids = [node.uuid for node in nodes]

        records, _, _ = await driver.execute_query(
            """
            MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)
            WHERE m.uuid IN $uuids
            RETURN DISTINCT
            """
            + COMMUNITY_NODE_RETURN,
            uuids=node_uuids,
            routing_='r',
        )

        communities = [get_community_node_from_record(record) for record in records]

        return communities

    async def retrieve_episodes(
        self,
        driver: GraphDriver,
        reference_time: datetime,
        last_n: int = 3,
        group_ids: list[str] | None = None,
        source: EpisodeType | None = None,
        saga: str | None = None,
    ) -> list[EpisodicNode]:
        if saga is not None:
            group_id = group_ids[0] if group_ids else None
            source_filter = 'AND e.source = $source' if source is not None else ''

            records, _, _ = await driver.execute_query(
                f"""
                MATCH (s:Saga {{name: $saga_name, group_id: $group_id}})-[:HAS_EPISODE]->(e:Episodic)
                WHERE e.valid_at <= $reference_time
                {source_filter}
                RETURN
                """
                + (
                    EPISODIC_NODE_RETURN_NEPTUNE
                    if driver.provider == GraphProvider.NEPTUNE
                    else EPISODIC_NODE_RETURN
                )
                + """
                ORDER BY e.valid_at DESC, e.created_at DESC
                LIMIT $num_episodes
                """,
                saga_name=saga,
                group_id=group_id,
                reference_time=reference_time,
                source=source.name if source else None,
                num_episodes=last_n,
            )

            episodes = [get_episodic_node_from_record(record) for record in records]
            return list(reversed(episodes))  # Return in chronological order

        query_params: dict = {}
        query_filter = ''
        if group_ids and len(group_ids) > 0:
            query_filter += '\nAND e.group_id IN $group_ids'
            query_params['group_ids'] = group_ids

        if source is not None:
            query_filter += '\nAND e.source = $source'
            query_params['source'] = source.name

        query: LiteralString = (
            """
                                    MATCH (e:Episodic)
                                    WHERE e.valid_at <= $reference_time
                                    """
            + query_filter
            + """
            RETURN
            """
            + (
                EPISODIC_NODE_RETURN_NEPTUNE
                if driver.provider == GraphProvider.NEPTUNE
                else EPISODIC_NODE_RETURN
            )
            + """
            ORDER BY e.valid_at DESC, e.created_at DESC
            LIMIT $num_episodes
            """
        )
        result, _, _ = await driver.execute_query(
            query,
            reference_time=reference_time,
            num_episodes=last_n,
            **query_params,
        )

        episodes = [get_episodic_node_from_record(record) for record in result]
        return list(reversed(episodes))  # Return in chronological order

    async def add_nodes_and_edges_bulk(
        self,
        driver: GraphDriver,
        tx: GraphDriverSession,
        episodes: list[dict],
        episodic_edges: list[EpisodicEdge],
        nodes: list[dict],
        edges: list[dict],
    ) -> None:
        for episode in episodes:
            episode['episode_metadata'] = serialize_episode_metadata(
                episode.get('episode_metadata')
            )
        await tx.run(get_episode_node_save_bulk_query(driver.provider), episodes=episodes)
        await tx.run(
            get_entity_node_save_bulk_query(driver.provider, nodes),
            nodes=nodes,
        )
        await tx.run(
            get_episodic_edge_save_bulk_query(driver.provider),
            episodic_edges=[edge.model_dump() for edge in episodic_edges],
        )
        await tx.run(
            get_entity_edge_save_bulk_query(driver.provider),
            entity_edges=edges,
        )

    async def update_entity_nodes_bulk(
        self,
        driver: GraphDriver,
        tx: GraphDriverSession,
        nodes: list[dict],
    ) -> None:
        query = get_entity_node_update_bulk_query(driver.provider, nodes)
        await tx.run(query, nodes=nodes)

    async def update_entity_edges_bulk(
        self,
        driver: GraphDriver,
        tx: GraphDriverSession,
        edges: list[dict],
    ) -> None:
        query = get_entity_edge_update_bulk_query(driver.provider)
        await tx.run(query, entity_edges=edges)


DEFAULT_GRAPH_OPERATIONS = GraphMaintenanceOperations()
