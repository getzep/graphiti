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

import asyncio
from typing import TYPE_CHECKING, cast

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.operations.episode_node_ops import serialize_episode_metadata
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.edges import EpisodicEdge
from graphiti_core.graph_queries import get_fulltext_indices, get_range_indices
from graphiti_core.models.edges.edge_db_queries import (
    EPISODIC_EDGE_SAVE_BULK,
    get_entity_edge_save_bulk_query,
)
from graphiti_core.models.nodes.node_db_queries import (
    _falkor_entity_node_save_query,
    get_episode_node_save_bulk_query,
)

if TYPE_CHECKING:
    from graphiti_core.driver.driver import GraphDriverSession
    from graphiti_core.driver.falkordb_driver import FalkorDriver


class FalkorGraphMaintenanceOperations(GraphMaintenanceOperations):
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
        by_node: dict[str, list[dict]] = {node['uuid']: [] for node in nodes}
        remaining = []
        for edge in episodic_edges:
            record = edge.model_dump()
            if edge.target_node_uuid in by_node:
                by_node[edge.target_node_uuid].append(record)
            else:
                remaining.append(record)
        for node in nodes:
            query, params = _falkor_entity_node_save_query(node, with_mentions=True)
            await tx.run(query, **params, mentions=by_node[node['uuid']])
        await tx.run(EPISODIC_EDGE_SAVE_BULK, episodic_edges=remaining)
        await tx.run(get_entity_edge_save_bulk_query(driver.provider), entity_edges=edges)

    async def clear_data(
        self,
        driver: GraphDriver,
        group_ids: list[str] | None = None,
    ) -> None:
        if group_ids is None:
            await super().clear_data(driver, None)
            return

        falkor_driver = cast('FalkorDriver', driver)
        await super().clear_data(driver, group_ids)

        existing_graphs = await falkor_driver.client.list_graphs()
        for group_id in dict.fromkeys(group_ids):
            if group_id == falkor_driver.database or group_id not in existing_graphs:
                continue

            group_driver = cast('FalkorDriver', falkor_driver.clone(database=group_id))
            if group_driver._init_task is not None:
                await group_driver._init_task
            await super().clear_data(group_driver, group_ids)

    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
    ) -> None:
        if delete_existing:
            await self.delete_all_indexes(executor)

        range_indices = get_range_indices(GraphProvider.FALKORDB)
        fulltext_indices = get_fulltext_indices(GraphProvider.FALKORDB)
        index_queries = range_indices + fulltext_indices

        # FalkorDB executes indices sequentially (catches "already indexed" in execute_query)
        # Keep range indexes first; FalkorDB 6.x range lookups fail if fulltext indexes cover a property first.
        for query in index_queries:
            await executor.execute_query(query)

    async def delete_all_indexes(
        self,
        executor: QueryExecutor,
    ) -> None:
        result = await executor.execute_query('CALL db.indexes()')
        if not result:
            return

        records, _, _ = result
        drop_tasks = []

        for record in records:
            label = record['label']
            entity_type = record['entitytype']

            for field_name, index_type in record['types'].items():
                if 'RANGE' in index_type:
                    drop_tasks.append(
                        executor.execute_query(f'DROP INDEX ON :{label}({field_name})')
                    )
                elif 'FULLTEXT' in index_type:
                    if entity_type == 'NODE':
                        drop_tasks.append(
                            executor.execute_query(
                                f'DROP FULLTEXT INDEX FOR (n:{label}) ON (n.{field_name})'
                            )
                        )
                    elif entity_type == 'RELATIONSHIP':
                        drop_tasks.append(
                            executor.execute_query(
                                f'DROP FULLTEXT INDEX FOR ()-[e:{label}]-() ON (e.{field_name})'
                            )
                        )

        if drop_tasks:
            await asyncio.gather(*drop_tasks)
