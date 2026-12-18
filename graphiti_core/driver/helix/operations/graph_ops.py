"""
Copyright 2026, Zep Software, Inc.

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

from collections import Counter
from typing import TYPE_CHECKING

from helixdb import IndexSpec, Predicate, g, read_batch, write_batch  # pyright: ignore[reportMissingImports]

from graphiti_core.driver.helix.helpers import (
    COMMUNITY_LABEL,
    ENTITY_LABEL,
    EPISODE_LABEL,
    REL_ENTITY,
    REL_EPISODIC,
    SAGA_LABEL,
    ensure_index,
    ensure_text_index,
    get_helix_client,
    get_helix_driver,
    props_to_entity_node,
    run_batch,
)
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.helpers import semaphore_gather
from graphiti_core.nodes import EntityNode, EpisodicNode

if TYPE_CHECKING:
    from graphiti_core.driver.driver import GraphDriver

_NODE_LABELS = (ENTITY_LABEL, EPISODE_LABEL, COMMUNITY_LABEL, SAGA_LABEL)


class HelixGraphMaintenanceOperations(GraphMaintenanceOperations):
    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
    ) -> None:
        driver = get_helix_driver(executor)
        if delete_existing:
            await self.delete_all_indexes(executor)

        for label in _NODE_LABELS:
            await ensure_index(
                driver,
                IndexSpec.node_unique_equality(label, 'uuid'),
                f'uniq:{label}:uuid',
            )
            await ensure_index(
                driver,
                IndexSpec.node_equality(label, 'group_id'),
                f'eq:{label}:group_id',
            )

        await ensure_text_index(driver, ENTITY_LABEL, 'name')
        await ensure_text_index(driver, ENTITY_LABEL, 'summary')
        await ensure_text_index(driver, EPISODE_LABEL, 'content')
        await ensure_text_index(driver, COMMUNITY_LABEL, 'name')
        await ensure_text_index(driver, REL_ENTITY, 'name', is_edge=True)
        await ensure_text_index(driver, REL_ENTITY, 'fact', is_edge=True)

    async def delete_all_indexes(
        self,
        executor: QueryExecutor,
    ) -> None:
        driver = get_helix_driver(executor)
        driver._ensured_indexes.clear()

    async def clear_data(
        self,
        driver: GraphDriver,
        group_ids: list[str] | None = None,
    ) -> None:
        client = get_helix_client(driver)
        wb = write_batch()
        vars_out: list[str] = []
        if group_ids is None:
            for idx, label in enumerate(_NODE_LABELS):
                v = f'd_{idx}'
                vars_out.append(v)
                wb = wb.var_as(v, g().n_with_label(label).drop())
        else:
            for l_idx, label in enumerate(_NODE_LABELS):
                for g_idx, gid in enumerate(group_ids):
                    v = f'd_{l_idx}_{g_idx}'
                    vars_out.append(v)
                    wb = wb.var_as(
                        v,
                        g().n_with_label(label).where(Predicate.eq('group_id', gid)).drop(),
                    )
        if vars_out:
            await run_batch(client, wb.returning(vars_out), query_name='clear_data')

    async def get_group_ids_by_uuid(
        self,
        executor: QueryExecutor,
        label: str,
        uuid: str,
    ) -> list[str]:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'nodes',
                g().n_with_label(label).where(Predicate.eq('uuid', uuid)).value_map(['group_id']),
            )
            .returning(['nodes'])
        )
        res = await run_batch(client, rb, query_name='get_group_ids_by_uuid')
        seen: list[str] = []
        for row in res.get('nodes') or []:
            gid = row.get('group_id')
            if isinstance(gid, str) and gid not in seen:
                seen.append(gid)
        return seen

    async def get_community_clusters(
        self,
        driver: GraphDriver,
        group_ids: list[str] | None,
        max_coroutines: int | None = None,
    ) -> list[list[EntityNode]]:
        client = get_helix_client(driver)
        if group_ids is None:
            rb = (
                read_batch()
                .var_as('nodes', g().n_with_label(ENTITY_LABEL).value_map(['group_id']))
                .returning(['nodes'])
            )
            res = await run_batch(client, rb, query_name='cluster_groups')
            group_ids = list(
                dict.fromkeys(
                    row['group_id']
                    for row in (res.get('nodes') or [])
                    if row.get('group_id') is not None
                )
            )
        group_ids = group_ids or []

        clusters: list[list[EntityNode]] = []
        for group_id in group_ids:
            projection: dict[str, list[Neighbor]] = {}
            nodes = await driver.entity_node_ops.get_by_group_ids(driver, [group_id])
            for node in nodes:
                rb = (
                    read_batch()
                    .var_as(
                        'neighbors',
                        g()
                        .n_with_label(ENTITY_LABEL)
                        .where(Predicate.eq('group_id', group_id))
                        .where(Predicate.eq('uuid', node.uuid))
                        .both(REL_ENTITY)
                        .where(Predicate.eq('group_id', group_id))
                        .value_map(['uuid']),
                    )
                    .returning(['neighbors'])
                )
                res = await run_batch(client, rb, query_name='cluster_neighbors')
                counts = Counter(
                    str(row['uuid']) for row in (res.get('neighbors') or []) if row.get('uuid')
                )
                projection[node.uuid] = [
                    Neighbor(node_uuid=uid, edge_count=cnt) for uid, cnt in counts.items()
                ]
            cluster_uuids = label_propagation(projection)
            clusters.extend(
                list(
                    await semaphore_gather(
                        *[
                            driver.entity_node_ops.get_by_uuids(driver, cluster, group_id=group_id)
                            for cluster in cluster_uuids
                        ],
                        max_coroutines=max_coroutines,
                    )
                )
            )
        return clusters

    async def remove_communities(
        self,
        executor: QueryExecutor,
        group_ids: list[str] | None = None,
    ) -> None:
        client = get_helix_client(executor)
        wb = write_batch()
        vars_out: list[str] = []
        if group_ids is None:
            vars_out.append('d')
            wb = wb.var_as('d', g().n_with_label(COMMUNITY_LABEL).drop())
        else:
            for idx, gid in enumerate(group_ids):
                v = f'd_{idx}'
                vars_out.append(v)
                wb = wb.var_as(
                    v,
                    g().n_with_label(COMMUNITY_LABEL).where(Predicate.eq('group_id', gid)).drop(),
                )
        if vars_out:
            await run_batch(client, wb.returning(vars_out), query_name='remove_communities')

    async def get_mentioned_nodes(
        self,
        driver: GraphDriver,
        episodes: list[EpisodicNode],
    ) -> list[EntityNode]:
        if not episodes:
            return []
        client = get_helix_client(driver)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, ep in enumerate(episodes):
            v = f'm_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .n_with_label(EPISODE_LABEL)
                .where(Predicate.eq('uuid', ep.uuid))
                .out(REL_EPISODIC)
                .value_map(),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name='get_mentioned_nodes')
        seen: dict[str, EntityNode] = {}
        for v in vars_out:
            for row in res.get(v) or []:
                node = props_to_entity_node(row)
                seen[node.uuid] = node
        return list(seen.values())
