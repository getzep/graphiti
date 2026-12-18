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

from collections import deque
from typing import TYPE_CHECKING, Any

from helixdb import Predicate, g, read_batch  # pyright: ignore[reportMissingImports]

from graphiti_core.driver.helix.helpers import (
    COMMUNITY_LABEL,
    ENTITY_LABEL,
    EPISODE_LABEL,
    REL_ENTITY,
    REL_EPISODIC,
    ensure_vector_index,
    get_helix_client,
    matches_edge_filters,
    matches_node_filters,
    props_to_community_node,
    props_to_entity_edge,
    props_to_entity_node,
    props_to_episode_node,
    run_batch,
    to_float_list,
)
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils_helpers import (
    DEFAULT_MIN_SCORE,
    RELEVANT_SCHEMA_LIMIT,
    calculate_cosine_similarity,
)

_MAX_SEARCH_DEPTH = 3

if TYPE_CHECKING:
    from graphiti_core.driver.driver import GraphDriver


class HelixSearchOperations(SearchOperations):
    async def _resolve_group_ids(
        self, driver: GraphDriver, label: str, group_ids: list[str] | None, *, is_edge: bool = False
    ) -> list[str]:
        if group_ids is not None:
            return list(dict.fromkeys(group_ids))
        client = get_helix_client(driver)
        trav = g().e_with_label(label).edge_properties() if is_edge else g().n_with_label(label).value_map(['group_id'])
        rb = read_batch().var_as('rows', trav).returning(['rows'])
        res = await run_batch(client, rb, query_name=f'all_groups_{label}')
        seen: list[str] = []
        for row in res.get('rows') or []:
            gid = row.get('group_id')
            if isinstance(gid, str) and gid not in seen:
                seen.append(gid)
        return seen

    async def node_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityNode]:
        if not query.strip():
            return []
        target_groups = await self._resolve_group_ids(driver, ENTITY_LABEL, group_ids)
        if not target_groups:
            return []
        client = get_helix_client(driver)
        results: list[EntityNode] = []
        seen_uuids: set[str] = set()
        k = max(limit * 4, 20)
        for gid in target_groups:
            for prop in ('name', 'summary'):
                rb = (
                    read_batch()
                    .var_as(
                        'hits',
                        g()
                        .text_search_nodes(ENTITY_LABEL, prop, query, k, tenant_value=gid)
                        .value_map(),
                    )
                    .returning(['hits'])
                )
                try:
                    res = await run_batch(client, rb, query_name=f'ft_node_{prop}')
                except Exception:
                    continue
                for row in res.get('hits') or []:
                    node = props_to_entity_node(row)
                    if node.uuid in seen_uuids:
                        continue
                    if matches_node_filters(node, search_filter):
                        seen_uuids.add(node.uuid)
                        results.append(node)
                        if len(results) >= limit:
                            return results
        return results[:limit]

    async def node_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[EntityNode]:
        if not search_vector:
            return []
        target_groups = await self._resolve_group_ids(driver, ENTITY_LABEL, group_ids)
        if not target_groups:
            return []
        await ensure_vector_index(driver, ENTITY_LABEL, 'name_embedding', len(search_vector))
        client = get_helix_client(driver)
        k = max(limit * 4, 20)
        scored: list[tuple[float, EntityNode]] = []
        seen_uuids: set[str] = set()
        for gid in target_groups:
            rb = (
                read_batch()
                .var_as(
                    'hits',
                    g()
                    .vector_search_nodes(
                        ENTITY_LABEL, 'name_embedding', search_vector, k, tenant_value=gid
                    )
                    .value_map(),
                )
                .returning(['hits'])
            )
            res = await run_batch(client, rb, query_name='vec_node')
            for row in res.get('hits') or []:
                node = props_to_entity_node(row, with_embeddings=True)
                if node.uuid in seen_uuids or not matches_node_filters(node, search_filter):
                    continue
                emb = node.name_embedding
                if not emb:
                    continue
                score = calculate_cosine_similarity(search_vector, emb)
                if score > min_score:
                    seen_uuids.add(node.uuid)
                    node.name_embedding = None
                    scored.append((score, node))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [node for _, node in scored[:limit]]

    async def node_bfs_search(
        self,
        driver: GraphDriver,
        origin_node_uuids: list[str],
        search_filter: SearchFilters,
        max_depth: int,
        group_ids: list[str] | None = None,
        limit: int = RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityNode]:
        if not origin_node_uuids or max_depth < 1:
            return []
        depth_limit = min(max_depth, _MAX_SEARCH_DEPTH)
        target_groups = await self._resolve_group_ids(driver, ENTITY_LABEL, group_ids)
        if not target_groups:
            return []
        client = get_helix_client(driver)
        visited: set[str] = set(origin_node_uuids)
        queue: deque[tuple[str, int]] = deque((uid, 0) for uid in origin_node_uuids)
        found: list[EntityNode] = []

        while queue and len(found) < limit:
            current_uuid, depth = queue.popleft()
            if depth >= depth_limit:
                continue
            rb = read_batch()
            vars_out: list[str] = []
            for idx, gid in enumerate(target_groups):
                v = f'n_{idx}'
                vars_out.append(v)
                rb = rb.var_as(
                    v,
                    g()
                    .n_with_label(ENTITY_LABEL)
                    .where(Predicate.eq('uuid', current_uuid))
                    .where(Predicate.eq('group_id', gid))
                    .both(REL_ENTITY)
                    .where(Predicate.eq('group_id', gid))
                    .value_map(),
                )
            res = await run_batch(client, rb.returning(vars_out), query_name='bfs_node')
            for v in vars_out:
                for row in res.get(v) or []:
                    node = props_to_entity_node(row)
                    if node.uuid in visited:
                        continue
                    visited.add(node.uuid)
                    queue.append((node.uuid, depth + 1))
                    if matches_node_filters(node, search_filter):
                        found.append(node)
                        if len(found) >= limit:
                            return found
        return found[:limit]

    async def edge_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityEdge]:
        if not query.strip():
            return []
        target_groups = await self._resolve_group_ids(driver, REL_ENTITY, group_ids, is_edge=True)
        if not target_groups:
            return []
        client = get_helix_client(driver)
        results: list[EntityEdge] = []
        seen_uuids: set[str] = set()
        k = max(limit * 4, 20)
        for gid in target_groups:
            for prop in ('fact', 'name'):
                rb = (
                    read_batch()
                    .var_as(
                        'hits',
                        g()
                        .text_search_edges(REL_ENTITY, prop, query, k, tenant_value=gid)
                        .edge_properties(),
                    )
                    .returning(['hits'])
                )
                try:
                    res = await run_batch(client, rb, query_name=f'ft_edge_{prop}')
                except Exception:
                    continue
                for row in res.get('hits') or []:
                    edge = props_to_entity_edge(row)
                    if edge.uuid in seen_uuids:
                        continue
                    if matches_edge_filters(edge, search_filter):
                        seen_uuids.add(edge.uuid)
                        results.append(edge)
                        if len(results) >= limit:
                            return results
        return results[:limit]

    async def edge_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        source_node_uuid: str | None,
        target_node_uuid: str | None,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = RELEVANT_SCHEMA_LIMIT,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[EntityEdge]:
        if not search_vector:
            return []
        target_groups = await self._resolve_group_ids(driver, REL_ENTITY, group_ids, is_edge=True)
        if not target_groups:
            return []
        await ensure_vector_index(
            driver, REL_ENTITY, 'fact_embedding', len(search_vector), is_edge=True
        )
        client = get_helix_client(driver)
        k = max(limit * 4, 20)
        scored: list[tuple[float, EntityEdge]] = []
        seen_uuids: set[str] = set()
        for gid in target_groups:
            rb = (
                read_batch()
                .var_as(
                    'hits',
                    g()
                    .vector_search_edges(
                        REL_ENTITY, 'fact_embedding', search_vector, k, tenant_value=gid
                    )
                    .edge_properties(),
                )
                .returning(['hits'])
            )
            res = await run_batch(client, rb, query_name='vec_edge')
            for row in res.get('hits') or []:
                edge = props_to_entity_edge(row, with_embeddings=True)
                if edge.uuid in seen_uuids:
                    continue
                if source_node_uuid is not None and edge.source_node_uuid != source_node_uuid:
                    continue
                if target_node_uuid is not None and edge.target_node_uuid != target_node_uuid:
                    continue
                if not matches_edge_filters(edge, search_filter):
                    continue
                emb = edge.fact_embedding
                if not emb:
                    continue
                score = calculate_cosine_similarity(search_vector, emb)
                if score > min_score:
                    seen_uuids.add(edge.uuid)
                    edge.fact_embedding = None
                    scored.append((score, edge))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [edge for _, edge in scored[:limit]]

    async def edge_bfs_search(
        self,
        driver: GraphDriver,
        origin_node_uuids: list[str],
        max_depth: int,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityEdge]:
        if not origin_node_uuids or max_depth < 1:
            return []
        depth_limit = min(max_depth, _MAX_SEARCH_DEPTH)
        target_groups = await self._resolve_group_ids(driver, ENTITY_LABEL, group_ids)
        if not target_groups:
            return []
        client = get_helix_client(driver)
        visited_nodes: set[str] = set(origin_node_uuids)
        seen_edges: set[str] = set()
        queue: deque[tuple[str, int]] = deque((uid, 0) for uid in origin_node_uuids)
        found: list[EntityEdge] = []

        while queue and len(found) < limit:
            current_uuid, depth = queue.popleft()
            if depth >= depth_limit:
                continue
            rb = read_batch()
            vars_out: list[str] = []
            for idx, gid in enumerate(target_groups):
                v = f'e_{idx}'
                vars_out.append(v)
                rb = rb.var_as(
                    v,
                    g()
                    .n_with_label(ENTITY_LABEL)
                    .where(Predicate.eq('uuid', current_uuid))
                    .where(Predicate.eq('group_id', gid))
                    .both_e(REL_ENTITY)
                    .where(Predicate.eq('group_id', gid))
                    .edge_properties(),
                )
            res = await run_batch(client, rb.returning(vars_out), query_name='bfs_edge')
            for v in vars_out:
                for row in res.get(v) or []:
                    edge = props_to_entity_edge(row)
                    if edge.uuid not in seen_edges:
                        seen_edges.add(edge.uuid)
                        if matches_edge_filters(edge, search_filter):
                            found.append(edge)
                            if len(found) >= limit:
                                return found
                    for neighbor_uuid in (edge.source_node_uuid, edge.target_node_uuid):
                        if neighbor_uuid not in visited_nodes:
                            visited_nodes.add(neighbor_uuid)
                            queue.append((neighbor_uuid, depth + 1))
        return found[:limit]

    async def episode_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        search_filter: SearchFilters,  # noqa: ARG002
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[EpisodicNode]:
        if not query.strip():
            return []
        target_groups = await self._resolve_group_ids(driver, EPISODE_LABEL, group_ids)
        if not target_groups:
            return []
        client = get_helix_client(driver)
        results: list[EpisodicNode] = []
        seen_uuids: set[str] = set()
        k = max(limit * 2, 20)
        for gid in target_groups:
            rb = (
                read_batch()
                .var_as(
                    'hits',
                    g()
                    .text_search_nodes(EPISODE_LABEL, 'content', query, k, tenant_value=gid)
                    .value_map(),
                )
                .returning(['hits'])
            )
            try:
                res = await run_batch(client, rb, query_name='ft_episode')
            except Exception:
                continue
            for row in res.get('hits') or []:
                ep = props_to_episode_node(row)
                if ep.uuid not in seen_uuids:
                    seen_uuids.add(ep.uuid)
                    results.append(ep)
                    if len(results) >= limit:
                        return results
        return results[:limit]

    async def community_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[CommunityNode]:
        if not query.strip():
            return []
        target_groups = await self._resolve_group_ids(driver, COMMUNITY_LABEL, group_ids)
        if not target_groups:
            return []
        client = get_helix_client(driver)
        results: list[CommunityNode] = []
        seen_uuids: set[str] = set()
        k = max(limit * 2, 20)
        for gid in target_groups:
            rb = (
                read_batch()
                .var_as(
                    'hits',
                    g()
                    .text_search_nodes(COMMUNITY_LABEL, 'name', query, k, tenant_value=gid)
                    .value_map(),
                )
                .returning(['hits'])
            )
            try:
                res = await run_batch(client, rb, query_name='ft_comm')
            except Exception:
                continue
            for row in res.get('hits') or []:
                comm = props_to_community_node(row)
                if comm.uuid not in seen_uuids:
                    seen_uuids.add(comm.uuid)
                    results.append(comm)
                    if len(results) >= limit:
                        return results
        return results[:limit]

    async def community_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
        min_score=DEFAULT_MIN_SCORE,
    ) -> list[CommunityNode]:
        if not search_vector:
            return []
        target_groups = await self._resolve_group_ids(driver, COMMUNITY_LABEL, group_ids)
        if not target_groups:
            return []
        await ensure_vector_index(driver, COMMUNITY_LABEL, 'name_embedding', len(search_vector))
        client = get_helix_client(driver)
        k = max(limit * 2, 20)
        scored: list[tuple[float, CommunityNode]] = []
        seen_uuids: set[str] = set()
        for gid in target_groups:
            rb = (
                read_batch()
                .var_as(
                    'hits',
                    g()
                    .vector_search_nodes(
                        COMMUNITY_LABEL, 'name_embedding', search_vector, k, tenant_value=gid
                    )
                    .value_map(),
                )
                .returning(['hits'])
            )
            res = await run_batch(client, rb, query_name='vec_comm')
            for row in res.get('hits') or []:
                comm = props_to_community_node(row, with_embeddings=True)
                if comm.uuid in seen_uuids or not comm.name_embedding:
                    continue
                score = calculate_cosine_similarity(search_vector, comm.name_embedding)
                if score > min_score:
                    seen_uuids.add(comm.uuid)
                    comm.name_embedding = None
                    scored.append((score, comm))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [comm for _, comm in scored[:limit]]

    async def get_embeddings_for_nodes(
        self,
        driver: GraphDriver,
        nodes: list[EntityNode],
    ) -> dict[str, list[float]]:
        if not nodes:
            return {}
        client = get_helix_client(driver)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, node in enumerate(nodes):
            v = f'n_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', node.uuid))
                .value_map(['uuid', 'name_embedding']),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name='embs_nodes')
        out: dict[str, list[float]] = {}
        for v in vars_out:
            for row in res.get(v) or []:
                emb = to_float_list(row.get('name_embedding'))
                if emb is not None:
                    out[str(row['uuid'])] = emb
        return out

    async def get_embeddings_for_edges(
        self,
        driver: GraphDriver,
        edges: list[EntityEdge],
    ) -> dict[str, list[float]]:
        if not edges:
            return {}
        client = get_helix_client(driver)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, edge in enumerate(edges):
            v = f'e_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .e_with_label(REL_ENTITY)
                .where(Predicate.eq('uuid', edge.uuid))
                .edge_properties(),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name='embs_edges')
        out: dict[str, list[float]] = {}
        for v in vars_out:
            for row in res.get(v) or []:
                emb = to_float_list(row.get('fact_embedding'))
                if emb is not None:
                    out[str(row['uuid'])] = emb
        return out

    async def get_node_distance_records(
        self,
        driver: GraphDriver,
        node_uuids: list[str],
        center_node_uuid: str,
    ) -> list[dict[str, Any]]:
        if not node_uuids:
            return []
        client = get_helix_client(driver)
        rb = (
            read_batch()
            .var_as(
                'neighbors',
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', center_node_uuid))
                .both(REL_ENTITY)
                .value_map(['uuid']),
            )
            .returning(['neighbors'])
        )
        res = await run_batch(client, rb, query_name='node_distances')
        neighbor_uuids = {str(r['uuid']) for r in (res.get('neighbors') or [])}
        return [{'score': 1, 'uuid': uid} for uid in node_uuids if uid in neighbor_uuids]

    async def get_episode_mention_counts(
        self,
        driver: GraphDriver,
        node_uuids: list[str],
    ) -> list[dict[str, Any]]:
        if not node_uuids:
            return []
        client = get_helix_client(driver)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, uid in enumerate(node_uuids):
            v = f'm_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', uid))
                .in_(REL_EPISODIC)
                .value_map(['uuid']),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name='mention_counts')
        records: list[dict[str, Any]] = []
        for idx, uid in enumerate(node_uuids):
            count = len(res.get(f'm_{idx}') or [])
            if count > 0:
                records.append({'score': count, 'uuid': uid})
        return records

    async def get_embeddings_for_communities(
        self,
        driver: GraphDriver,
        communities: list[CommunityNode],
    ) -> dict[str, list[float]]:
        if not communities:
            return {}
        client = get_helix_client(driver)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, comm in enumerate(communities):
            v = f'c_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .n_with_label(COMMUNITY_LABEL)
                .where(Predicate.eq('uuid', comm.uuid))
                .value_map(['uuid', 'name_embedding']),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name='embs_comms')
        out: dict[str, list[float]] = {}
        for v in vars_out:
            for row in res.get(v) or []:
                emb = to_float_list(row.get('name_embedding'))
                if emb is not None:
                    out[str(row['uuid'])] = emb
        return out
