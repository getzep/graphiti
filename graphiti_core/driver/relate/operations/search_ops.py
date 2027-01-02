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
import math
from typing import Any

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.driver.record_parsers import (
    community_node_from_record,
    entity_edge_from_record,
    entity_node_from_record,
    episodic_node_from_record,
)
from graphiti_core.driver.relate.translation import RELATE_MAX_BFS_DEPTH
from graphiti_core.edges import EntityEdge
from graphiti_core.graph_queries import (
    get_nodes_query,
    get_relationships_query,
    get_vector_cosine_func_query,
    get_vector_valid_filter_query,
)
from graphiti_core.helpers import lucene_sanitize, validate_group_ids
from graphiti_core.models.edges.edge_db_queries import get_entity_edge_return_query
from graphiti_core.models.nodes.node_db_queries import (
    COMMUNITY_NODE_RETURN,
    EPISODIC_NODE_RETURN,
    get_entity_node_return_query,
)
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.search.search_filters import (
    SearchFilters,
    edge_search_filter_query_constructor,
    node_search_filter_query_constructor,
)

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 128


def _build_relate_fulltext_query(
    query: str,
    group_ids: list[str] | None = None,
    max_query_length: int = MAX_QUERY_LENGTH,
) -> str:
    validate_group_ids(group_ids)

    group_ids_filter_list = [f'group_id:"{g}"' for g in group_ids] if group_ids is not None else []
    group_ids_filter = ''
    for item in group_ids_filter_list:
        group_ids_filter += item if not group_ids_filter else f' OR {item}'

    group_ids_filter += ' AND ' if group_ids_filter else ''

    lucene_query = lucene_sanitize(query)
    if len(lucene_query.split(' ')) + len(group_ids or '') >= max_query_length:
        return ''

    return group_ids_filter + '(' + lucene_query + ')'


class RelateSearchOperations(SearchOperations):
    async def get_embeddings_for_nodes(
        self,
        driver: Any,
        nodes: list[EntityNode],
    ) -> dict[str, list[float]]:
        nodes_by_group: dict[str, list[Any]] = {}
        for node in nodes:
            nodes_by_group.setdefault(node.group_id, []).append(node)
        for group_id, group_nodes in nodes_by_group.items():
            await driver.entity_node_ops.load_embeddings_bulk(driver, group_nodes, group_id)
        return {node.uuid: node.name_embedding for node in nodes if node.name_embedding}

    async def get_embeddings_for_edges(
        self,
        driver: Any,
        edges: list[EntityEdge],
    ) -> dict[str, list[float]]:
        edges_by_group: dict[str, list[Any]] = {}
        for edge in edges:
            edges_by_group.setdefault(edge.group_id, []).append(edge)
        for group_id, group_edges in edges_by_group.items():
            await driver.entity_edge_ops.load_embeddings_bulk(driver, group_edges, group_id)
        return {edge.uuid: edge.fact_embedding for edge in edges if edge.fact_embedding}

    # --- Node search ---

    async def node_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityNode]:
        fuzzy_query = _build_relate_fulltext_query(query, group_ids)
        if fuzzy_query == '':
            return []

        filter_queries, filter_params = node_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('n.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        filter_query = ''
        if filter_queries:
            filter_query = ' WHERE ' + (' AND '.join(filter_queries))

        cypher = (
            get_nodes_query('node_name_and_summary', '$query', provider=GraphProvider.RELATE)
            + 'YIELD node AS n, score'
            + filter_query
            + """
            WITH n, score
            ORDER BY score DESC
            LIMIT $limit
            RETURN
            """
            + get_entity_node_return_query(GraphProvider.RELATE)
        )

        records, _, _ = await driver.execute_query(
            cypher,
            query=fuzzy_query,
            limit=limit,
            **filter_params,
        )

        return [entity_node_from_record(r) for r in records]

    async def node_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[EntityNode]:
        if not search_vector or not all(math.isfinite(x) for x in search_vector):
            return []

        filter_queries, filter_params = node_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('n.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        vector_filter = get_vector_valid_filter_query(
            'n.name_embedding', '$search_vector', GraphProvider.RELATE
        )
        if vector_filter:
            filter_queries.append(vector_filter)
        filter_query = ''
        if filter_queries:
            filter_query = ' WHERE ' + (' AND '.join(filter_queries))

        cypher = (
            'MATCH (n:Entity)'
            + filter_query
            + """
            WITH n, """
            + get_vector_cosine_func_query(
                'n.name_embedding', '$search_vector', GraphProvider.RELATE
            )
            + """ AS score
            WHERE score > $min_score
            RETURN
            """
            + get_entity_node_return_query(GraphProvider.RELATE)
            + """
            ORDER BY score DESC
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher,
            search_vector=search_vector,
            limit=limit,
            min_score=min_score,
            **filter_params,
        )

        return [entity_node_from_record(r) for r in records]

    async def node_bfs_search(
        self,
        driver: GraphDriver,
        bfs_origin_node_uuids: list[str] | None,
        search_filter: SearchFilters,
        bfs_max_depth: int,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityNode]:
        if not bfs_origin_node_uuids:
            return []
        if bfs_max_depth < 1:
            return []

        clamped_depth = min(bfs_max_depth, RELATE_MAX_BFS_DEPTH)
        filter_queries, filter_params = node_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('n.group_id IN $group_ids')
            filter_queries.append('origin.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        filter_query = ''
        if filter_queries:
            filter_query = ' AND ' + (' AND '.join(filter_queries))

        cypher = (
            f"""
            UNWIND $bfs_origin_node_uuids AS origin_uuid
            MATCH (origin {{uuid: origin_uuid}})-[:RELATES_TO|MENTIONS*1..{clamped_depth}]->(n:Entity)
            WHERE n.group_id = origin.group_id
            """
            + filter_query
            + """
            WITH DISTINCT n
            RETURN
            """
            + get_entity_node_return_query(GraphProvider.RELATE)
            + """
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher,
            bfs_origin_node_uuids=bfs_origin_node_uuids,
            limit=limit,
            **filter_params,
        )

        return [entity_node_from_record(r) for r in records]

    # --- Edge search ---

    async def edge_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityEdge]:
        fuzzy_query = _build_relate_fulltext_query(query, group_ids)
        if fuzzy_query == '':
            return []

        filter_queries, filter_params = edge_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('e.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        filter_query = ''
        if filter_queries:
            filter_query = ' WHERE ' + (' AND '.join(filter_queries))

        cypher = (
            get_relationships_query('edge_name_and_fact', provider=GraphProvider.RELATE)
            + """
            YIELD relationship AS rel, score
            MATCH (n:Entity)-[e:RELATES_TO {uuid: rel.uuid}]->(m:Entity)
            """
            + filter_query
            + """
            WITH e, score, n, m
            RETURN
            """
            + get_entity_edge_return_query(GraphProvider.RELATE)
            + """
            ORDER BY score DESC
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher,
            query=fuzzy_query,
            limit=limit,
            **filter_params,
        )

        return [entity_edge_from_record(r) for r in records]

    async def edge_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[EntityEdge]:
        if not search_vector or not all(math.isfinite(x) for x in search_vector):
            return []

        filter_queries, filter_params = edge_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('e.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        vector_filter = get_vector_valid_filter_query(
            'e.fact_embedding', '$search_vector', GraphProvider.RELATE
        )
        if vector_filter:
            filter_queries.append(vector_filter)
        filter_query = ''
        if filter_queries:
            filter_query = ' WHERE ' + (' AND '.join(filter_queries))

        cypher = (
            'MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)'
            + filter_query
            + """
            WITH DISTINCT e, n, m, """
            + get_vector_cosine_func_query(
                'e.fact_embedding', '$search_vector', GraphProvider.RELATE
            )
            + """ AS score
            WHERE score > $min_score
            RETURN
            """
            + get_entity_edge_return_query(GraphProvider.RELATE)
            + """
            ORDER BY score DESC
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher,
            search_vector=search_vector,
            limit=limit,
            min_score=min_score,
            **filter_params,
        )

        return [entity_edge_from_record(r) for r in records]

    async def edge_bfs_search(
        self,
        driver: GraphDriver,
        bfs_origin_node_uuids: list[str] | None,
        bfs_max_depth: int,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityEdge]:
        if not bfs_origin_node_uuids:
            return []
        if bfs_max_depth < 1:
            return []

        clamped_depth = min(bfs_max_depth, RELATE_MAX_BFS_DEPTH)
        filter_queries, filter_params = edge_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('e.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        filter_query = ''
        if filter_queries:
            filter_query = ' WHERE ' + (' AND '.join(filter_queries))

        cypher = (
            f"""
            UNWIND $bfs_origin_node_uuids AS origin_uuid
            MATCH path = (origin {{uuid: origin_uuid}})-[:RELATES_TO|MENTIONS*1..{clamped_depth}]->(:Entity)
            UNWIND relationships(path) AS rel
            WITH rel AS e, startNode(rel) AS n, endNode(rel) AS m
            WHERE type(e) = 'RELATES_TO'
            WITH e, n, m
            """
            + filter_query
            + """
            RETURN DISTINCT
            """
            + get_entity_edge_return_query(GraphProvider.RELATE)
            + """
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher,
            bfs_origin_node_uuids=bfs_origin_node_uuids,
            limit=limit,
            **filter_params,
        )

        return [entity_edge_from_record(r) for r in records]

    # --- Episode search ---

    async def episode_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EpisodicNode]:
        fuzzy_query = _build_relate_fulltext_query(query, group_ids)
        if fuzzy_query == '':
            return []

        filter_params: dict[str, Any] = {}
        group_filter_query = ''
        if group_ids is not None:
            group_filter_query += '\nAND e.group_id IN $group_ids'
            filter_params['group_ids'] = group_ids

        cypher = (
            get_nodes_query('episode_content', '$query', provider=GraphProvider.RELATE)
            + """
            YIELD node AS episode, score
            MATCH (e:Episodic)
            WHERE e.uuid = episode.uuid
            """
            + group_filter_query
            + """
            RETURN
            """
            + EPISODIC_NODE_RETURN
            + """
            ORDER BY score DESC
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher, query=fuzzy_query, limit=limit, **filter_params
        )

        return [episodic_node_from_record(r) for r in records]

    # --- Community search ---

    async def community_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[CommunityNode]:
        fuzzy_query = _build_relate_fulltext_query(query, group_ids)
        if fuzzy_query == '':
            return []

        filter_params: dict[str, Any] = {}
        group_filter_query = ''
        if group_ids is not None:
            group_filter_query = 'WHERE c.group_id IN $group_ids'
            filter_params['group_ids'] = group_ids

        cypher = (
            get_nodes_query('community_name', '$query', provider=GraphProvider.RELATE)
            + """
            YIELD node AS c, score
            WITH c, score
            """
            + group_filter_query
            + """
            RETURN
            """
            + COMMUNITY_NODE_RETURN
            + """
            ORDER BY score DESC
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher, query=fuzzy_query, limit=limit, **filter_params
        )

        return [community_node_from_record(r) for r in records]

    async def community_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[CommunityNode]:
        if not search_vector or not all(math.isfinite(x) for x in search_vector):
            return []

        query_params: dict[str, Any] = {}
        filter_queries: list[str] = []
        if group_ids is not None:
            filter_queries.append('c.group_id IN $group_ids')
            query_params['group_ids'] = group_ids

        vector_filter = get_vector_valid_filter_query(
            'c.name_embedding', '$search_vector', GraphProvider.RELATE
        )
        if vector_filter:
            filter_queries.append(vector_filter)
        filter_query = ''
        if filter_queries:
            filter_query = ' WHERE ' + (' AND '.join(filter_queries))

        cypher = (
            'MATCH (c:Community)'
            + filter_query
            + """
            WITH c,
            """
            + get_vector_cosine_func_query(
                'c.name_embedding', '$search_vector', GraphProvider.RELATE
            )
            + """ AS score
            WHERE score > $min_score
            RETURN
            """
            + COMMUNITY_NODE_RETURN
            + """
            ORDER BY score DESC
            LIMIT $limit
            """
        )

        records, _, _ = await driver.execute_query(
            cypher,
            search_vector=search_vector,
            limit=limit,
            min_score=min_score,
            **query_params,
        )

        return [community_node_from_record(r) for r in records]
