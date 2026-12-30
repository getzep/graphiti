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

import math
from typing import TYPE_CHECKING, Any, LiteralString

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.edges import EntityEdge, get_entity_edge_from_record
from graphiti_core.graph_queries import (
    get_nodes_query,
    get_relationships_query,
    get_vector_cosine_func_query,
    get_vector_valid_filter_query,
)
from graphiti_core.models.edges.edge_db_queries import get_entity_edge_return_query
from graphiti_core.models.nodes.node_db_queries import (
    COMMUNITY_NODE_RETURN,
    EPISODIC_NODE_RETURN,
    get_entity_node_return_query,
)
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodicNode,
    get_community_node_from_record,
    get_entity_node_from_record,
    get_episodic_node_from_record,
)
from graphiti_core.search.search_filters import (
    SearchFilters,
    edge_search_filter_query_constructor,
    node_search_filter_query_constructor,
)
from graphiti_core.search.search_utils_helpers import (
    DEFAULT_MIN_SCORE,
    RELEVANT_SCHEMA_LIMIT,
    calculate_cosine_similarity,
    fulltext_query,
)

if TYPE_CHECKING:
    from graphiti_core.driver.driver import GraphDriver


def _parse_neptune_embedding(raw_embedding: Any, expected_dim: int) -> list[float] | None:
    """Parse a Neptune comma-separated embedding string, skipping null/malformed/non-finite/mismatched vectors."""
    if not raw_embedding or not isinstance(raw_embedding, str):
        return None
    try:
        vec = [float(x) for x in raw_embedding.split(',')]
    except ValueError:
        return None
    if len(vec) != expected_dim or not all(math.isfinite(x) for x in vec):
        return None
    return vec


def _is_valid_search_vector(search_vector: list[float]) -> bool:
    return bool(search_vector) and all(math.isfinite(x) for x in search_vector)


class SearchOperations:
    async def node_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityNode]:
        fuzzy_query = fulltext_query(query, group_ids, driver)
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

        yield_query = 'YIELD node AS n, score'
        if driver.provider == GraphProvider.NEPTUNE:
            res = driver.run_aoss_query('node_name_and_summary', query, limit=limit)  # pyright: ignore reportAttributeAccessIssue
            if res['hits']['total']['value'] > 0:
                input_ids = []
                for r in res['hits']['hits']:
                    input_ids.append({'id': r['_source']['uuid'], 'score': r['_score']})

                # Match the edge ides and return the values
                query = (
                    """
                                UNWIND $ids as i
                                MATCH (n:Entity)
                                WHERE n.uuid=i.id
                                """
                    + (' AND ' + ' AND '.join(filter_queries) if filter_queries else '')
                    + """
                                RETURN
                                """
                    + get_entity_node_return_query(driver.provider)
                    + """
                ORDER BY i.score DESC
                LIMIT $limit
                            """
                )
                records, _, _ = await driver.execute_query(
                    query,
                    ids=input_ids,
                    limit=limit,
                    routing_='r',
                    **filter_params,
                )
            else:
                return []
        else:
            query = (
                get_nodes_query('node_name_and_summary', '$query', provider=driver.provider)
                + yield_query
                + filter_query
                + """
            WITH n, score
            ORDER BY score DESC
            LIMIT $limit
            RETURN
            """
                + get_entity_node_return_query(driver.provider)
            )

            records, _, _ = await driver.execute_query(
                query,
                query=fuzzy_query,
                limit=limit,
                routing_='r',
                **filter_params,
            )

        nodes = [get_entity_node_from_record(record) for record in records]

        return nodes

    async def node_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[EntityNode]:
        if not _is_valid_search_vector(search_vector):
            return []

        filter_queries, filter_params = node_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('n.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        search_vector_var = '$search_vector'

        if driver.provider == GraphProvider.NEPTUNE:
            filter_query = ''
            if filter_queries:
                filter_query = ' WHERE ' + (' AND '.join(filter_queries))
            query = (
                """
                                                                                                                                    MATCH (n:Entity)
                                                                                                                                    """
                + filter_query
                + """
            RETURN DISTINCT id(n) as id, n.name_embedding as embedding
            """
            )
            resp, _, _ = await driver.execute_query(
                query,
                params=filter_params,
                limit=limit,
                routing_='r',
            )

            if len(resp) > 0:
                # Calculate Cosine similarity then return the node ids
                input_ids = []
                for r in resp:
                    vec = _parse_neptune_embedding(r['embedding'], len(search_vector))
                    if vec is not None:
                        score = calculate_cosine_similarity(search_vector, vec)
                        if score > min_score:
                            input_ids.append({'id': r['id'], 'score': score})

                if not input_ids:
                    return []

                # Match the edge ides and return the values
                query = (
                    """
                                                                                                                                                                UNWIND $ids as i
                                                                                                                                                                MATCH (n:Entity)
                                                                                                                                                                WHERE id(n)=i.id
                                                                                                                                                                RETURN\x20
                                                                                                                                                                """
                    + get_entity_node_return_query(driver.provider)
                    + """
                    ORDER BY i.score DESC
                    LIMIT $limit
                """
                )
                records, _, _ = await driver.execute_query(
                    query,
                    ids=input_ids,
                    limit=limit,
                    routing_='r',
                    **filter_params,
                )
            else:
                return []
        else:
            vector_filter = get_vector_valid_filter_query(
                'n.name_embedding', search_vector_var, driver.provider
            )
            if vector_filter:
                filter_queries.append(vector_filter)
            filter_query = ''
            if filter_queries:
                filter_query = ' WHERE ' + (' AND '.join(filter_queries))
            query = (
                """
                                                                                                                                    MATCH (n:Entity)
                                                                                                                                    """
                + filter_query
                + """
            WITH n, """
                + get_vector_cosine_func_query(
                    'n.name_embedding', search_vector_var, driver.provider
                )
                + """ AS score
            WHERE score > $min_score
            RETURN
            """
                + get_entity_node_return_query(driver.provider)
                + """
            ORDER BY score DESC
            LIMIT $limit
            """
            )

            records, _, _ = await driver.execute_query(
                query,
                search_vector=search_vector,
                limit=limit,
                min_score=min_score,
                routing_='r',
                **filter_params,
            )

        nodes = [get_entity_node_from_record(record) for record in records]

        return nodes

    async def node_bfs_search(
        self,
        driver: GraphDriver,
        bfs_origin_node_uuids: list[str] | None,
        search_filter: SearchFilters,
        bfs_max_depth: int,
        group_ids: list[str] | None = None,
        limit: int = RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityNode]:
        if bfs_origin_node_uuids is None or len(bfs_origin_node_uuids) == 0 or bfs_max_depth < 1:
            return []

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

        match_query = (
            f"""
        UNWIND $bfs_origin_node_uuids AS origin_uuid
        MATCH (origin {{uuid: origin_uuid}})-[e:RELATES_TO|MENTIONS*1..{bfs_max_depth}]->(n:Entity)
        WHERE origin:Entity OR origin.Episode
        AND n.group_id = origin.group_id
        """
            if driver.provider == GraphProvider.NEPTUNE
            else f"""
        UNWIND $bfs_origin_node_uuids AS origin_uuid
        MATCH (origin {{uuid: origin_uuid}})-[:RELATES_TO|MENTIONS*1..{bfs_max_depth}]->(n:Entity)
        WHERE n.group_id = origin.group_id
        """
        )

        records, _, _ = await driver.execute_query(
            match_query
            + filter_query
            + """
        WITH DISTINCT n
        RETURN
        """
            + get_entity_node_return_query(driver.provider)
            + """
        LIMIT $limit
        """,
            bfs_origin_node_uuids=bfs_origin_node_uuids,
            limit=limit,
            routing_='r',
            **filter_params,
        )

        nodes = [get_entity_node_from_record(record) for record in records]

        return nodes

    async def edge_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityEdge]:
        fuzzy_query = fulltext_query(query, group_ids, driver)

        if fuzzy_query == '':
            return []

        match_query = """
    YIELD relationship AS rel, score
    MATCH (n:Entity)-[e:RELATES_TO {uuid: rel.uuid}]->(m:Entity)
    """
        if driver.provider == GraphProvider.FALKORDB:
            # FalkorDB plans the MATCH above as a full :Entity label scan for EVERY row the
            # fulltext index yields, so the cost is O(hits x entities). The relationship the
            # index already returned knows its own endpoints, so read them directly. The label
            # predicate keeps the result set identical to the pattern's.
            match_query = """
        YIELD relationship AS rel, score
        WITH rel AS e, score, startNode(rel) AS n, endNode(rel) AS m
        WHERE n:Entity AND m:Entity
        WITH e, score, n, m
        """
        filter_queries, filter_params = edge_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('e.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        filter_query = ''
        if filter_queries:
            filter_query = ' WHERE ' + (' AND '.join(filter_queries))

        if driver.provider == GraphProvider.NEPTUNE:
            res = driver.run_aoss_query('edge_name_and_fact', query)  # pyright: ignore reportAttributeAccessIssue
            if res['hits']['total']['value'] > 0:
                input_ids = []
                for r in res['hits']['hits']:
                    input_ids.append({'id': r['_source']['uuid'], 'score': r['_score']})

                # Match the edge ids and return the values
                query = (
                    """
                UNWIND $ids as i
                MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
                WHERE e.uuid = i.id
                """
                    + (' AND ' + ' AND '.join(filter_queries) if filter_queries else '')
                    + """
                WITH e, i.score AS score, n, m
                RETURN
                """
                    + get_entity_edge_return_query(GraphProvider.NEPTUNE)
                    + """
                ORDER BY score DESC LIMIT $limit
                """
                )

                records, _, _ = await driver.execute_query(
                    query,
                    ids=input_ids,
                    limit=limit,
                    routing_='r',
                    **filter_params,
                )
            else:
                return []
        else:
            query = (
                get_relationships_query('edge_name_and_fact', provider=driver.provider)
                + match_query
                + filter_query
                + """
            WITH e, score, n, m
            RETURN
            """
                + get_entity_edge_return_query(driver.provider)
                + """
            ORDER BY score DESC
            LIMIT $limit
            """
            )

            records, _, _ = await driver.execute_query(
                query,
                query=fuzzy_query,
                limit=limit,
                routing_='r',
                **filter_params,
            )

        edges = [get_entity_edge_from_record(record) for record in records]

        return edges

    async def edge_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = RELEVANT_SCHEMA_LIMIT,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> list[EntityEdge]:
        if not _is_valid_search_vector(search_vector):
            return []

        match_query = """
        MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
    """
        filter_queries, filter_params = edge_search_filter_query_constructor(
            search_filter,
        )

        if group_ids is not None:
            filter_queries.append('e.group_id IN $group_ids')
            filter_params['group_ids'] = group_ids

        search_vector_var = '$search_vector'

        if driver.provider == GraphProvider.NEPTUNE:
            filter_query = ''
            if filter_queries:
                filter_query = ' WHERE ' + (' AND '.join(filter_queries))
            query = (
                """
                            MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
                            """
                + filter_query
                + """
            RETURN DISTINCT id(e) as id, e.fact_embedding as embedding
            """
            )
            resp, _, _ = await driver.execute_query(
                query,
                limit=limit,
                routing_='r',
                **filter_params,
            )

            if len(resp) > 0:
                # Calculate Cosine similarity then return the edge ids
                input_ids = []
                for r in resp:
                    vec = _parse_neptune_embedding(r['embedding'], len(search_vector))
                    if vec is not None:
                        score = calculate_cosine_similarity(search_vector, vec)
                        if score > min_score:
                            input_ids.append({'id': r['id'], 'score': score})

                if not input_ids:
                    return []

                # Match the edge ides and return the values
                query = """
                UNWIND $ids as i
                MATCH ()-[r]->()
                WHERE id(r) = i.id
                RETURN
                    r.uuid AS uuid,
                    r.group_id AS group_id,
                    startNode(r).uuid AS source_node_uuid,
                    endNode(r).uuid AS target_node_uuid,
                    r.created_at AS created_at,
                    r.name AS name,
                    r.fact AS fact,
                    split(r.episodes, ",") AS episodes,
                    r.expired_at AS expired_at,
                    r.valid_at AS valid_at,
                    r.invalid_at AS invalid_at,
                    properties(r) AS attributes
                ORDER BY i.score DESC
                LIMIT $limit
                    """
                records, _, _ = await driver.execute_query(
                    query,
                    ids=input_ids,
                    limit=limit,
                    routing_='r',
                    **filter_params,
                )
            else:
                return []
        else:
            vector_filter = get_vector_valid_filter_query(
                'e.fact_embedding', search_vector_var, driver.provider
            )
            if vector_filter:
                filter_queries.append(vector_filter)
            filter_query = ''
            if filter_queries:
                filter_query = ' WHERE ' + (' AND '.join(filter_queries))
            query = (
                match_query
                + filter_query
                + """
            WITH DISTINCT e, n, m, """
                + get_vector_cosine_func_query(
                    'e.fact_embedding', search_vector_var, driver.provider
                )
                + """ AS score
            WHERE score > $min_score
            RETURN
            """
                + get_entity_edge_return_query(driver.provider)
                + """
            ORDER BY score DESC
            LIMIT $limit
            """
            )

            records, _, _ = await driver.execute_query(
                query,
                search_vector=search_vector,
                limit=limit,
                min_score=min_score,
                routing_='r',
                **filter_params,
            )

        edges = [get_entity_edge_from_record(record) for record in records]

        return edges

    async def edge_bfs_search(
        self,
        driver: GraphDriver,
        bfs_origin_node_uuids: list[str] | None,
        bfs_max_depth: int,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = RELEVANT_SCHEMA_LIMIT,
    ) -> list[EntityEdge]:
        if bfs_origin_node_uuids is None or len(bfs_origin_node_uuids) == 0:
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

        if driver.provider == GraphProvider.NEPTUNE:
            query = (
                f"""
            UNWIND $bfs_origin_node_uuids AS origin_uuid
            MATCH path = (origin {{uuid: origin_uuid}})-[:RELATES_TO|MENTIONS *1..{bfs_max_depth}]->(n:Entity)
            WHERE origin:Entity OR origin:Episodic
            UNWIND relationships(path) AS rel
            MATCH (n:Entity)-[e:RELATES_TO {{uuid: rel.uuid}}]-(m:Entity)
            """
                + filter_query
                + """
            RETURN DISTINCT
            """
                + get_entity_edge_return_query(GraphProvider.NEPTUNE)
                + """
            LIMIT $limit
            """
            )
        else:
            query = (
                f"""
            UNWIND $bfs_origin_node_uuids AS origin_uuid
            MATCH path = (origin {{uuid: origin_uuid}})-[:RELATES_TO|MENTIONS*1..{bfs_max_depth}]->(:Entity)
            UNWIND relationships(path) AS rel
            WITH rel AS e, startNode(rel) AS n, endNode(rel) AS m
            WHERE type(e) = 'RELATES_TO'
            WITH e, n, m
            """
                + filter_query
                + """
            RETURN DISTINCT
            """
                + get_entity_edge_return_query(driver.provider)
                + """
            LIMIT $limit
            """
            )

        records, _, _ = await driver.execute_query(
            query,
            bfs_origin_node_uuids=bfs_origin_node_uuids,
            limit=limit,
            routing_='r',
            **filter_params,
        )

        edges = [get_entity_edge_from_record(record) for record in records]

        return edges

    async def episode_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[EpisodicNode]:
        fuzzy_query = fulltext_query(query, group_ids, driver)
        if fuzzy_query == '':
            return []

        filter_params: dict[str, Any] = {}
        group_filter_query: LiteralString = ''
        if group_ids is not None:
            group_filter_query += '\nAND e.group_id IN $group_ids'
            filter_params['group_ids'] = group_ids

        if driver.provider == GraphProvider.NEPTUNE:
            res = driver.run_aoss_query('episode_content', query, limit=limit)  # pyright: ignore reportAttributeAccessIssue
            if res['hits']['total']['value'] > 0:
                input_ids = []
                for r in res['hits']['hits']:
                    input_ids.append({'id': r['_source']['uuid'], 'score': r['_score']})

                # Match the edge ides and return the values
                query = (
                    """
                UNWIND $ids as i
                MATCH (e:Episodic)
                WHERE e.uuid=i.id
                """
                    + group_filter_query
                    + """
            RETURN
                    e.content AS content,
                    e.created_at AS created_at,
                    e.valid_at AS valid_at,
                    e.uuid AS uuid,
                    e.name AS name,
                    e.group_id AS group_id,
                    e.source_description AS source_description,
                    e.source AS source,
                    e.entity_edges AS entity_edges
                ORDER BY i.score DESC
                LIMIT $limit
                """
                )
                records, _, _ = await driver.execute_query(
                    query,
                    ids=input_ids,
                    limit=limit,
                    routing_='r',
                    **filter_params,
                )
            else:
                return []
        else:
            query = (
                get_nodes_query('episode_content', '$query', provider=driver.provider)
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
                query, query=fuzzy_query, limit=limit, routing_='r', **filter_params
            )

        episodes = [get_episodic_node_from_record(record) for record in records]

        return episodes

    async def community_fulltext_search(
        self,
        driver: GraphDriver,
        query: str,
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
    ) -> list[CommunityNode]:
        fuzzy_query = fulltext_query(query, group_ids, driver)
        if fuzzy_query == '':
            return []

        filter_params: dict[str, Any] = {}
        group_filter_query: LiteralString = ''
        if group_ids is not None:
            group_filter_query = 'WHERE c.group_id IN $group_ids'
            filter_params['group_ids'] = group_ids

        yield_query = 'YIELD node AS c, score'

        if driver.provider == GraphProvider.NEPTUNE:
            res = driver.run_aoss_query('community_name', query, limit=limit)  # pyright: ignore reportAttributeAccessIssue
            if res['hits']['total']['value'] > 0:
                # Calculate Cosine similarity then return the edge ids
                input_ids = []
                for r in res['hits']['hits']:
                    input_ids.append({'id': r['_source']['uuid'], 'score': r['_score']})

                # Match the edge ides and return the values
                query = (
                    """
                UNWIND $ids as i
                MATCH (comm:Community)
                WHERE comm.uuid=i.id
                """
                    + ('\nAND comm.group_id IN $group_ids' if group_ids is not None else '')
                    + """
                RETURN
                    comm.uuid AS uuid,
                    comm.group_id AS group_id,
                    comm.name AS name,
                    comm.created_at AS created_at,
                    comm.summary AS summary,
                    [x IN split(comm.name_embedding, ",") | toFloat(x)]AS name_embedding
                ORDER BY i.score DESC
                LIMIT $limit
                """
                )
                records, _, _ = await driver.execute_query(
                    query,
                    ids=input_ids,
                    limit=limit,
                    routing_='r',
                    **filter_params,
                )
            else:
                return []
        else:
            query = (
                get_nodes_query('community_name', '$query', provider=driver.provider)
                + yield_query
                + """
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
                query, query=fuzzy_query, limit=limit, routing_='r', **filter_params
            )

        communities = [get_community_node_from_record(record) for record in records]

        return communities

    async def community_similarity_search(
        self,
        driver: GraphDriver,
        search_vector: list[float],
        group_ids: list[str] | None = None,
        limit=RELEVANT_SCHEMA_LIMIT,
        min_score=DEFAULT_MIN_SCORE,
    ) -> list[CommunityNode]:
        if not _is_valid_search_vector(search_vector):
            return []

        query_params: dict[str, Any] = {}

        group_filter_query: LiteralString = ''
        if group_ids is not None:
            group_filter_query += ' WHERE c.group_id IN $group_ids'
            query_params['group_ids'] = group_ids

        if driver.provider == GraphProvider.NEPTUNE:
            query = (
                """
                                                                                                                                    MATCH (n:Community)
                                                                                                                                    """
                + group_filter_query
                + """
            RETURN DISTINCT id(n) as id, n.name_embedding as embedding
            """
            )
            resp, _, _ = await driver.execute_query(
                query,
                limit=limit,
                routing_='r',
                **query_params,
            )

            if len(resp) > 0:
                # Calculate Cosine similarity then return the community ids
                input_ids = []
                for r in resp:
                    vec = _parse_neptune_embedding(r['embedding'], len(search_vector))
                    if vec is not None:
                        score = calculate_cosine_similarity(search_vector, vec)
                        if score > min_score:
                            input_ids.append({'id': r['id'], 'score': score})

                if not input_ids:
                    return []

                # Match the edge ides and return the values
                query = """
                    UNWIND $ids as i
                    MATCH (comm:Community)
                    WHERE id(comm)=i.id
                    RETURN
                        comm.uuid As uuid,
                        comm.group_id AS group_id,
                        comm.name AS name,
                        comm.created_at AS created_at,
                        comm.summary AS summary,
                        comm.name_embedding AS name_embedding
                    ORDER BY i.score DESC
                    LIMIT $limit
                """
                records, _, _ = await driver.execute_query(
                    query,
                    ids=input_ids,
                    limit=limit,
                    routing_='r',
                    **query_params,
                )
            else:
                return []
        else:
            search_vector_var = '$search_vector'
            filter_queries: list[str] = []
            if group_ids is not None:
                filter_queries.append('c.group_id IN $group_ids')
            vector_filter = get_vector_valid_filter_query(
                'c.name_embedding', search_vector_var, driver.provider
            )
            if vector_filter:
                filter_queries.append(vector_filter)
            filter_query = ''
            if filter_queries:
                filter_query = ' WHERE ' + (' AND '.join(filter_queries))

            query = (
                """
                                                                                                                                    MATCH (c:Community)
                                                                                                                                    """
                + filter_query
                + """
            WITH c,
            """
                + get_vector_cosine_func_query(
                    'c.name_embedding', search_vector_var, driver.provider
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
                query,
                search_vector=search_vector,
                limit=limit,
                min_score=min_score,
                routing_='r',
                **query_params,
            )

        communities = [get_community_node_from_record(record) for record in records]

        return communities

    async def get_embeddings_for_nodes(
        self,
        driver: GraphDriver,
        nodes: list[EntityNode],
    ) -> dict[str, list[float]]:
        if driver.provider == GraphProvider.NEPTUNE:
            query = """
            MATCH (n:Entity)
            WHERE n.uuid IN $node_uuids
            RETURN DISTINCT
                n.uuid AS uuid,
                split(n.name_embedding, ",") AS name_embedding
            """
        else:
            query = """
            MATCH (n:Entity)
            WHERE n.uuid IN $node_uuids
            RETURN DISTINCT
                n.uuid AS uuid,
                n.name_embedding AS name_embedding
            """
        results, _, _ = await driver.execute_query(
            query,
            node_uuids=[node.uuid for node in nodes],
            routing_='r',
        )

        embeddings_dict: dict[str, list[float]] = {}
        for result in results:
            uuid: str = result.get('uuid')
            embedding: list[float] = result.get('name_embedding')
            if uuid is not None and embedding is not None:
                embeddings_dict[uuid] = embedding

        return embeddings_dict

    async def get_embeddings_for_edges(
        self,
        driver: GraphDriver,
        edges: list[EntityEdge],
    ) -> dict[str, list[float]]:
        if driver.provider == GraphProvider.NEPTUNE:
            query = """
            MATCH (n:Entity)-[e:RELATES_TO]-(m:Entity)
            WHERE e.uuid IN $edge_uuids
            RETURN DISTINCT
                e.uuid AS uuid,
                split(e.fact_embedding, ",") AS fact_embedding
            """
        else:
            query = """
                MATCH (n:Entity)-[e:RELATES_TO]-(m:Entity)
            WHERE e.uuid IN $edge_uuids
            RETURN DISTINCT
                e.uuid AS uuid,
                e.fact_embedding AS fact_embedding
            """
        results, _, _ = await driver.execute_query(
            query,
            edge_uuids=[edge.uuid for edge in edges],
            routing_='r',
        )

        embeddings_dict: dict[str, list[float]] = {}
        for result in results:
            uuid: str = result.get('uuid')
            embedding: list[float] = result.get('fact_embedding')
            if uuid is not None and embedding is not None:
                embeddings_dict[uuid] = embedding

        return embeddings_dict

    async def get_node_distance_records(
        self,
        driver: GraphDriver,
        node_uuids: list[str],
        center_node_uuid: str,
    ) -> list[dict[str, Any]]:
        query = """
    UNWIND $node_uuids AS node_uuid
    MATCH (center:Entity {uuid: $center_uuid})-[:RELATES_TO]-(n:Entity {uuid: node_uuid})
    RETURN 1 AS score, node_uuid AS uuid
    """
        results, _, _ = await driver.execute_query(
            query,
            node_uuids=node_uuids,
            center_uuid=center_node_uuid,
            routing_='r',
        )
        return results

    async def get_episode_mention_counts(
        self,
        driver: GraphDriver,
        node_uuids: list[str],
    ) -> list[dict[str, Any]]:
        results, _, _ = await driver.execute_query(
            """
        UNWIND $node_uuids AS node_uuid
        MATCH (episode:Episodic)-[r:MENTIONS]->(n:Entity {uuid: node_uuid})
        RETURN count(*) AS score, n.uuid AS uuid
        """,
            node_uuids=node_uuids,
            routing_='r',
        )
        return results

    async def get_embeddings_for_communities(
        self,
        driver: GraphDriver,
        communities: list[CommunityNode],
    ) -> dict[str, list[float]]:
        if driver.provider == GraphProvider.NEPTUNE:
            query = """
        MATCH (c:Community)
        WHERE c.uuid IN $community_uuids
        RETURN DISTINCT
            c.uuid AS uuid,
            split(c.name_embedding, ",") AS name_embedding
        """
        else:
            query = """
        MATCH (c:Community)
        WHERE c.uuid IN $community_uuids
        RETURN DISTINCT
            c.uuid AS uuid,
            c.name_embedding AS name_embedding
        """
        results, _, _ = await driver.execute_query(
            query,
            community_uuids=[community.uuid for community in communities],
            routing_='r',
        )

        embeddings_dict: dict[str, list[float]] = {}
        for result in results:
            uuid: str = result.get('uuid')
            embedding: list[float] = result.get('name_embedding')
            if uuid is not None and embedding is not None:
                embeddings_dict[uuid] = embedding

        return embeddings_dict
