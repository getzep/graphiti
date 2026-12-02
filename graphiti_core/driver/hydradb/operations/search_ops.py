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
# Search operations that stay inside HydraDB's OpenCypher subset.
#
# Fulltext and vector search raise ``HydraDBCapabilityError``. Breadth-first
# search walks one directed hop at a time: a variable-length pattern revisits
# nodes through cycles, and ``RETURN`` cannot project a path binding.

from datetime import datetime
from typing import Any

from graphiti_core.driver.hydradb.cypher import (
    ENTITY_EDGE_READ_FIELDS,
    ENTITY_NODE_READ_FIELDS,
    FULLTEXT_UNSUPPORTED,
    NULL_PREDICATE_UNSUPPORTED,
    VECTOR_UNSUPPORTED,
    HydraDBCapabilityError,
    equality_any,
    identifier,
)
from graphiti_core.driver.hydradb.store import (
    entity_edge_from_record,
    entity_from_record,
    execute,
    read_nodes_by_uuids,
)
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters
from graphiti_core.utils.datetime_utils import ensure_utc

_NODE_PROJECTION = ',\n    '.join(
    f'n.{identifier(field)} AS {field}' for field in ENTITY_NODE_READ_FIELDS
)
_EDGE_PROJECTION = ',\n    '.join(
    f'e.{identifier(field)} AS {field}' for field in ENTITY_EDGE_READ_FIELDS
)


def _compare(left: Any, operator: ComparisonOperator, right: Any) -> bool:
    if operator in (ComparisonOperator.is_null, ComparisonOperator.is_not_null):
        raise HydraDBCapabilityError(NULL_PREDICATE_UNSUPPORTED)
    if isinstance(left, datetime):
        left = ensure_utc(left)
    if isinstance(right, datetime):
        right = ensure_utc(right)
    if left is None or right is None:
        return False
    if operator == ComparisonOperator.equals:
        return left == right
    if operator == ComparisonOperator.not_equals:
        return left != right
    if operator == ComparisonOperator.greater_than:
        return left > right
    if operator == ComparisonOperator.less_than:
        return left < right
    if operator == ComparisonOperator.greater_than_equal:
        return left >= right
    if operator == ComparisonOperator.less_than_equal:
        return left <= right
    return False


def _date_groups_match(value: datetime | None, groups: list[list[DateFilter]] | None) -> bool:
    if not groups:
        return True
    for or_list in groups:
        if or_list and all(
            _compare(value, item.comparison_operator, item.date) for item in or_list
        ):
            return True
    return False


def _node_matches(
    node: EntityNode,
    search_filter: SearchFilters,
    group_ids: list[str] | None,
    origin_group_id: str | None,
) -> bool:
    if origin_group_id is not None and node.group_id != origin_group_id:
        return False
    if group_ids is not None and node.group_id not in group_ids:
        return False
    if search_filter.node_labels:
        wanted = set(search_filter.node_labels)
        if not wanted.intersection(node.labels):
            return False
    for prop in search_filter.property_filters or []:
        current = node.attributes.get(prop.property_name, getattr(node, prop.property_name, None))
        if not _compare(current, prop.comparison_operator, prop.property_value):
            return False
    return True


def _edge_matches(
    edge: EntityEdge,
    search_filter: SearchFilters,
    group_ids: list[str] | None,
) -> bool:
    if group_ids is not None and edge.group_id not in group_ids:
        return False
    if search_filter.edge_types is not None and edge.name not in search_filter.edge_types:
        return False
    if search_filter.edge_uuids is not None and edge.uuid not in search_filter.edge_uuids:
        return False
    if (
        search_filter.edge_source_node_uuids is not None
        and edge.source_node_uuid not in search_filter.edge_source_node_uuids
    ):
        return False
    if (
        search_filter.edge_target_node_uuids is not None
        and edge.target_node_uuid not in search_filter.edge_target_node_uuids
    ):
        return False
    if not _date_groups_match(edge.valid_at, search_filter.valid_at):
        return False
    if not _date_groups_match(edge.invalid_at, search_filter.invalid_at):
        return False
    if not _date_groups_match(edge.created_at, search_filter.created_at):
        return False
    if not _date_groups_match(edge.expired_at, search_filter.expired_at):
        return False
    for prop in search_filter.property_filters or []:
        current = edge.attributes.get(prop.property_name, getattr(edge, prop.property_name, None))
        if not _compare(current, prop.comparison_operator, prop.property_value):
            return False
    return True


class HydraDBSearchOperations(SearchOperations):
    async def node_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityNode]:
        del executor, query, search_filter, group_ids, limit
        raise HydraDBCapabilityError(FULLTEXT_UNSUPPORTED)

    async def node_similarity_search(
        self,
        executor: QueryExecutor,
        search_vector: list[float],
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[EntityNode]:
        del executor, search_vector, search_filter, group_ids, limit, min_score
        raise HydraDBCapabilityError(VECTOR_UNSUPPORTED)

    async def edge_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityEdge]:
        del executor, query, search_filter, group_ids, limit
        raise HydraDBCapabilityError(FULLTEXT_UNSUPPORTED)

    async def edge_similarity_search(
        self,
        executor: QueryExecutor,
        search_vector: list[float],
        source_node_uuid: str | None,
        target_node_uuid: str | None,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[EntityEdge]:
        del (
            executor,
            search_vector,
            source_node_uuid,
            target_node_uuid,
            search_filter,
            group_ids,
            limit,
            min_score,
        )
        raise HydraDBCapabilityError(VECTOR_UNSUPPORTED)

    async def episode_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EpisodicNode]:
        del executor, query, search_filter, group_ids, limit
        raise HydraDBCapabilityError(FULLTEXT_UNSUPPORTED)

    async def community_fulltext_search(
        self,
        executor: QueryExecutor,
        query: str,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[CommunityNode]:
        del executor, query, group_ids, limit
        raise HydraDBCapabilityError(FULLTEXT_UNSUPPORTED)

    async def community_similarity_search(
        self,
        executor: QueryExecutor,
        search_vector: list[float],
        group_ids: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.6,
    ) -> list[CommunityNode]:
        del executor, search_vector, group_ids, limit, min_score
        raise HydraDBCapabilityError(VECTOR_UNSUPPORTED)

    async def node_bfs_search(
        self,
        executor: QueryExecutor,
        origin_uuids: list[str],
        search_filter: SearchFilters,
        max_depth: int,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityNode]:
        if not origin_uuids or max_depth < 1:
            return []
        origin_groups = await _origin_groups(executor, origin_uuids)
        found: dict[str, EntityNode] = {}
        visited = set(origin_uuids)
        frontier = list(origin_uuids)
        for _depth in range(max_depth):
            if not frontier or len(found) >= limit:
                break
            neighbors = await _entity_neighbors(executor, frontier)
            frontier = []
            for record in neighbors:
                node = entity_from_record(record)
                origin_group = origin_groups.get(record['origin_uuid'])
                if node.uuid in visited:
                    continue
                visited.add(node.uuid)
                frontier.append(node.uuid)
                if _node_matches(node, search_filter, group_ids, origin_group):
                    found[node.uuid] = node
                    if len(found) >= limit:
                        break
        return list(found.values())[:limit]

    async def edge_bfs_search(
        self,
        executor: QueryExecutor,
        origin_uuids: list[str],
        max_depth: int,
        search_filter: SearchFilters,
        group_ids: list[str] | None = None,
        limit: int = 10,
    ) -> list[EntityEdge]:
        if not origin_uuids or max_depth < 1:
            return []
        origin_groups = await _origin_groups(executor, origin_uuids)
        found: dict[str, EntityEdge] = {}
        seen_nodes = set(origin_uuids)
        frontier = list(origin_uuids)
        for _depth in range(max_depth):
            if not frontier or len(found) >= limit:
                break
            records = await _relates_to_hops(executor, frontier)
            frontier = []
            for record in records:
                edge = entity_edge_from_record(record)
                origin_group = origin_groups.get(record.get('origin_uuid'))
                if origin_group is not None and edge.group_id != origin_group:
                    continue
                if edge.uuid not in found and _edge_matches(edge, search_filter, group_ids):
                    found[edge.uuid] = edge
                target = edge.target_node_uuid
                if target not in seen_nodes:
                    seen_nodes.add(target)
                    frontier.append(target)
                    origin_groups.setdefault(target, origin_group or edge.group_id)
                if len(found) >= limit:
                    break
        edges = list(found.values())[:limit]
        if search_filter.node_labels and edges:
            edges = await _filter_edges_by_endpoint_labels(executor, edges, search_filter)
        return edges

    async def node_distance_scores(
        self,
        executor: QueryExecutor,
        node_uuids: list[str],
        center_node_uuid: str,
        min_score: float = 0,
    ) -> tuple[list[str], list[float]]:
        """Public reranker shape: uuids and ``1 / distance`` scores."""
        filtered = [uuid for uuid in node_uuids if uuid != center_node_uuid]
        scores: dict[str, float] = {center_node_uuid: 0.0}
        connected = await _connected_to_center(executor, center_node_uuid, filtered)
        for uuid in connected:
            scores[uuid] = 1.0
        for uuid in filtered:
            scores.setdefault(uuid, float('inf'))
        filtered.sort(key=lambda uuid: scores[uuid])
        if center_node_uuid in node_uuids:
            scores[center_node_uuid] = 0.1
            filtered = [center_node_uuid, *filtered]
        kept = [uuid for uuid in filtered if (1 / scores[uuid]) >= min_score]
        return kept, [1 / scores[uuid] for uuid in kept]

    async def node_distance_reranker(
        self,
        executor: QueryExecutor,
        node_uuids: list[str],
        center_node_uuid: str,
        min_score: float = 0,
    ) -> list[EntityNode]:
        kept, _scores = await self.node_distance_scores(
            executor, node_uuids, center_node_uuid, min_score
        )
        if not kept:
            return []
        records = await read_nodes_by_uuids(executor, 'Entity', kept, ENTITY_NODE_READ_FIELDS)
        nodes = {node.uuid: node for node in (entity_from_record(record) for record in records)}
        return [nodes[uuid] for uuid in kept if uuid in nodes]

    async def episode_mention_scores(
        self,
        executor: QueryExecutor,
        node_uuid_lists: list[list[str]],
        min_score: float = 0,
    ) -> tuple[list[str], list[float]]:
        from graphiti_core.search.search_utils import rrf

        ranked, _rrf_scores = rrf(node_uuid_lists)
        scores = await _mention_counts(executor, ranked)
        for uuid in ranked:
            scores.setdefault(uuid, 0.0)
        ranked.sort(key=lambda uuid: scores[uuid], reverse=True)
        kept = [uuid for uuid in ranked if scores[uuid] >= min_score]
        return kept, [scores[uuid] for uuid in kept]

    async def episode_mentions_reranker(
        self,
        executor: QueryExecutor,
        node_uuids: list[str],
        min_score: float = 0,
    ) -> list[EntityNode]:
        if not node_uuids:
            return []
        scores = await _mention_counts(executor, node_uuids)
        ordered = sorted(node_uuids, key=lambda uuid: scores.get(uuid, 0.0), reverse=True)
        kept = [uuid for uuid in ordered if scores.get(uuid, 0.0) >= min_score]
        if not kept:
            return []
        records = await read_nodes_by_uuids(executor, 'Entity', kept, ENTITY_NODE_READ_FIELDS)
        nodes = {node.uuid: node for node in (entity_from_record(record) for record in records)}
        return [nodes[uuid] for uuid in kept if uuid in nodes]

    def build_node_search_filters(self, search_filters: SearchFilters) -> Any:
        return {
            'node_labels': list(search_filters.node_labels or []),
            'note': 'HydraDB applies node filters in the client. IN and label alternation are rejected.',
        }

    def build_edge_search_filters(self, search_filters: SearchFilters) -> Any:
        for groups in (
            search_filters.valid_at,
            search_filters.invalid_at,
            search_filters.created_at,
            search_filters.expired_at,
        ):
            for or_list in groups or []:
                for item in or_list:
                    if item.comparison_operator in (
                        ComparisonOperator.is_null,
                        ComparisonOperator.is_not_null,
                    ):
                        raise HydraDBCapabilityError(NULL_PREDICATE_UNSUPPORTED)
        return {
            'edge_types': list(search_filters.edge_types or []),
            'edge_uuids': list(search_filters.edge_uuids or []),
            'note': 'HydraDB expands list membership to OR of equalities. IS NULL is rejected.',
        }

    def build_fulltext_query(
        self,
        query: str,
        group_ids: list[str] | None = None,
        max_query_length: int = 8000,
    ) -> str:
        del query, group_ids, max_query_length
        raise HydraDBCapabilityError(FULLTEXT_UNSUPPORTED)


async def _origin_groups(executor: QueryExecutor, uuids: list[str]) -> dict[str, str]:
    groups: dict[str, str] = {}
    for label in ('Entity', 'Episodic'):
        for start in range(0, len(uuids), 64):
            chunk = uuids[start : start + 64]
            where, params = equality_any('n.uuid', chunk, 'uuid')
            records = await execute(
                executor,
                f'MATCH (n:{label})\nWHERE {where}\nRETURN n.uuid AS uuid, n.group_id AS group_id',
                **params,
            )
            for record in records:
                groups[record['uuid']] = record['group_id'] or ''
    return groups


async def _entity_neighbors(executor: QueryExecutor, frontier: list[str]) -> list[Any]:
    rows: list[Any] = []
    patterns = (
        f'MATCH (origin)-[:RELATES_TO]->(n:Entity)\nWHERE {{where}}\n'
        f'RETURN origin.uuid AS origin_uuid, {_NODE_PROJECTION}',
        f'MATCH (origin:Episodic)-[:MENTIONS]->(n:Entity)\nWHERE {{where}}\n'
        f'RETURN origin.uuid AS origin_uuid, {_NODE_PROJECTION}',
    )
    for start in range(0, len(frontier), 64):
        chunk = frontier[start : start + 64]
        where, params = equality_any('origin.uuid', chunk, 'origin')
        for pattern in patterns:
            rows.extend(await execute(executor, pattern.replace('{where}', where), **params))
    return rows


async def _relates_to_hops(executor: QueryExecutor, frontier: list[str]) -> list[Any]:
    rows: list[Any] = []
    projection = (
        'origin.uuid AS origin_uuid,\n    '
        'origin.uuid AS source_node_uuid,\n    '
        'target.uuid AS target_node_uuid,\n    ' + _EDGE_PROJECTION
    )
    query = f'MATCH (origin)-[e:RELATES_TO]->(target)\nWHERE {{where}}\nRETURN\n    {projection}'
    for start in range(0, len(frontier), 64):
        chunk = frontier[start : start + 64]
        where, params = equality_any('origin.uuid', chunk, 'origin')
        rows.extend(await execute(executor, query.replace('{where}', where), **params))
    return rows


async def _connected_to_center(
    executor: QueryExecutor, center_uuid: str, uuids: list[str]
) -> set[str]:
    if not uuids:
        return set()
    connected: set[str] = set()
    patterns = (
        'MATCH (center:Entity)-[:RELATES_TO]->(n:Entity)\n'
        'WHERE center.uuid = $center AND {where}\n'
        'RETURN n.uuid AS uuid',
        'MATCH (n:Entity)-[:RELATES_TO]->(center:Entity)\n'
        'WHERE center.uuid = $center AND {where}\n'
        'RETURN n.uuid AS uuid',
    )
    for start in range(0, len(uuids), 64):
        chunk = uuids[start : start + 64]
        where, params = equality_any('n.uuid', chunk, 'uuid')
        params['center'] = center_uuid
        for pattern in patterns:
            records = await execute(executor, pattern.replace('{where}', where), **params)
            connected.update(record['uuid'] for record in records)
    return connected


async def _mention_counts(executor: QueryExecutor, uuids: list[str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    if not uuids:
        return scores
    for start in range(0, len(uuids), 64):
        chunk = uuids[start : start + 64]
        where, params = equality_any('n.uuid', chunk, 'uuid')
        records = await execute(
            executor,
            'MATCH (episode:Episodic)-[:MENTIONS]->(n:Entity)\n'
            f'WHERE {where}\n'
            'RETURN n.uuid AS uuid, count(*) AS score',
            **params,
        )
        for record in records:
            scores[record['uuid']] = float(record['score'])
    return scores


async def _filter_edges_by_endpoint_labels(
    executor: QueryExecutor,
    edges: list[EntityEdge],
    search_filter: SearchFilters,
) -> list[EntityEdge]:
    wanted = set(search_filter.node_labels or [])
    if not wanted:
        return edges
    uuids = list(
        {edge.source_node_uuid for edge in edges} | {edge.target_node_uuid for edge in edges}
    )
    records = await read_nodes_by_uuids(executor, 'Entity', uuids, ENTITY_NODE_READ_FIELDS)
    labels = {
        node.uuid: set(node.labels) for node in (entity_from_record(record) for record in records)
    }

    def ok(uuid: str) -> bool:
        return bool(wanted.intersection(labels.get(uuid, set())))

    return [edge for edge in edges if ok(edge.source_node_uuid) and ok(edge.target_node_uuid)]
