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
from dataclasses import dataclass, field
from datetime import datetime
from time import time
from typing import TYPE_CHECKING

from pydantic import BaseModel

from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    create_entity_edge_embeddings,
)
from graphiti_core.graphiti_types import (
    GraphitiClients,
    generate_prompt_response,
)
from graphiti_core.helpers import semaphore_gather
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.prompts.dedupe_edges import EdgeDuplicate
from graphiti_core.prompts.extract_edges import Edge as ExtractedEdge
from graphiti_core.prompts.extract_edges import (
    EdgeTimestamps,
    ExtractedEdges,
)
from graphiti_core.search.search import search
from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.utils.datetime_utils import ensure_utc, utc_now
from graphiti_core.utils.maintenance.attribute_utils import apply_capped_attributes
from graphiti_core.utils.maintenance.dangling_endpoints import (
    prune_unreferenced_materialized_nodes,
    resolve_endpoint,
)
from graphiti_core.utils.maintenance.dedup_helpers import normalize_string_exact
from graphiti_core.utils.maintenance.edge_type_hierarchy import (
    classify_edge_subtypes,
    is_strict_ancestor,
    top_level_edge_types,
)
from graphiti_core.utils.maintenance.extraction_utils import build_edge_types_context
from graphiti_core.utils.maintenance.temporal_edge_utils import (
    apply_extracted_timestamps,
    normalize_future_temporal_bounds,
)
from graphiti_core.utils.text_utils import concatenate_episodes

if TYPE_CHECKING:
    from graphiti_core.ingestion.change_set import ResolutionTrace

logger = logging.getLogger(__name__)

DEFAULT_EDGE_NAME = 'RELATES_TO'


def build_episodic_edges(
    entity_nodes: list[EntityNode],
    episode_uuid: str | list[str],
    created_at: datetime,
    node_episode_index_map: dict[str, list[int]] | None = None,
) -> list[EpisodicEdge]:
    """Build episodic (MENTIONED_IN) edges between entity nodes and episodes.

    Parameters
    ----------
    entity_nodes : list[EntityNode]
        Nodes to connect to episodes.
    episode_uuid : str | list[str]
        A single episode UUID or a list of episode UUIDs.
    created_at : datetime
        Timestamp for the edges.
    node_episode_index_map : dict[str, list[int]] | None
        Optional mapping from node UUID to 0-indexed episode positions.
        When provided with a list of episode_uuids, each node is connected
        only to its attributed episodes. When None, every node is connected
        to all episodes.
    """
    episode_uuids = [episode_uuid] if isinstance(episode_uuid, str) else episode_uuid

    episodic_edges: list[EpisodicEdge] = []
    for node in entity_nodes:
        if node_episode_index_map and node.uuid in node_episode_index_map:
            indices = node_episode_index_map[node.uuid]
        else:
            indices = list(range(len(episode_uuids)))

        for idx in indices:
            if 0 <= idx < len(episode_uuids):
                episodic_edges.append(
                    EpisodicEdge(
                        source_node_uuid=episode_uuids[idx],
                        target_node_uuid=node.uuid,
                        created_at=created_at,
                        group_id=node.group_id,
                    )
                )

    logger.debug(f'Built {len(episodic_edges)} episodic edges')

    return episodic_edges


def build_community_edges(
    entity_nodes: list[EntityNode],
    community_node: CommunityNode,
    created_at: datetime,
) -> list[CommunityEdge]:
    edges: list[CommunityEdge] = [
        CommunityEdge(
            source_node_uuid=community_node.uuid,
            target_node_uuid=node.uuid,
            created_at=created_at,
            group_id=community_node.group_id,
        )
        for node in entity_nodes
    ]

    return edges


async def extract_edges(
    clients: GraphitiClients,
    episode: EpisodicNode | list[EpisodicNode],
    nodes: list[EntityNode],
    previous_episodes: list[EpisodicNode],
    edge_type_map: dict[tuple[str, str], list[str]],
    group_id: str = '',
    edge_types: dict[str, type[BaseModel]] | None = None,
    strict_edge_types: bool = False,
    custom_extraction_instructions: str | None = None,
) -> tuple[list[EntityEdge], list[EntityNode]]:
    """Extract edges from one or more episodes.

    Parameters
    ----------
    episode : EpisodicNode | list[EpisodicNode]
        A single episode or a list of episodes to extract edges from.
        When a list is provided, their contents are concatenated for extraction
        and edges are linked to all episode UUIDs.

    Returns
    -------
    tuple[list[EntityEdge], list[EntityNode]]
        Extracted edges and any endpoint nodes materialized onto ``nodes`` for
        dangling source/target names that survived edge filters.
    """
    episodes = episode if isinstance(episode, list) else [episode]
    primary_episode = episodes[0]

    start = time()
    initial_node_uuids = {node.uuid for node in nodes}

    extract_edges_max_tokens = 16384

    prompt_edge_types = top_level_edge_types(edge_types)
    edge_types_context = build_edge_types_context(
        prompt_edge_types,
        edge_type_map,
    )
    if strict_edge_types and not edge_types_context:
        logger.debug('No edge types available for strict edge extraction')
        return [], []

    allowed_edge_type_names = set(prompt_edge_types or {}) if strict_edge_types else None

    # Build normalized name-to-node mapping for validation / materialization
    name_to_node: dict[str, EntityNode] = {
        normalize_string_exact(node.name): node for node in nodes
    }

    # Build episode attribution instructions for multi-episode extraction
    episode_attribution = ''
    if len(episodes) > 1:
        episode_attribution = (
            '\n8. **Episode Attribution**: The CURRENT_MESSAGE contains multiple episodes labeled '
            '[Episode 0], [Episode 1], etc. Each episode header includes a timestamp indicating '
            'when that episode occurred. Use the per-episode timestamp to resolve relative time '
            'mentions within each episode rather than relying solely on REFERENCE_TIME. '
            'For each extracted fact, set `episode_indices` '
            'to the 0-based list of episode numbers that the fact was derived from. '
            'A fact sourced from Episodes 0 and 1 should have `episode_indices: [0, 1]`.'
        )

    # Prepare context for LLM
    # Use the latest episode's timestamp as the primary reference time
    latest_episode = max(episodes, key=lambda ep: ep.valid_at)
    context = {
        'episode_content': concatenate_episodes(episodes),
        'nodes': [{'name': node.name, 'entity_types': node.labels} for node in nodes],
        'previous_episodes': [
            {
                'content': ep.content,
                'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
            }
            for ep in previous_episodes
        ],
        'reference_time': latest_episode.valid_at,
        'edge_types': edge_types_context,
        'strict_edge_types': strict_edge_types,
        'custom_extraction_instructions': (custom_extraction_instructions or '')
        + episode_attribution,
    }

    llm_response = await generate_prompt_response(
        clients,
        'extract_edges.edge',
        context,
        response_model=ExtractedEdges,
        max_tokens=extract_edges_max_tokens,
    )
    all_edges_data = ExtractedEdges(**llm_response).edges

    edge_group_id = group_id or primary_episode.group_id

    # Validate entity names; materialize dangling endpoints only for edges we keep
    edges_data: list[ExtractedEdge] = []
    for edge_data in all_edges_data:
        source_name = edge_data.source_entity_name.strip()
        target_name = edge_data.target_entity_name.strip()
        if not source_name or not target_name:
            logger.warning('Skipping edge with empty source or target entity name')
            continue

        if not edge_data.fact.strip():
            continue

        if (
            allowed_edge_type_names is not None
            and edge_data.relation_type not in allowed_edge_type_names
        ):
            logger.debug(
                'Skipping edge with relation type "%s" not in strict edge ontology',
                edge_data.relation_type,
            )
            continue

        source_node, _ = resolve_endpoint(
            source_name,
            group_id=edge_group_id,
            name_to_node=name_to_node,
            nodes=nodes,
        )
        target_node, _ = resolve_endpoint(
            target_name,
            group_id=edge_group_id,
            name_to_node=name_to_node,
            nodes=nodes,
        )

        # Keep canonical names on the edge payload for the conversion loop below
        edge_data.source_entity_name = source_node.name
        edge_data.target_entity_name = target_node.name
        edges_data.append(edge_data)

    end = time()
    logger.debug(f'Extracted {len(edges_data)} new edges in {(end - start) * 1000:.0f} ms')

    if len(edges_data) == 0:
        materialized_nodes = prune_unreferenced_materialized_nodes(
            nodes,
            initial_uuids=initial_node_uuids,
            referenced_uuids=set(),
        )
        return [], materialized_nodes

    # Convert the extracted data into EntityEdge objects
    edges = []
    for edge_data in edges_data:
        # Validate Edge Date information
        valid_at = edge_data.valid_at
        invalid_at = edge_data.invalid_at
        valid_at_datetime = None
        invalid_at_datetime = None

        # Names already validated / rewritten to canonical node names above
        source_node = name_to_node[normalize_string_exact(edge_data.source_entity_name)]
        target_node = name_to_node[normalize_string_exact(edge_data.target_entity_name)]

        source_node_uuid = source_node.uuid
        target_node_uuid = target_node.uuid

        if valid_at:
            try:
                valid_at_datetime = ensure_utc(
                    datetime.fromisoformat(valid_at.replace('Z', '+00:00'))
                )
            except ValueError:
                logger.warning('Error parsing valid_at date, skipping')

        if invalid_at:
            try:
                invalid_at_datetime = ensure_utc(
                    datetime.fromisoformat(invalid_at.replace('Z', '+00:00'))
                )
            except ValueError as e:
                logger.warning(f'WARNING: Error parsing invalid_at date: {e}. Input: {invalid_at}')

        # Map episode_indices (0-indexed) to episode UUIDs.
        # Clamp indices to valid range and fall back to all episodes if empty.
        edge_episode_uuids = []
        for idx in edge_data.episode_indices:
            if 0 <= idx < len(episodes):
                edge_episode_uuids.append(episodes[idx].uuid)
        if not edge_episode_uuids:
            edge_episode_uuids = [ep.uuid for ep in episodes]

        edge_reference_time = (
            episodes[edge_data.episode_indices[0]].valid_at
            if edge_data.episode_indices and 0 <= edge_data.episode_indices[0] < len(episodes)
            else primary_episode.valid_at
        )
        valid_at_datetime, invalid_at_datetime = normalize_future_temporal_bounds(
            edge_data.fact,
            edge_reference_time,
            valid_at_datetime,
            invalid_at_datetime,
        )

        edge = EntityEdge(
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
            name=edge_data.relation_type,
            group_id=group_id or primary_episode.group_id,
            fact=edge_data.fact,
            episodes=edge_episode_uuids,
            created_at=utc_now(),
            valid_at=valid_at_datetime,
            invalid_at=invalid_at_datetime,
            reference_time=edge_reference_time,
        )
        edges.append(edge)
        logger.debug(
            f'Created new edge {edge.uuid} from {edge.source_node_uuid} to {edge.target_node_uuid}'
        )

    logger.debug(f'Extracted edges: {[e.uuid for e in edges]}')

    referenced_uuids = {edge.source_node_uuid for edge in edges} | {
        edge.target_node_uuid for edge in edges
    }
    materialized_nodes = prune_unreferenced_materialized_nodes(
        nodes,
        initial_uuids=initial_node_uuids,
        referenced_uuids=referenced_uuids,
    )
    if materialized_nodes:
        logger.warning(
            'Materialized %d dangling edge endpoint node(s) for group_id=%s',
            len(materialized_nodes),
            edge_group_id,
        )

    return edges, materialized_nodes


def pair_search_filter(edge: EntityEdge) -> SearchFilters:
    """Filter restricting an edge search to the extracted edge's endpoints.

    src IN {a, b} AND tgt IN {a, b} covers both orientations in one query.
    The filter can reduce the candidate set before ranking. It also
    admits self-loops on either endpoint when a != b -- callers drop those
    with same_pair_edges.
    """
    endpoints = [edge.source_node_uuid, edge.target_node_uuid]
    return SearchFilters(
        edge_source_node_uuids=endpoints,
        edge_target_node_uuids=endpoints,
    )


def same_pair_edges(extracted_edge: EntityEdge, candidates: list[EntityEdge]) -> list[EntityEdge]:
    """Keep only edges between the extracted edge's endpoints, either
    orientation (drops the self-loops a {a,b}x{a,b} endpoint filter admits)."""
    pair = {
        (extracted_edge.source_node_uuid, extracted_edge.target_node_uuid),
        (extracted_edge.target_node_uuid, extracted_edge.source_node_uuid),
    }
    return [edge for edge in candidates if (edge.source_node_uuid, edge.target_node_uuid) in pair]


def touching_search_filter(edge: EntityEdge) -> SearchFilters:
    """Filter restricting an edge search to edges that touch either endpoint.

    An invalidation candidate shares at least one entity with the new edge:
    'Ana works at Acme' is ended by 'Ana works at Bolt'. An edge that shares no
    endpoint belongs to another entity boundary and cannot contradict this edge.
    """
    return SearchFilters(
        edge_node_uuids=list(dict.fromkeys([edge.source_node_uuid, edge.target_node_uuid]))
    )


def shares_endpoint(edge: EntityEdge, candidate: EntityEdge) -> bool:
    """Return True when the two edges have at least one entity node in common."""
    endpoints = {edge.source_node_uuid, edge.target_node_uuid}
    return candidate.source_node_uuid in endpoints or candidate.target_node_uuid in endpoints


async def gather_edge_candidates(
    clients: GraphitiClients,
    edges: list[EntityEdge],
    *,
    include_related: bool = True,
    include_invalidation: bool = True,
    group_id_filter: bool = False,
    use_semaphore_gather: bool = True,
) -> list[tuple[list[EntityEdge], list[EntityEdge]]]:
    related_edges_lists: list[list[EntityEdge]] = [[] for _ in edges]
    if include_related:
        related_searches = [
            search(
                clients,
                edge.fact,
                group_ids=[edge.group_id],
                config=EDGE_HYBRID_SEARCH_RRF,
                search_filter=pair_search_filter(edge),
                query_vector=edge.fact_embedding,
            )
            for edge in edges
        ]
        if use_semaphore_gather:
            related_search_results = list(
                await semaphore_gather(*related_searches, max_coroutines=clients.max_coroutines)
            )
        else:
            related_search_results = [await result for result in related_searches]
        related_edges_lists = [
            [
                candidate
                for candidate in same_pair_edges(edge, result.edges)
                if not group_id_filter or candidate.group_id == edge.group_id
            ]
            for edge, result in zip(edges, related_search_results, strict=True)
        ]
    invalidation_edges_lists: list[list[EntityEdge]] = (
        [] if include_invalidation else [[] for _ in edges]
    )
    if include_invalidation:
        invalidation_searches = [
            search(
                clients,
                edge.fact,
                group_ids=[edge.group_id],
                config=EDGE_HYBRID_SEARCH_RRF,
                search_filter=touching_search_filter(edge),
                query_vector=edge.fact_embedding,
            )
            for edge in edges
        ]
        if use_semaphore_gather:
            invalidation_search_results = list(
                await semaphore_gather(
                    *invalidation_searches, max_coroutines=clients.max_coroutines
                )
            )
        else:
            invalidation_search_results = [await result for result in invalidation_searches]
        for extracted_edge, related_edges, result in zip(
            edges, related_edges_lists, invalidation_search_results, strict=True
        ):
            related_uuids = {edge.uuid for edge in related_edges}
            invalidation_edges = [
                edge
                for edge in result.edges
                if edge.uuid not in related_uuids and shares_endpoint(extracted_edge, edge)
            ]
            if group_id_filter:
                invalidation_edges = [
                    edge for edge in invalidation_edges if edge.group_id == extracted_edge.group_id
                ]
            invalidation_edges_lists.append(invalidation_edges)

    return list(zip(related_edges_lists, invalidation_edges_lists, strict=True))


EdgeIdentity = tuple[str, str, str, bool, datetime | None, datetime | None, datetime | None]


def coalesce_bulk_edge_updates(
    resolved: list[EntityEdge], invalidated: list[EntityEdge]
) -> list[EntityEdge]:
    """Combine independent updates to the same stored fact before a write.

    The last resolution can refresh attributes. An invalidation only dates the fact.
    A correction can move the end of a fact back without changing when the graph
    first retired it. Preserve the earliest value of each clock independently.
    """
    last_resolution = {edge.uuid: edge for edge in resolved}
    by_uuid: dict[str, list[EntityEdge]] = {}
    for edge in [*resolved, *invalidated]:
        by_uuid.setdefault(edge.uuid, []).append(edge)

    updates: list[EntityEdge] = []
    for uuid, copies in by_uuid.items():
        if len(copies) == 1:
            updates.append(copies[0])
            continue

        edge = last_resolution.get(uuid, copies[0]).model_copy()
        edge.episodes = list(dict.fromkeys(ep for copy in copies for ep in copy.episodes))
        edge.invalid_at = min(
            (dt for copy in copies if (dt := ensure_utc(copy.invalid_at)) is not None), default=None
        )
        edge.expired_at = min(
            (dt for copy in copies if (dt := ensure_utc(copy.expired_at)) is not None), default=None
        )
        updates.append(edge)

    return updates


async def resolve_extracted_edges(
    clients: GraphitiClients,
    extracted_edges: list[EntityEdge],
    episode: EpisodicNode,
    entities: list[EntityNode],
    edge_types: dict[str, type[BaseModel]],
    edge_type_map: dict[tuple[str, str], list[str]],
    strict_edge_types: bool = False,
    invalidated_by: dict[str, list[str]] | None = None,
    trace: 'ResolutionTrace | None' = None,
    custom_extraction_instructions: str | None = None,
) -> tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]:
    """Resolve extracted edges against existing graph context.

    An edge whose name is a custom edge type must join the entity types that the
    type's signature declares in ``edge_type_map``. A mismatched edge is dropped
    when ``strict_edge_types`` is set and renamed to ``DEFAULT_EDGE_NAME`` otherwise.

    When `invalidated_by` is given, it is filled with the uuid of every
    invalidated edge mapped to the uuids of the resolved edges that invalidated it.

    When `trace` is given, it records the candidates that each extracted edge saw and
    one operation for each change that the resolution makes to a stored edge.

    Returns
    -------
    tuple[list[EntityEdge], list[EntityEdge], list[EntityEdge]]
        A tuple of (resolved_edges, invalidated_edges, new_edges) where:
        - resolved_edges: All edges after resolution (may include existing edges if duplicates found)
        - invalidated_edges: Edges that were invalidated/contradicted by new information
        - new_edges: Only edges that are new to the graph (not duplicates of existing edges)
    """
    driver = clients.driver
    embedder = clients.embedder

    # Build entity hash table
    uuid_entity_map: dict[str, EntityNode] = {entity.uuid: entity for entity in entities}

    # Collect all node UUIDs referenced by edges that are not in the entities list
    referenced_node_uuids = set()
    for extracted_edge in extracted_edges:
        if extracted_edge.source_node_uuid not in uuid_entity_map:
            referenced_node_uuids.add(extracted_edge.source_node_uuid)
        if extracted_edge.target_node_uuid not in uuid_entity_map:
            referenced_node_uuids.add(extracted_edge.target_node_uuid)

    # Fetch missing nodes from the database
    if referenced_node_uuids:
        # Limit the lookup to the edge group.
        edge_group_id = extracted_edges[0].group_id
        missing_nodes = await driver.entity_node_ops.get_by_uuids(
            driver, list(referenced_node_uuids), group_id=edge_group_id
        )
        for node in missing_nodes:
            uuid_entity_map[node.uuid] = node

    # Determine which edge types are relevant for each edge based on node signatures.
    # `edge_types_lst` stores the subset of custom edge definitions whose
    # node signature matches each extracted edge.
    edge_types_lst: list[dict[str, type[BaseModel]]] = []
    for extracted_edge in extracted_edges:
        edge_types_lst.append(
            _edge_types_for_endpoints(extracted_edge, uuid_entity_map, edge_types, edge_type_map)
        )

    extracted_edges, edge_types_lst = enforce_edge_type_signatures(
        extracted_edges, edge_types_lst, edge_type_map, strict_edge_types
    )

    if extracted_edges:
        await classify_edge_subtypes(
            clients,
            extracted_edges,
            episode,
            uuid_entity_map,
            edge_types,
            edge_type_map,
            custom_extraction_instructions,
        )
        edge_types_lst = []
        signed_edge_types = {name for names in edge_type_map.values() for name in names}
        for edge in extracted_edges:
            matching_types = _edge_types_for_endpoints(
                edge, uuid_entity_map, edge_types, edge_type_map
            )
            if edge.name in edge_types:
                matching_types[edge.name] = edge_types[edge.name]
            # Include stored subtype schemas so edge deduplication keeps subtype attributes.
            for candidate_name, candidate_model in edge_types.items():
                if is_strict_ancestor(edge.name, candidate_name, edge_types) and (
                    candidate_name not in signed_edge_types or candidate_name in matching_types
                ):
                    matching_types[candidate_name] = candidate_model
            edge_types_lst.append(matching_types)

    # Fast path: deduplicate same-direction and same-type reverse-direction matches
    seen: dict[EdgeIdentity, EntityEdge] = {}
    deduplicated_edges: list[EntityEdge] = []
    deduplicated_edge_types: list[dict[str, type[BaseModel]]] = []

    for edge, matching_edge_types in zip(extracted_edges, edge_types_lst, strict=True):
        if find_exact_duplicate_edge(edge, seen, match_start=True) is not None:
            continue

        deduplicated_edges.append(edge)
        deduplicated_edge_types.append(matching_edge_types)

    extracted_edges = deduplicated_edges
    edge_types_lst = deduplicated_edge_types

    await create_entity_edge_embeddings(embedder, extracted_edges)

    edge_candidates = await gather_edge_candidates(
        clients,
        extracted_edges,
    )
    related_edges_lists = [related for related, _ in edge_candidates]
    edge_invalidation_candidates = [invalidation for _, invalidation in edge_candidates]

    logger.debug(
        f'Related edges: {[e.uuid for edges_lst in related_edges_lists for e in edges_lst]}'
    )

    watched_edges: list[EntityEdge] = []
    if trace is not None:
        extracted_uuids = {edge.uuid for edge in extracted_edges}
        for extracted_edge, related_edges, existing_edges in zip(
            extracted_edges, related_edges_lists, edge_invalidation_candidates, strict=True
        ):
            trace.record_edge_candidates(extracted_edge.uuid, related_edges, existing_edges)
            # An edge is a stored record when the call did not extract it.
            watched_edges.extend(
                edge
                for edge in [*related_edges, *existing_edges]
                if edge.uuid not in extracted_uuids
            )
        trace.watch_stored_edges(watched_edges)

    dedupe_results: list[tuple[EntityEdge, list[EntityEdge], list[EntityEdge] | None]] = list(
        await semaphore_gather(
            *[
                _dedupe_extracted_edge(
                    extracted_edge,
                    related_edges,
                    existing_edges,
                    episode,
                    extracted_edge_types,
                    clients=clients,
                )
                for extracted_edge, related_edges, existing_edges, extracted_edge_types in zip(
                    extracted_edges,
                    related_edges_lists,
                    edge_invalidation_candidates,
                    edge_types_lst,
                    strict=True,
                )
            ],
            max_coroutines=getattr(clients, 'max_coroutines', None),
        )
    )

    resolved_edges: list[EntityEdge] = []
    invalidated_edges: list[EntityEdge] = []
    new_edges: list[EntityEdge] = []
    # A stored fact can end between two otherwise identical assertions. Only
    # combine their starts after both have resolved against the stored history.
    seen.clear()
    for extracted_edge, (resolved_edge, _duplicates, candidates) in zip(
        extracted_edges, dedupe_results, strict=True
    ):
        invalidated = []
        had_end_date = resolved_edge.invalid_at is not None
        if candidates is not None:
            invalidated = apply_temporal_invalidation(resolved_edge, candidates)
            invalidated_edges.extend(invalidated)
            if trace is not None:
                trace.mark_ended_as_candidate(invalidated)
                if not had_end_date and resolved_edge.invalid_at is not None:
                    trace.ended_by_candidate.add(resolved_edge.uuid)

        earlier = None
        if resolved_edge.uuid == extracted_edge.uuid:
            if resolved_edge.valid_at is not None and not had_end_date:
                earlier = find_exact_duplicate_edge(
                    resolved_edge, seen, inferred_end=resolved_edge.invalid_at is not None
                )
            if earlier is None:
                new_edges.append(resolved_edge)
        if earlier is None:
            resolved_edges.append(resolved_edge)
        if invalidated_by is not None:
            for edge in invalidated:
                invalidated_by.setdefault(edge.uuid, []).append((earlier or resolved_edge).uuid)

    invalidated_edges = coalesce_bulk_edge_updates([], invalidated_edges)
    logger.debug(f'Resolved edges: {[e.uuid for e in resolved_edges]}')
    logger.debug(f'New edges (non-duplicates): {[e.uuid for e in new_edges]}')

    await semaphore_gather(
        create_entity_edge_embeddings(embedder, resolved_edges),
        create_entity_edge_embeddings(embedder, invalidated_edges),
        max_coroutines=getattr(clients, 'max_coroutines', None),
    )

    if trace is not None:
        trace.collect_edge_operations(watched_edges)

    return resolved_edges, invalidated_edges, new_edges


def find_exact_duplicate_edge(
    edge: EntityEdge,
    seen: dict[EdgeIdentity, EntityEdge],
    *,
    match_start: bool = False,
    inferred_end: bool = False,
) -> EntityEdge | None:
    """Return the earlier edge that `edge` duplicates, or add `edge` to `seen`.

    An edge is a duplicate of an earlier edge when the two have the same source, the
    same target, and the same normalized fact. It is also a duplicate when the two
    have opposite directions, the same normalized fact, and the same name.
    """
    # Dated, ongoing restatements overlap regardless of their start dates.
    # Preserve bounded intervals and the source clock for unresolved dates.
    merge_starts = edge.valid_at is not None and (edge.invalid_at is None or inferred_end)
    reference = edge.reference_time if edge.valid_at is None and edge.invalid_at is None else None
    occurrence = (
        normalize_string_exact(edge.fact),
        merge_starts,
        None if merge_starts and not match_start else ensure_utc(edge.valid_at),
        ensure_utc(edge.invalid_at),
        ensure_utc(reference),
    )
    key = (edge.source_node_uuid, edge.target_node_uuid, *occurrence)
    earlier = seen.get(key)
    if earlier is None:
        reverse = seen.get((edge.target_node_uuid, edge.source_node_uuid, *occurrence))
        if reverse is not None and reverse.name == edge.name:
            earlier = reverse
    if earlier is not None:
        if merge_starts:
            starts = (ensure_utc(earlier.valid_at), ensure_utc(edge.valid_at))
            earlier.valid_at = min(start for start in starts if start is not None)
        earlier.episodes.extend(uuid for uuid in edge.episodes if uuid not in earlier.episodes)
        return earlier

    seen[key] = edge
    return None


def _edge_types_for_endpoints(
    extracted_edge: EntityEdge,
    uuid_entity_map: dict[str, EntityNode],
    edge_types: dict[str, type[BaseModel]],
    edge_type_map: dict[tuple[str, str], list[str]],
) -> dict[str, type[BaseModel]]:
    """Return the custom edge types whose signature matches the edge's endpoint labels."""
    source_node = uuid_entity_map.get(extracted_edge.source_node_uuid)
    target_node = uuid_entity_map.get(extracted_edge.target_node_uuid)
    source_node_labels = source_node.labels + ['Entity'] if source_node is not None else ['Entity']
    target_node_labels = target_node.labels + ['Entity'] if target_node is not None else ['Entity']

    matching_edge_types: dict[str, type[BaseModel]] = {}
    for source_label in source_node_labels:
        for target_label in target_node_labels:
            for type_name in edge_type_map.get((source_label, target_label), []):
                type_model = edge_types.get(type_name)
                if type_model is not None:
                    matching_edge_types[type_name] = type_model
    return matching_edge_types


def enforce_edge_type_signatures(
    extracted_edges: list[EntityEdge],
    edge_types_lst: list[dict[str, type[BaseModel]]],
    edge_type_map: dict[tuple[str, str], list[str]],
    strict_edge_types: bool,
) -> tuple[list[EntityEdge], list[dict[str, type[BaseModel]]]]:
    """Apply the custom edge type signatures to the extracted edges.

    ``edge_types_lst[i]`` holds the custom edge types whose signature matches the
    endpoint labels of ``extracted_edges[i]``. An edge named after an edge type
    that declares at least one signature in ``edge_type_map``, but is not in its
    matching set, violates the signature. Such an edge is dropped when
    ``strict_edge_types`` is set, and renamed to ``DEFAULT_EDGE_NAME`` otherwise.
    Edges named after a type with no declared signature pass through unchanged,
    because such a type applies between any entity types.
    """
    signed_edge_types = {name for names in edge_type_map.values() for name in names}
    kept_edges: list[EntityEdge] = []
    kept_edge_types: list[dict[str, type[BaseModel]]] = []
    for extracted_edge, matching_edge_types in zip(extracted_edges, edge_types_lst, strict=True):
        if (
            extracted_edge.name in signed_edge_types
            and extracted_edge.name not in matching_edge_types
        ):
            if strict_edge_types:
                logger.info(
                    'Dropping edge %s: name %s does not match the endpoint signature',
                    extracted_edge.uuid,
                    extracted_edge.name,
                )
                continue
            logger.info(
                'Renaming edge %s from %s to %s: name does not match the endpoint signature',
                extracted_edge.uuid,
                extracted_edge.name,
                DEFAULT_EDGE_NAME,
            )
            extracted_edge.name = DEFAULT_EDGE_NAME
            extracted_edge.attributes = {}
        kept_edges.append(extracted_edge)
        kept_edge_types.append(matching_edge_types)
    return kept_edges, kept_edge_types


def apply_temporal_invalidation(
    resolved_edge: EntityEdge,
    invalidation_candidates: list[EntityEdge],
) -> list[EntityEdge]:
    """Expire the resolved edge and any candidate it contradicts.

    Every check here compares dates, so the caller must have dated the edge first.
    Returns the candidate edges this edge invalidated.
    """
    now = utc_now()

    # The edge arrived with an end date, so it is already historical.
    if resolved_edge.invalid_at and not resolved_edge.expired_at:
        resolved_edge.expired_at = now

    # Only a stated end can make this a temporary override. A later fact can
    # cap a permanent backfill after it has closed earlier contradictions.
    invalidated = resolve_edge_contradictions(resolved_edge, invalidation_candidates)

    # A candidate that starts later supersedes this edge, so expire this one instead.
    if resolved_edge.expired_at is None:
        invalidation_candidates.sort(key=lambda c: (c.valid_at is None, ensure_utc(c.valid_at)))
        for candidate in invalidation_candidates:
            candidate_valid_at_utc = ensure_utc(candidate.valid_at)
            resolved_edge_valid_at_utc = ensure_utc(resolved_edge.valid_at)
            if (
                candidate_valid_at_utc is not None
                and resolved_edge_valid_at_utc is not None
                and candidate_valid_at_utc > resolved_edge_valid_at_utc
            ):
                resolved_edge.invalid_at = candidate.valid_at
                resolved_edge.expired_at = now
                break

    return invalidated


def resolve_edge_contradictions(
    resolved_edge: EntityEdge, invalidation_candidates: list[EntityEdge]
) -> list[EntityEdge]:
    if len(invalidation_candidates) == 0:
        return []

    resolved_edge_valid_at_utc = ensure_utc(resolved_edge.valid_at)
    resolved_edge_invalid_at_utc = ensure_utc(resolved_edge.invalid_at)
    resolved_edge_reference_time_utc = ensure_utc(resolved_edge.reference_time)

    # A temporary fact ends after it starts and after it was stated, so the
    # older fact applies again once it ends and must stay open. A withdrawal
    # carries invalid_at at the reference time, so it still closes the older
    # fact below.
    resolved_edge_is_temporary = (
        resolved_edge_invalid_at_utc is not None
        and resolved_edge_valid_at_utc is not None
        and resolved_edge_invalid_at_utc > resolved_edge_valid_at_utc
        and resolved_edge_reference_time_utc is not None
        and resolved_edge_invalid_at_utc > resolved_edge_reference_time_utc
    )

    # Determine which contradictory edges need to be expired
    invalidated_edges: list[EntityEdge] = []
    for edge in invalidation_candidates:
        # (Edge invalid before new edge becomes valid) or (new edge invalid before edge becomes valid)
        edge_invalid_at_utc = ensure_utc(edge.invalid_at)
        edge_valid_at_utc = ensure_utc(edge.valid_at)

        if (
            edge_invalid_at_utc is not None
            and resolved_edge_valid_at_utc is not None
            and edge_invalid_at_utc <= resolved_edge_valid_at_utc
        ) or (
            edge_valid_at_utc is not None
            and resolved_edge_invalid_at_utc is not None
            and resolved_edge_invalid_at_utc <= edge_valid_at_utc
        ):
            continue
        # New edge invalidates edge
        elif (
            not resolved_edge_is_temporary
            and edge_valid_at_utc is not None
            and resolved_edge_valid_at_utc is not None
            and edge_valid_at_utc < resolved_edge_valid_at_utc
        ):
            edge.invalid_at = resolved_edge.valid_at
            edge.expired_at = edge.expired_at if edge.expired_at is not None else utc_now()
            invalidated_edges.append(edge)

    return invalidated_edges


async def _extract_edge_timestamps(
    edge: EntityEdge,
    episode: EpisodicNode | None,
    *,
    clients: GraphitiClients,
) -> None:
    """Extract valid_at / invalid_at timestamps for an edge via a lightweight LLM call.

    Modifies the edge in place. Skips if the edge already has timestamps set
    (e.g., from the extraction prompt in the separate-extraction path) or if
    no reference time is available.
    """
    if edge.valid_at is not None or edge.invalid_at is not None:
        return

    reference_time = ensure_utc(
        edge.reference_time or (episode.valid_at if episode is not None else None)
    )
    if reference_time is None:
        return

    context = {
        'fact': edge.fact,
        'reference_time': reference_time.isoformat(),
    }
    try:
        llm_response = await generate_prompt_response(
            clients,
            'extract_edges.extract_timestamps',
            context,
            response_model=EdgeTimestamps,
            model_size=ModelSize.small,
        )
        timestamps = EdgeTimestamps(**llm_response)
        apply_extracted_timestamps(
            edge,
            timestamps.valid_at,
            timestamps.invalid_at,
            reference_time,
        )
    except Exception:
        logger.warning('Failed to extract timestamps for edge %s', edge.uuid, exc_info=True)


def _can_share_temporal_identity(left: EntityEdge, right: EntityEdge) -> bool:
    """Reject duplicate identities for separate or unplaceable bounded intervals.

    Facts occupy half-open valid-time intervals. Equal wording does not make
    two occurrences separated by a known end the same occurrence. An unknown
    start cannot establish overlap with an ended fact. Overlapping and wholly
    undated facts retain the existing semantic duplicate-detection behavior.
    """
    left_start, left_end = ensure_utc(left.valid_at), ensure_utc(left.invalid_at)
    right_start, right_end = ensure_utc(right.valid_at), ensure_utc(right.invalid_at)
    if (left_start, left_end) == (right_start, right_end):
        return True
    if left_end is not None and (right_start is None or left_end <= right_start):
        return False
    return not (right_end is not None and (left_start is None or right_end <= left_start))


async def resolve_extracted_edge(
    clients: GraphitiClients,
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
    episode: EpisodicNode,
    edge_type_candidates: dict[str, type[BaseModel]] | None = None,
) -> tuple[EntityEdge, list[EntityEdge], list[EntityEdge]]:
    """Fully resolve one edge on its own: dedupe it, date it, then apply contradictions.

    This wrapper resolves one edge and applies its temporal contradictions.
    """
    resolved_edge, duplicate_edges, candidates = await _dedupe_extracted_edge(
        extracted_edge,
        related_edges,
        existing_edges,
        episode,
        edge_type_candidates,
        clients=clients,
    )
    if candidates is None:
        return resolved_edge, [], duplicate_edges
    invalidated_edges = apply_temporal_invalidation(resolved_edge, candidates)
    return resolved_edge, invalidated_edges, duplicate_edges


@dataclass
class EdgeDecision:
    """The decision for one edge against its candidates.

    `exact_match` is a duplicate candidate with the same endpoints and the same
    normalized fact. When it has a value, no model call was made and the other fields
    are empty. `duplicates` are the duplicate candidates that the model selected, and
    the first one is the edge that the new edge resolves to. `contradicted` are the
    candidates that the new edge contradicts.
    """

    exact_match: EntityEdge | None = None
    duplicates: list[EntityEdge] = field(default_factory=list)
    contradicted: list[EntityEdge] = field(default_factory=list)
    started_at: float = field(default_factory=time)


async def decide_edge_against_candidates(
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
    *,
    clients: GraphitiClients,
) -> EdgeDecision:
    """Decide if an edge is a duplicate of a candidate and which candidates it contradicts.

    `related_edges` are the duplicate candidates. `existing_edges` are the invalidation
    candidates. The function extracts no attributes and no timestamps, and it changes
    no edge.
    """
    # Fast path: if the fact text and endpoints already exist verbatim, reuse the matching edge.
    normalized_fact = normalize_string_exact(extracted_edge.fact)
    for edge in related_edges:
        if (
            edge.source_node_uuid == extracted_edge.source_node_uuid
            and edge.target_node_uuid == extracted_edge.target_node_uuid
            and normalize_string_exact(edge.fact) == normalized_fact
            and _can_share_temporal_identity(edge, extracted_edge)
        ):
            return EdgeDecision(exact_match=edge)

    start = time()

    related_edges = sorted(related_edges, key=lambda e: (e.fact, e.uuid))
    existing_edges = sorted(existing_edges, key=lambda e: (e.fact, e.uuid))

    # Prepare context for LLM with continuous indexing
    related_edges_context = [{'idx': i, 'fact': edge.fact} for i, edge in enumerate(related_edges)]

    # Invalidation candidates start where duplicate candidates end
    invalidation_idx_offset = len(related_edges)
    invalidation_edge_candidates_context = [
        {'idx': invalidation_idx_offset + i, 'fact': existing_edge.fact}
        for i, existing_edge in enumerate(existing_edges)
    ]

    context = {
        'existing_edges': related_edges_context,
        'new_edge': extracted_edge.fact,
        'edge_invalidation_candidates': invalidation_edge_candidates_context,
    }

    if related_edges or existing_edges:
        logger.debug(
            'Resolving edge: sent %d EXISTING FACTS%s and %d INVALIDATION CANDIDATES%s',
            len(related_edges),
            f' (idx 0-{len(related_edges) - 1})' if related_edges else '',
            len(existing_edges),
            f' (idx {invalidation_idx_offset}-{invalidation_idx_offset + len(existing_edges) - 1})'
            if existing_edges
            else '',
        )

    llm_response = await generate_prompt_response(
        clients,
        'dedupe_edges.resolve_edge',
        context,
        response_model=EdgeDuplicate,
        model_size=ModelSize.small,
    )
    response_object = EdgeDuplicate(**llm_response)
    duplicate_facts = response_object.duplicate_facts

    # Validate duplicate_facts are in valid range for EXISTING FACTS
    invalid_duplicates = [i for i in duplicate_facts if i < 0 or i >= len(related_edges)]
    if invalid_duplicates:
        logger.warning(
            'LLM returned invalid duplicate_facts idx values %s (valid range: 0-%d for EXISTING FACTS)',
            invalid_duplicates,
            len(related_edges) - 1,
        )

    duplicate_fact_ids: list[int] = [
        i
        for i in duplicate_facts
        if 0 <= i < len(related_edges)
        and _can_share_temporal_identity(related_edges[i], extracted_edge)
    ]

    # Process contradicted facts (continuous indexing across both lists)
    contradicted_facts: list[int] = response_object.contradicted_facts
    invalidation_candidates: list[EntityEdge] = []

    # Only process contradictions if there are edges to check against
    if related_edges or existing_edges:
        max_valid_idx = len(related_edges) + len(existing_edges) - 1
        invalid_contradictions = [i for i in contradicted_facts if i < 0 or i > max_valid_idx]
        if invalid_contradictions:
            logger.warning(
                'LLM returned invalid contradicted_facts idx values %s (valid range: 0-%d)',
                invalid_contradictions,
                max_valid_idx,
            )

        # Split contradicted facts into those from related_edges vs existing_edges based on offset
        for idx in contradicted_facts:
            if 0 <= idx < len(related_edges):
                # From EXISTING FACTS (duplicate candidates)
                invalidation_candidates.append(related_edges[idx])
            elif invalidation_idx_offset <= idx <= max_valid_idx:
                # From FACT INVALIDATION CANDIDATES (adjust index by offset)
                invalidation_candidates.append(existing_edges[idx - invalidation_idx_offset])

    # Bulk ingestion can list the same edge at two indices. Match by UUID so
    # a duplicate label cannot discard the new fact when the old one is contradicted.
    contradicted_uuids = {edge.uuid for edge in invalidation_candidates}
    overlap = {idx for idx in duplicate_fact_ids if related_edges[idx].uuid in contradicted_uuids}
    if overlap:
        logger.warning(
            'LLM listed related fact idx %s as both duplicate and contradicted; '
            'keeping the contradiction so the new fact is stored',
            sorted(overlap),
        )
        duplicate_fact_ids = [idx for idx in duplicate_fact_ids if idx not in overlap]

    return EdgeDecision(
        duplicates=[related_edges[idx] for idx in duplicate_fact_ids],
        contradicted=invalidation_candidates,
        started_at=start,
    )


async def _extract_edge_attributes(
    edge: EntityEdge,
    edge_model: type[BaseModel],
    episode: EpisodicNode,
    clients: GraphitiClients,
) -> None:
    edge_attributes_context = {
        'fact': edge.fact,
        'reference_time': episode.valid_at if episode is not None else None,
        'existing_attributes': edge.attributes,
    }
    edge_attributes_response = await generate_prompt_response(
        clients,
        'extract_edges.extract_attributes',
        edge_attributes_context,
        response_model=edge_model,  # type: ignore
        model_size=ModelSize.small,
        attribute_extraction=True,
    )
    merged, _ = apply_capped_attributes(
        edge_attributes_response,
        edge_model,
        edge.attributes,
        merge_mode='replace',
        prompt_name='extract_edges.extract_attributes',
        entity_uuid=edge.uuid,
        group_id=edge.group_id,
    )
    edge.attributes = merged


async def _dedupe_extracted_edge(
    extracted_edge: EntityEdge,
    related_edges: list[EntityEdge],
    existing_edges: list[EntityEdge],
    episode: EpisodicNode,
    edge_type_candidates: dict[str, type[BaseModel]] | None = None,
    *,
    clients: GraphitiClients,
) -> tuple[EntityEdge, list[EntityEdge], list[EntityEdge] | None]:
    """Deduplicate an extracted edge and gather the edges it might contradict.

    Stops before contradiction so the caller can apply temporal invalidation after
    the edge is dated.
    Returns (resolved_edge, duplicate_edges, invalidation_candidates). Candidates is
    None when the edge took an early return and must skip contradiction entirely;
    an empty list would instead mean "no candidates, but still run the checks".

    Parameters
    ----------
    extracted_edge : EntityEdge
        Newly extracted edge whose canonical representation is being resolved.
    related_edges : list[EntityEdge]
        Candidate edges with identical endpoints used for duplicate detection.
    existing_edges : list[EntityEdge]
        Broader set of edges evaluated for contradiction / invalidation.
    episode : EpisodicNode
        Episode providing content context when extracting edge attributes.
    edge_type_candidates : dict[str, type[BaseModel]] | None
        Custom edge types permitted for the current source/target signature.
    clients : GraphitiClients
        The clients used for prompt generation and graph access.
    Returns
    -------
    tuple[EntityEdge, list[EntityEdge], list[EntityEdge] | None]
        The resolved edge, duplicates, and invalidation candidates or None.
    """

    def append_episode_provenance(resolved_edge: EntityEdge) -> None:
        for episode_uuid in [*extracted_edge.episodes, episode.uuid]:
            if episode_uuid not in resolved_edge.episodes:
                resolved_edge.episodes.append(episode_uuid)

    # Nothing to compare against, so there is no duplicate and nothing to contradict.
    if len(related_edges) == 0 and len(existing_edges) == 0:
        # Still extract custom attributes and timestamps even when no dedup needed
        edge_model = edge_type_candidates.get(extracted_edge.name) if edge_type_candidates else None
        if edge_model is not None and len(edge_model.model_fields) != 0:
            await _extract_edge_attributes(extracted_edge, edge_model, episode, clients)

        await _extract_edge_timestamps(extracted_edge, episode, clients=clients)

        if extracted_edge.invalid_at is not None and extracted_edge.expired_at is None:
            extracted_edge.expired_at = utc_now()
        return extracted_edge, [], None

    needs_dates = (
        extracted_edge.valid_at is None
        and extracted_edge.invalid_at is None
        and any(edge.invalid_at is not None for edge in related_edges)
    )
    if needs_dates:
        await _extract_edge_timestamps(extracted_edge, episode, clients=clients)

    decision = await decide_edge_against_candidates(
        extracted_edge, related_edges, existing_edges, clients=clients
    )

    # Fast path: the fact text and endpoints already exist verbatim, so reuse the matching edge.
    if decision.exact_match is not None:
        resolved = decision.exact_match
        append_episode_provenance(resolved)
        return resolved, [], None

    resolved_edge = extracted_edge
    for duplicate_edge in decision.duplicates:
        resolved_edge = duplicate_edge
        break

    if decision.duplicates:
        append_episode_provenance(resolved_edge)

    invalidation_candidates: list[EntityEdge] = decision.contradicted

    # Only extract structured attributes if the edge's relation_type matches an allowed custom type
    # AND the edge model exists for this node pair signature
    edge_model = edge_type_candidates.get(resolved_edge.name) if edge_type_candidates else None
    if edge_model is not None and len(edge_model.model_fields) != 0:
        await _extract_edge_attributes(resolved_edge, edge_model, episode, clients)
    elif edge_type_candidates is not None:
        # Schema map was supplied but this relation has no model. Clear
        # attributes that belong to a prior schema. Do not wipe when the
        # caller omitted the map: add_triplet puts caller attributes on the
        # edge and never passes edge_type_candidates.
        resolved_edge.attributes = {}

    # Extract timestamps for new edges (duplicated edges retain their existing timestamps)
    if resolved_edge.uuid == extracted_edge.uuid and not needs_dates:
        await _extract_edge_timestamps(resolved_edge, episode, clients=clients)

    end = time()
    logger.debug(
        f'Resolved Edge: {extracted_edge.uuid} -> {resolved_edge.uuid}, '
        f'in {(end - decision.started_at) * 1000} ms'
    )

    return resolved_edge, decision.duplicates, invalidation_candidates
