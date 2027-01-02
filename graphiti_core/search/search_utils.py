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
from collections import defaultdict
from time import time

import numpy as np
from numpy.typing import NDArray

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.helpers import (
    normalize_l2,
)
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodicNode,
)
from graphiti_core.search.search_filters import (
    SearchFilters,
)
from graphiti_core.search.search_utils_helpers import (
    DEFAULT_MIN_SCORE,
    RELEVANT_SCHEMA_LIMIT,
)
from graphiti_core.search.search_utils_helpers import (
    MAX_QUERY_LENGTH as MAX_QUERY_LENGTH,
)
from graphiti_core.search.search_utils_helpers import (
    fulltext_query as fulltext_query,
)

logger = logging.getLogger(__name__)

DEFAULT_MMR_LAMBDA = 0.5
MAX_SEARCH_DEPTH = 3


async def get_mentioned_nodes(
    driver: GraphDriver, episodes: list[EpisodicNode]
) -> list[EntityNode]:
    return await driver.graph_ops.get_mentioned_nodes(driver, episodes)


async def get_communities_by_nodes(
    driver: GraphDriver, nodes: list[EntityNode]
) -> list[CommunityNode]:
    return await driver.graph_ops.get_communities_by_nodes(driver, nodes)


async def edge_fulltext_search(
    driver: GraphDriver,
    query: str,
    search_filter: SearchFilters,
    group_ids: list[str] | None = None,
    limit=RELEVANT_SCHEMA_LIMIT,
) -> list[EntityEdge]:
    return await driver.search_ops.edge_fulltext_search(
        driver,
        query,
        search_filter,
        group_ids,
        limit,
    )


async def edge_similarity_search(
    driver: GraphDriver,
    search_vector: list[float],
    search_filter: SearchFilters,
    group_ids: list[str] | None = None,
    limit: int = RELEVANT_SCHEMA_LIMIT,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[EntityEdge]:
    return await driver.search_ops.edge_similarity_search(
        driver,
        search_vector,
        search_filter,
        group_ids,
        limit,
        min_score,
    )


async def edge_bfs_search(
    driver: GraphDriver,
    bfs_origin_node_uuids: list[str] | None,
    bfs_max_depth: int,
    search_filter: SearchFilters,
    group_ids: list[str] | None = None,
    limit: int = RELEVANT_SCHEMA_LIMIT,
) -> list[EntityEdge]:
    return await driver.search_ops.edge_bfs_search(
        driver,
        bfs_origin_node_uuids,
        bfs_max_depth,
        search_filter,
        group_ids,
        limit,
    )


async def node_fulltext_search(
    driver: GraphDriver,
    query: str,
    search_filter: SearchFilters,
    group_ids: list[str] | None = None,
    limit=RELEVANT_SCHEMA_LIMIT,
) -> list[EntityNode]:
    return await driver.search_ops.node_fulltext_search(
        driver,
        query,
        search_filter,
        group_ids,
        limit,
    )


async def node_similarity_search(
    driver: GraphDriver,
    search_vector: list[float],
    search_filter: SearchFilters,
    group_ids: list[str] | None = None,
    limit=RELEVANT_SCHEMA_LIMIT,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[EntityNode]:
    return await driver.search_ops.node_similarity_search(
        driver,
        search_vector,
        search_filter,
        group_ids,
        limit,
        min_score,
    )


async def node_bfs_search(
    driver: GraphDriver,
    bfs_origin_node_uuids: list[str] | None,
    search_filter: SearchFilters,
    bfs_max_depth: int,
    group_ids: list[str] | None = None,
    limit: int = RELEVANT_SCHEMA_LIMIT,
) -> list[EntityNode]:
    return await driver.search_ops.node_bfs_search(
        driver,
        bfs_origin_node_uuids,
        search_filter,
        bfs_max_depth,
        group_ids,
        limit,
    )


async def episode_fulltext_search(
    driver: GraphDriver,
    query: str,
    group_ids: list[str] | None = None,
    limit=RELEVANT_SCHEMA_LIMIT,
) -> list[EpisodicNode]:
    return await driver.search_ops.episode_fulltext_search(
        driver,
        query,
        group_ids,
        limit,
    )


async def community_fulltext_search(
    driver: GraphDriver,
    query: str,
    group_ids: list[str] | None = None,
    limit=RELEVANT_SCHEMA_LIMIT,
) -> list[CommunityNode]:
    return await driver.search_ops.community_fulltext_search(
        driver,
        query,
        group_ids,
        limit,
    )


async def community_similarity_search(
    driver: GraphDriver,
    search_vector: list[float],
    group_ids: list[str] | None = None,
    limit=RELEVANT_SCHEMA_LIMIT,
    min_score=DEFAULT_MIN_SCORE,
) -> list[CommunityNode]:
    return await driver.search_ops.community_similarity_search(
        driver,
        search_vector,
        group_ids,
        limit,
        min_score,
    )


def rrf(
    results: list[list[str]], rank_const=1, min_score: float = 0
) -> tuple[list[str], list[float]]:
    """Combine ranked UUID lists with reciprocal rank fusion.

    The default rank constant, ``k``, is 1.
    """
    scores: dict[str, float] = defaultdict(float)
    for result in results:
        for i, uuid in enumerate(result):
            scores[uuid] += 1 / (i + rank_const)

    scored_uuids = [term for term in scores.items()]
    scored_uuids.sort(reverse=True, key=lambda term: term[1])

    sorted_uuids = [term[0] for term in scored_uuids]

    return [uuid for uuid in sorted_uuids if scores[uuid] >= min_score], [
        scores[uuid] for uuid in sorted_uuids if scores[uuid] >= min_score
    ]


async def node_distance_reranker(
    driver: GraphDriver,
    node_uuids: list[str],
    center_node_uuid: str,
    min_score: float = 0,
) -> tuple[list[str], list[float]]:
    """Rerank candidate nodes with the center-neighbor method.

    The fallback gives the center node score 10 when it is a candidate, direct
    neighbors score 1, and other candidates score 0. It sorts by score and applies
    ``min_score``.
    """
    # filter out node_uuid center node node uuid
    filtered_uuids = list(filter(lambda node_uuid: node_uuid != center_node_uuid, node_uuids))
    scores: dict[str, float] = {center_node_uuid: 0.0}

    # Find direct neighbors of the center node
    results = await driver.search_ops.get_node_distance_records(
        driver, filtered_uuids, center_node_uuid
    )

    for result in results:
        uuid = result['uuid']
        score = result['score']
        scores[uuid] = score

    for uuid in filtered_uuids:
        if uuid not in scores:
            scores[uuid] = float('inf')

    # Rank direct neighbors before other candidates.
    filtered_uuids.sort(key=lambda cur_uuid: scores[cur_uuid])

    # add back in filtered center uuid if it was filtered out
    if center_node_uuid in node_uuids:
        scores[center_node_uuid] = 0.1
        filtered_uuids = [center_node_uuid] + filtered_uuids

    return [uuid for uuid in filtered_uuids if (1 / scores[uuid]) >= min_score], [
        1 / scores[uuid] for uuid in filtered_uuids if (1 / scores[uuid]) >= min_score
    ]


async def episode_mentions_reranker(
    driver: GraphDriver, node_uuids: list[list[str]], min_score: float = 0
) -> tuple[list[str], list[float]]:
    # use rrf as a preliminary ranker
    sorted_uuids, _ = rrf(node_uuids)
    scores: dict[str, float] = {}

    # Count episode mentions for each node
    results = await driver.search_ops.get_episode_mention_counts(driver, sorted_uuids)

    for result in results:
        scores[result['uuid']] = result['score']

    for uuid in sorted_uuids:
        if uuid not in scores:
            # Node has no MENTIONS edges at all - treat as zero mentions so it
            # ranks last (descending sort below) and is excluded by any
            # Nodes with no MENTIONS edge score 0.
            scores[uuid] = 0

    # Sort by mention count in descending order.
    sorted_uuids.sort(key=lambda cur_uuid: scores[cur_uuid], reverse=True)

    return [uuid for uuid in sorted_uuids if scores[uuid] >= min_score], [
        scores[uuid] for uuid in sorted_uuids if scores[uuid] >= min_score
    ]


def maximal_marginal_relevance(
    query_vector: list[float],
    candidates: dict[str, list[float]],
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    min_score: float = -2.0,
) -> tuple[list[str], list[float]]:
    """Greedily rank candidates against already selected results.

    Scores are measured at selection time and returned in selection order.
    Ties preserve candidate input order, including the initial tie when lambda is zero.
    Redundancy updates use linear workspace without a pairwise similarity matrix.
    """
    start = time()
    query_array = np.array(query_vector)
    candidate_arrays: dict[str, NDArray] = {}
    for uuid, embedding in candidates.items():
        candidate_arrays[uuid] = normalize_l2(embedding)

    uuids: list[str] = list(candidate_arrays.keys())

    relevance = np.array([np.dot(query_array, candidate_arrays[uuid]) for uuid in uuids])
    redundancy = np.zeros(len(uuids))
    remaining = list(range(len(uuids)))
    selected_uuids: list[str] = []
    selected_scores: list[float] = []

    while remaining:
        scores = mmr_lambda * relevance[remaining] + (mmr_lambda - 1) * redundancy[remaining]
        best = int(np.argmax(scores))
        score = float(scores[best])
        if not (score >= min_score):
            break

        selected = remaining.pop(best)
        selected_uuids.append(uuids[selected])
        selected_scores.append(score)
        similarities = np.array(
            [
                np.dot(candidate_arrays[uuids[index]], candidate_arrays[uuids[selected]])
                for index in remaining
            ]
        )
        if len(selected_uuids) == 1:
            # Negative similarities are valid: only the empty selection has zero redundancy.
            redundancy[remaining] = similarities
        else:
            redundancy[remaining] = np.maximum(redundancy[remaining], similarities)

    end = time()
    logger.debug(f'Completed MMR reranking in {(end - start) * 1000} ms')

    return selected_uuids, selected_scores


async def get_embeddings_for_nodes(
    driver: GraphDriver, nodes: list[EntityNode]
) -> dict[str, list[float]]:
    return await driver.search_ops.get_embeddings_for_nodes(driver, nodes)


async def get_embeddings_for_communities(
    driver: GraphDriver, communities: list[CommunityNode]
) -> dict[str, list[float]]:
    return await driver.search_ops.get_embeddings_for_communities(driver, communities)


async def get_embeddings_for_edges(
    driver: GraphDriver, edges: list[EntityEdge]
) -> dict[str, list[float]]:
    return await driver.search_ops.get_embeddings_for_edges(driver, edges)
