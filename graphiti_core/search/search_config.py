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

from collections.abc import Sequence
from enum import Enum
from typing import cast

from pydantic import BaseModel, Field

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.search.search_utils import (
    DEFAULT_MIN_SCORE,
    DEFAULT_MMR_LAMBDA,
    MAX_SEARCH_DEPTH,
)

DEFAULT_SEARCH_LIMIT = 10


class EdgeSearchMethod(Enum):
    cosine_similarity = 'cosine_similarity'
    bm25 = 'bm25'
    bfs = 'breadth_first_search'


class NodeSearchMethod(Enum):
    cosine_similarity = 'cosine_similarity'
    bm25 = 'bm25'
    bfs = 'breadth_first_search'


class EpisodeSearchMethod(Enum):
    bm25 = 'bm25'


class CommunitySearchMethod(Enum):
    cosine_similarity = 'cosine_similarity'
    bm25 = 'bm25'


class SearchScope(str, Enum):
    edges = 'edges'
    nodes = 'nodes'
    episodes = 'episodes'
    communities = 'communities'


class SearchMethod(str, Enum):
    bm25 = 'bm25'
    cosine_similarity = 'cosine_similarity'
    bfs = 'breadth_first_search'


class Reranker(str, Enum):
    rrf = 'rrf'
    mmr = 'mmr'
    node_distance = 'node_distance'
    episode_mentions = 'episode_mentions'
    cross_encoder = 'cross_encoder'


class EdgeReranker(Enum):
    rrf = 'reciprocal_rank_fusion'
    node_distance = 'node_distance'
    episode_mentions = 'episode_mentions'
    mmr = 'mmr'
    cross_encoder = 'cross_encoder'


class NodeReranker(Enum):
    rrf = 'reciprocal_rank_fusion'
    node_distance = 'node_distance'
    episode_mentions = 'episode_mentions'
    mmr = 'mmr'
    cross_encoder = 'cross_encoder'


class EpisodeReranker(Enum):
    rrf = 'reciprocal_rank_fusion'
    cross_encoder = 'cross_encoder'


class CommunityReranker(Enum):
    rrf = 'reciprocal_rank_fusion'
    mmr = 'mmr'
    cross_encoder = 'cross_encoder'


class EdgeSearchConfig(BaseModel):
    search_methods: list[EdgeSearchMethod]
    reranker: EdgeReranker = Field(default=EdgeReranker.rrf)
    sim_min_score: float = Field(default=DEFAULT_MIN_SCORE)
    mmr_lambda: float = Field(default=DEFAULT_MMR_LAMBDA)
    bfs_max_depth: int = Field(default=MAX_SEARCH_DEPTH)


class NodeSearchConfig(BaseModel):
    search_methods: list[NodeSearchMethod]
    reranker: NodeReranker = Field(default=NodeReranker.rrf)
    sim_min_score: float = Field(default=DEFAULT_MIN_SCORE)
    mmr_lambda: float = Field(default=DEFAULT_MMR_LAMBDA)
    bfs_max_depth: int = Field(default=MAX_SEARCH_DEPTH)


class EpisodeSearchConfig(BaseModel):
    search_methods: list[EpisodeSearchMethod]
    reranker: EpisodeReranker = Field(default=EpisodeReranker.rrf)
    sim_min_score: float = Field(default=DEFAULT_MIN_SCORE)
    mmr_lambda: float = Field(default=DEFAULT_MMR_LAMBDA)
    bfs_max_depth: int = Field(default=MAX_SEARCH_DEPTH)


class CommunitySearchConfig(BaseModel):
    search_methods: list[CommunitySearchMethod]
    reranker: CommunityReranker = Field(default=CommunityReranker.rrf)
    sim_min_score: float = Field(default=DEFAULT_MIN_SCORE)
    mmr_lambda: float = Field(default=DEFAULT_MMR_LAMBDA)
    bfs_max_depth: int = Field(default=MAX_SEARCH_DEPTH)


class SearchConfig(BaseModel):
    edge_config: EdgeSearchConfig | None = Field(default=None)
    node_config: NodeSearchConfig | None = Field(default=None)
    episode_config: EpisodeSearchConfig | None = Field(default=None)
    community_config: CommunitySearchConfig | None = Field(default=None)
    limit: int = Field(default=DEFAULT_SEARCH_LIMIT)
    reranker_min_score: float = Field(default=0)


_SCOPE_CONFIG_TYPES: dict[SearchScope, tuple[type[Enum], type[Enum], type[BaseModel]]] = {
    SearchScope.edges: (EdgeSearchMethod, EdgeReranker, EdgeSearchConfig),
    SearchScope.nodes: (NodeSearchMethod, NodeReranker, NodeSearchConfig),
    SearchScope.episodes: (EpisodeSearchMethod, EpisodeReranker, EpisodeSearchConfig),
    SearchScope.communities: (
        CommunitySearchMethod,
        CommunityReranker,
        CommunitySearchConfig,
    ),
}

_LAYER_SEARCH_CONFIGS = (
    EdgeSearchConfig | NodeSearchConfig | EpisodeSearchConfig | CommunitySearchConfig
)


def build_search_config(
    *,
    scopes: Sequence[SearchScope | str],
    search_methods: Sequence[SearchMethod | str] | None = None,
    reranker: Reranker | str = Reranker.rrf,
    limit: int = DEFAULT_SEARCH_LIMIT,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    sim_min_score: float = DEFAULT_MIN_SCORE,
    bfs_max_depth: int = MAX_SEARCH_DEPTH,
    reranker_min_score: float = 0,
    center_node_uuid: str | None = None,
    bfs_origin_node_uuids: list[str] | None = None,
) -> SearchConfig:
    """Build a low-level search configuration for the selected scopes.

    Parameters
    ----------
    scopes : Sequence[SearchScope | str]
        The scopes to search. Plain string values are also accepted.
    search_methods : Sequence[SearchMethod | str] | None, optional
        Search methods to use. Each scope uses the methods that its layer supports.
        When omitted, each scope uses its default methods.
    reranker : Reranker | str, optional
        The reranker to use for every selected scope.
    limit : int, optional
        The maximum number of results for each scope.
    mmr_lambda : float, optional
        The MMR diversity value for each selected scope.
    sim_min_score : float, optional
        The minimum similarity score for each selected scope.
    bfs_max_depth : int, optional
        The maximum BFS depth for each selected scope.
    reranker_min_score : float, optional
        The minimum score for reranked results.
    center_node_uuid : str | None, optional
        The center node UUID required by the node-distance reranker.
    bfs_origin_node_uuids : list[str] | None, optional
        The node UUIDs that start breadth-first search.

    Returns
    -------
    SearchConfig
        A new search configuration for the selected scopes.

    Raises
    ------
    ValueError
        If the scopes, methods, reranker, center node, or limit are invalid.
    """
    selected_scopes = list(dict.fromkeys(SearchScope(scope) for scope in scopes))
    if not selected_scopes:
        raise ValueError('At least one search scope is required')
    if limit < 1:
        raise ValueError('limit must be at least 1')

    selected_reranker = Reranker(reranker)

    methods_by_scope: dict[SearchScope, list[SearchMethod]] = {}
    if search_methods is None:
        for scope in selected_scopes:
            layer_search_method, _, _ = _SCOPE_CONFIG_TYPES[scope]
            supported_names = layer_search_method.__members__
            methods = [
                SearchMethod[name]
                for name in ('bm25', 'cosine_similarity')
                if name in supported_names
            ]
            if (
                scope in (SearchScope.edges, SearchScope.nodes)
                and bfs_origin_node_uuids
                and 'bfs' in supported_names
            ):
                methods.append(SearchMethod.bfs)
            methods_by_scope[scope] = methods
    else:
        selected_methods = list(dict.fromkeys(SearchMethod(method) for method in search_methods))
        for method in selected_methods:
            if not any(
                method.name in _SCOPE_CONFIG_TYPES[scope][0].__members__
                for scope in selected_scopes
            ):
                raise ValueError(
                    f'Search method {method.value!r} is not supported by any selected scope'
                )

        for scope in selected_scopes:
            layer_search_method, _, _ = _SCOPE_CONFIG_TYPES[scope]
            methods_by_scope[scope] = [
                method
                for method in selected_methods
                if method.name in layer_search_method.__members__
            ]

    for scope, methods in methods_by_scope.items():
        if not methods:
            raise ValueError(f'No search methods are supported for scope {scope.value!r}')

    for scope in selected_scopes:
        _, layer_reranker, _ = _SCOPE_CONFIG_TYPES[scope]
        if selected_reranker.name not in layer_reranker.__members__:
            raise ValueError(
                f'Reranker {selected_reranker.value!r} is not supported for scope {scope.value!r}'
            )

    if selected_reranker is Reranker.node_distance and center_node_uuid is None:
        raise ValueError('center_node_uuid is required for the node_distance reranker')

    layer_configs: dict[SearchScope, _LAYER_SEARCH_CONFIGS] = {}
    for scope in selected_scopes:
        layer_search_method, layer_reranker, config_type = _SCOPE_CONFIG_TYPES[scope]
        layer_config = config_type.model_validate(
            {
                'search_methods': [
                    layer_search_method.__members__[method.name]
                    for method in methods_by_scope[scope]
                ],
                'reranker': layer_reranker.__members__[selected_reranker.name],
                'mmr_lambda': mmr_lambda,
                'sim_min_score': sim_min_score,
                'bfs_max_depth': bfs_max_depth,
            }
        )
        layer_configs[scope] = cast(_LAYER_SEARCH_CONFIGS, layer_config)

    return SearchConfig(
        edge_config=cast(EdgeSearchConfig | None, layer_configs.get(SearchScope.edges)),
        node_config=cast(NodeSearchConfig | None, layer_configs.get(SearchScope.nodes)),
        episode_config=cast(EpisodeSearchConfig | None, layer_configs.get(SearchScope.episodes)),
        community_config=cast(
            CommunitySearchConfig | None, layer_configs.get(SearchScope.communities)
        ),
        limit=limit,
        reranker_min_score=reranker_min_score,
    )


class SearchResults(BaseModel):
    edges: list[EntityEdge] = Field(default_factory=list)
    edge_reranker_scores: list[float] = Field(default_factory=list)
    nodes: list[EntityNode] = Field(default_factory=list)
    node_reranker_scores: list[float] = Field(default_factory=list)
    episodes: list[EpisodicNode] = Field(default_factory=list)
    episode_reranker_scores: list[float] = Field(default_factory=list)
    communities: list[CommunityNode] = Field(default_factory=list)
    community_reranker_scores: list[float] = Field(default_factory=list)

    @classmethod
    def merge(cls, results_list: list['SearchResults']) -> 'SearchResults':
        """
        Merge multiple SearchResults objects into a single SearchResults object.

        Parameters
        ----------
        results_list : list[SearchResults]
            List of SearchResults objects to merge

        Returns
        -------
        SearchResults
            A single SearchResults object containing all results
        """
        if not results_list:
            return cls()

        merged = cls()
        for result in results_list:
            merged.edges.extend(result.edges)
            merged.edge_reranker_scores.extend(result.edge_reranker_scores)
            merged.nodes.extend(result.nodes)
            merged.node_reranker_scores.extend(result.node_reranker_scores)
            merged.episodes.extend(result.episodes)
            merged.episode_reranker_scores.extend(result.episode_reranker_scores)
            merged.communities.extend(result.communities)
            merged.community_reranker_scores.extend(result.community_reranker_scores)

        return merged
