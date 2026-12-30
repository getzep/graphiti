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
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode
from graphiti_core.search.search_utils import (
    DEFAULT_MIN_SCORE,
    DEFAULT_MMR_LAMBDA,
    MAX_SEARCH_DEPTH,
)

DEFAULT_SEARCH_LIMIT = 10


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


@dataclass(frozen=True)
class _ScopeSearchSupport:
    methods: tuple[SearchMethod, ...]
    rerankers: tuple[Reranker, ...]


_SCOPE_SEARCH_SUPPORT: dict[SearchScope, _ScopeSearchSupport] = {
    SearchScope.edges: _ScopeSearchSupport(
        methods=(SearchMethod.bm25, SearchMethod.cosine_similarity, SearchMethod.bfs),
        rerankers=(
            Reranker.rrf,
            Reranker.mmr,
            Reranker.node_distance,
            Reranker.episode_mentions,
            Reranker.cross_encoder,
        ),
    ),
    SearchScope.nodes: _ScopeSearchSupport(
        methods=(SearchMethod.bm25, SearchMethod.cosine_similarity, SearchMethod.bfs),
        rerankers=(
            Reranker.rrf,
            Reranker.mmr,
            Reranker.node_distance,
            Reranker.episode_mentions,
            Reranker.cross_encoder,
        ),
    ),
    SearchScope.episodes: _ScopeSearchSupport(
        methods=(SearchMethod.bm25,),
        rerankers=(Reranker.rrf, Reranker.cross_encoder),
    ),
    SearchScope.communities: _ScopeSearchSupport(
        methods=(SearchMethod.bm25, SearchMethod.cosine_similarity),
        rerankers=(Reranker.rrf, Reranker.mmr, Reranker.cross_encoder),
    ),
}


class _LayerSearchConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    scope: ClassVar[SearchScope]
    search_methods: list[SearchMethod]
    reranker: Reranker = Field(default=Reranker.rrf)

    @field_validator('search_methods', mode='before')
    @classmethod
    def validate_search_methods(cls, value: Any) -> Any:
        if not isinstance(value, Sequence) or isinstance(value, str):
            return value

        for method_value in value:
            try:
                method = SearchMethod(method_value)
            except (TypeError, ValueError):
                raise ValueError(
                    f'Search method {method_value!r} is not supported for the {cls.scope.value} scope'
                ) from None
            if method not in _SCOPE_SEARCH_SUPPORT[cls.scope].methods:
                raise ValueError(
                    f'Search method {method.value!r} is not supported for the {cls.scope.value} scope'
                )

        return value

    @field_validator('reranker', mode='before')
    @classmethod
    def validate_reranker(cls, value: Any) -> Any:
        try:
            reranker = Reranker(value)
        except (TypeError, ValueError):
            raise ValueError(
                f'Reranker {value!r} is not supported for the {cls.scope.value} scope'
            ) from None

        if reranker not in _SCOPE_SEARCH_SUPPORT[cls.scope].rerankers:
            raise ValueError(
                f'Reranker {reranker.value!r} is not supported for the {cls.scope.value} scope'
            )

        return value


class EdgeSearchConfig(_LayerSearchConfig):
    scope: ClassVar[SearchScope] = SearchScope.edges
    sim_min_score: float = Field(default=DEFAULT_MIN_SCORE)
    mmr_lambda: float = Field(default=DEFAULT_MMR_LAMBDA)
    bfs_max_depth: int = Field(default=MAX_SEARCH_DEPTH)


class NodeSearchConfig(_LayerSearchConfig):
    scope: ClassVar[SearchScope] = SearchScope.nodes
    sim_min_score: float = Field(default=DEFAULT_MIN_SCORE)
    mmr_lambda: float = Field(default=DEFAULT_MMR_LAMBDA)
    bfs_max_depth: int = Field(default=MAX_SEARCH_DEPTH)


class EpisodeSearchConfig(_LayerSearchConfig):
    scope: ClassVar[SearchScope] = SearchScope.episodes


class CommunitySearchConfig(_LayerSearchConfig):
    scope: ClassVar[SearchScope] = SearchScope.communities
    sim_min_score: float = Field(default=DEFAULT_MIN_SCORE)
    mmr_lambda: float = Field(default=DEFAULT_MMR_LAMBDA)


class SearchConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    edge_config: EdgeSearchConfig | None = Field(default=None)
    node_config: NodeSearchConfig | None = Field(default=None)
    episode_config: EpisodeSearchConfig | None = Field(default=None)
    community_config: CommunitySearchConfig | None = Field(default=None)
    limit: int = Field(default=DEFAULT_SEARCH_LIMIT)
    reranker_min_score: float = Field(default=0)


_SEARCH_CONFIG_TYPES: dict[SearchScope, type[BaseModel]] = {
    SearchScope.edges: EdgeSearchConfig,
    SearchScope.nodes: NodeSearchConfig,
    SearchScope.episodes: EpisodeSearchConfig,
    SearchScope.communities: CommunitySearchConfig,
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
            methods = [
                method
                for method in (SearchMethod.bm25, SearchMethod.cosine_similarity)
                if method in _SCOPE_SEARCH_SUPPORT[scope].methods
            ]
            if (
                scope in (SearchScope.edges, SearchScope.nodes)
                and bfs_origin_node_uuids
                and SearchMethod.bfs in _SCOPE_SEARCH_SUPPORT[scope].methods
            ):
                methods.append(SearchMethod.bfs)
            methods_by_scope[scope] = methods
    else:
        selected_methods = list(dict.fromkeys(SearchMethod(method) for method in search_methods))
        for method in selected_methods:
            if not any(method in _SCOPE_SEARCH_SUPPORT[scope].methods for scope in selected_scopes):
                raise ValueError(
                    f'Search method {method.value!r} is not supported by any selected scope'
                )

        for scope in selected_scopes:
            methods_by_scope[scope] = [
                method
                for method in selected_methods
                if method in _SCOPE_SEARCH_SUPPORT[scope].methods
            ]

    for scope, methods in methods_by_scope.items():
        if not methods:
            raise ValueError(f'No search methods are supported for scope {scope.value!r}')

    for scope in selected_scopes:
        if selected_reranker not in _SCOPE_SEARCH_SUPPORT[scope].rerankers:
            raise ValueError(
                f'Reranker {selected_reranker.value!r} is not supported for scope {scope.value!r}'
            )

    if selected_reranker is Reranker.node_distance and center_node_uuid is None:
        raise ValueError('center_node_uuid is required for the node_distance reranker')

    layer_configs: dict[SearchScope, _LAYER_SEARCH_CONFIGS] = {}
    for scope in selected_scopes:
        layer_config_data: dict[str, Any] = {
            'search_methods': methods_by_scope[scope],
            'reranker': selected_reranker,
        }
        if scope in (SearchScope.edges, SearchScope.nodes):
            layer_config_data.update(
                sim_min_score=sim_min_score,
                mmr_lambda=mmr_lambda,
                bfs_max_depth=bfs_max_depth,
            )
        elif scope is SearchScope.communities:
            layer_config_data.update(sim_min_score=sim_min_score, mmr_lambda=mmr_lambda)

        layer_config = _SEARCH_CONFIG_TYPES[scope].model_validate(layer_config_data)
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
    def merge(
        cls, results_list: list['SearchResults'], limit: int | None = None
    ) -> 'SearchResults':
        """
        Merge multiple SearchResults objects into a single SearchResults object.

        When reranker scores are present, items are sorted by score descending.
        Duplicate UUIDs across partitions keep the highest score. An optional
        ``limit`` caps each result list after merge (multi-group search).

        Parameters
        ----------
        results_list : list[SearchResults]
            List of SearchResults objects to merge
        limit : int | None
            Optional cap applied to each merged item list after ranking

        Returns
        -------
        SearchResults
            A single SearchResults object containing all results
        """
        if not results_list:
            return cls()

        def _merge_scored(items_lists: list, scores_lists: list) -> tuple[list, list[float]]:
            has_any_scores = any(bool(s) for s in scores_lists)
            best: dict[str, tuple[object, float | None]] = {}
            order: list[str] = []
            for items, scores in zip(items_lists, scores_lists, strict=False):
                for i, item in enumerate(items):
                    score: float | None = scores[i] if i < len(scores) else None
                    uuid = getattr(item, 'uuid', None)
                    key = uuid if uuid is not None else f'__idx_{id(item)}'
                    if key not in best:
                        order.append(key)
                        best[key] = (item, score)
                    else:
                        prev = best[key][1]
                        if score is not None and (prev is None or score > prev):
                            best[key] = (item, score)

            if has_any_scores:
                paired = sorted(
                    best.values(),
                    key=lambda x: (x[1] is not None, x[1] if x[1] is not None else float('-inf')),
                    reverse=True,
                )
            else:
                paired = [best[k] for k in order]

            if limit is not None:
                paired = paired[:limit]

            out_items = [p[0] for p in paired]
            if not has_any_scores:
                return out_items, []
            return out_items, [float('-inf') if p[1] is None else p[1] for p in paired]

        nodes, node_scores = _merge_scored(
            [r.nodes for r in results_list],
            [r.node_reranker_scores for r in results_list],
        )
        edges, edge_scores = _merge_scored(
            [r.edges for r in results_list],
            [r.edge_reranker_scores for r in results_list],
        )
        episodes, episode_scores = _merge_scored(
            [r.episodes for r in results_list],
            [r.episode_reranker_scores for r in results_list],
        )
        communities, community_scores = _merge_scored(
            [r.communities for r in results_list],
            [r.community_reranker_scores for r in results_list],
        )

        return cls(
            nodes=nodes,
            node_reranker_scores=node_scores,
            edges=edges,
            edge_reranker_scores=edge_scores,
            episodes=episodes,
            episode_reranker_scores=episode_scores,
            communities=communities,
            community_reranker_scores=community_scores,
        )
