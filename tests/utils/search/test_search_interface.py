from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from graphiti_core.graphiti import Graphiti
from graphiti_core.search.search_config import (
    CommunitySearchMethod,
    EdgeSearchMethod,
    EpisodeSearchMethod,
    NodeSearchMethod,
    Reranker,
    SearchConfig,
    SearchMethod,
    SearchResults,
    SearchScope,
    build_search_config,
)
from graphiti_core.search.search_config_recipes import (
    COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
    EDGE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_filters import SearchFilters


@pytest.mark.parametrize(
    ('scope', 'expected_methods'),
    [
        (SearchScope.edges, [EdgeSearchMethod.bm25, EdgeSearchMethod.cosine_similarity]),
        (SearchScope.nodes, [NodeSearchMethod.bm25, NodeSearchMethod.cosine_similarity]),
        (SearchScope.episodes, [EpisodeSearchMethod.bm25]),
        (
            SearchScope.communities,
            [CommunitySearchMethod.bm25, CommunitySearchMethod.cosine_similarity],
        ),
    ],
)
def test_build_search_config_defaults_per_scope(scope, expected_methods):
    config = build_search_config(scopes=[scope])
    layer_configs = {
        SearchScope.edges: config.edge_config,
        SearchScope.nodes: config.node_config,
        SearchScope.episodes: config.episode_config,
        SearchScope.communities: config.community_config,
    }
    layer_config = layer_configs[scope]

    assert layer_config is not None
    assert layer_config.search_methods == expected_methods
    assert layer_config.reranker.name == 'rrf'
    assert config.limit == 10


def test_build_search_config_adds_bfs_for_edge_and_node_defaults():
    config = build_search_config(
        scopes=[SearchScope.edges, SearchScope.nodes],
        bfs_origin_node_uuids=['origin'],
    )

    assert config.edge_config is not None
    assert config.edge_config.search_methods == [
        EdgeSearchMethod.bm25,
        EdgeSearchMethod.cosine_similarity,
        EdgeSearchMethod.bfs,
    ]
    assert config.node_config is not None
    assert config.node_config.search_methods == [
        NodeSearchMethod.bm25,
        NodeSearchMethod.cosine_similarity,
        NodeSearchMethod.bfs,
    ]


def test_build_search_config_subsets_explicit_methods_per_scope():
    config = build_search_config(
        scopes=[
            SearchScope.edges,
            SearchScope.nodes,
            SearchScope.episodes,
            SearchScope.communities,
        ],
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity, SearchMethod.bfs],
        reranker=Reranker.cross_encoder,
    )

    assert config.edge_config is not None
    assert config.edge_config.search_methods == [
        EdgeSearchMethod.bm25,
        EdgeSearchMethod.cosine_similarity,
        EdgeSearchMethod.bfs,
    ]
    assert config.node_config is not None
    assert config.node_config.search_methods == [
        NodeSearchMethod.bm25,
        NodeSearchMethod.cosine_similarity,
        NodeSearchMethod.bfs,
    ]
    assert config.episode_config is not None
    assert config.episode_config.search_methods == [EpisodeSearchMethod.bm25]
    assert config.community_config is not None
    assert config.community_config.search_methods == [
        CommunitySearchMethod.bm25,
        CommunitySearchMethod.cosine_similarity,
    ]


def test_build_search_config_validates_methods_for_all_scopes():
    with pytest.raises(ValueError, match='not supported by any selected scope'):
        build_search_config(scopes=[SearchScope.episodes], search_methods=[SearchMethod.bfs])

    with pytest.raises(ValueError, match="scope 'episodes'"):
        build_search_config(
            scopes=[SearchScope.edges, SearchScope.episodes],
            search_methods=[SearchMethod.cosine_similarity],
        )

    with pytest.raises(ValueError, match="scope 'edges'"):
        build_search_config(scopes=[SearchScope.edges], search_methods=[])


def test_build_search_config_validates_reranker_scope_support():
    with pytest.raises(ValueError, match="Reranker 'mmr'.*scope 'episodes'"):
        build_search_config(scopes=[SearchScope.episodes], reranker=Reranker.mmr)

    with pytest.raises(ValueError, match="Reranker 'node_distance'.*scope 'episodes'"):
        build_search_config(
            scopes=[SearchScope.episodes],
            reranker=Reranker.node_distance,
            center_node_uuid='center',
        )


def test_build_search_config_validates_required_values():
    with pytest.raises(ValueError, match='At least one search scope'):
        build_search_config(scopes=[])

    with pytest.raises(ValueError, match='limit must be at least 1'):
        build_search_config(scopes=[SearchScope.edges], limit=0)

    with pytest.raises(ValueError, match='center_node_uuid is required'):
        build_search_config(scopes=[SearchScope.edges], reranker=Reranker.node_distance)

    with pytest.raises(ValueError):
        build_search_config(scopes=['invalid'])

    with pytest.raises(ValueError):
        build_search_config(scopes=[SearchScope.edges], search_methods=['invalid'])

    with pytest.raises(ValueError):
        build_search_config(scopes=[SearchScope.edges], reranker='invalid')


def test_build_search_config_coerces_strings_and_deduplicates_scopes():
    config = build_search_config(
        scopes=['nodes', SearchScope.nodes],
        search_methods=['bm25', 'breadth_first_search'],
        reranker='rrf',
    )

    assert config.edge_config is None
    assert config.node_config is not None
    assert config.node_config.search_methods == [NodeSearchMethod.bm25, NodeSearchMethod.bfs]


def test_build_search_config_matches_edge_hybrid_rrf_recipe():
    config = build_search_config(
        scopes=[SearchScope.edges],
        search_methods=None,
        reranker=Reranker.rrf,
    )

    assert config == EDGE_HYBRID_SEARCH_RRF


def test_build_search_config_matches_combined_cross_encoder_recipe():
    config = build_search_config(
        scopes=[
            SearchScope.edges,
            SearchScope.nodes,
            SearchScope.episodes,
            SearchScope.communities,
        ],
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity, SearchMethod.bfs],
        reranker=Reranker.cross_encoder,
    )

    assert config == COMBINED_HYBRID_SEARCH_CROSS_ENCODER


def test_build_search_config_returns_independent_configs():
    first = build_search_config(scopes=[SearchScope.edges])
    assert first.edge_config is not None
    first.edge_config.search_methods.clear()

    second = build_search_config(scopes=[SearchScope.edges])

    assert second.edge_config is not None
    assert second.edge_config.search_methods == [
        EdgeSearchMethod.bm25,
        EdgeSearchMethod.cosine_similarity,
    ]
    assert first is not second


@pytest.mark.asyncio
async def test_graphiti_search_builds_config_and_calls_low_level_search():
    client = Graphiti.__new__(Graphiti)
    client.clients = SimpleNamespace(driver=SimpleNamespace(provider=None))
    expected_results = SearchResults()
    search_filters = SearchFilters()

    with patch(
        'graphiti_core.graphiti.search',
        new_callable=AsyncMock,
        return_value=expected_results,
    ) as low_level_search:
        results = await client.search(
            'query',
            group_ids=['tenant'],
            scope=['edges', 'episodes'],
            search_methods=['bm25', 'cosine_similarity'],
            reranker='rrf',
            limit=7,
            search_filters=search_filters,
            center_node_uuid='center',
            bfs_origin_node_uuids=['origin'],
            mmr_lambda=0.3,
            bfs_max_depth=4,
            sim_min_score=0.7,
            reranker_min_score=0.2,
            query_vector=[0.1, 0.2],
        )

    assert results is expected_results
    args, kwargs = low_level_search.await_args
    assert args[:3] == (client.clients, 'query', ['tenant'])
    assert isinstance(args[3], SearchConfig)
    assert args[3].edge_config is not None
    assert args[3].edge_config.search_methods == [
        EdgeSearchMethod.bm25,
        EdgeSearchMethod.cosine_similarity,
    ]
    assert args[3].edge_config.mmr_lambda == 0.3
    assert args[3].edge_config.sim_min_score == 0.7
    assert args[3].edge_config.bfs_max_depth == 4
    assert args[3].episode_config is not None
    assert args[3].episode_config.search_methods == [EpisodeSearchMethod.bm25]
    assert args[3].limit == 7
    assert args[3].reranker_min_score == 0.2
    assert args[4] is search_filters
    assert args[5] == 'center'
    assert kwargs == {
        'bfs_origin_node_uuids': ['origin'],
        'query_vector': [0.1, 0.2],
        'driver': None,
    }


@pytest.mark.asyncio
async def test_graphiti_search_requires_group_ids():
    client = Graphiti.__new__(Graphiti)
    client.clients = SimpleNamespace(driver=SimpleNamespace(provider=None))

    with pytest.raises(TypeError):
        await client.search('query')

    with pytest.raises(ValueError, match='at least one non-empty'):
        await client.search('query', group_ids=[])

    with pytest.raises(ValueError, match='empty strings'):
        await client.search('query', group_ids=[''])

    with pytest.raises(ValueError, match='empty strings'):
        await client.search('query', group_ids=['tenant', ''])


@pytest.mark.asyncio
async def test_graphiti_search_accepts_a_single_scope_string():
    client = Graphiti.__new__(Graphiti)
    client.clients = SimpleNamespace(driver=SimpleNamespace(provider=None))

    with patch(
        'graphiti_core.graphiti.search',
        new_callable=AsyncMock,
        return_value=SearchResults(),
    ) as low_level_search:
        await client.search('query', group_ids=['tenant'], scope='nodes')

    config = low_level_search.await_args.args[3]
    assert config.edge_config is None
    assert config.node_config is not None
