from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import ValidationError

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.errors import GroupIdValidationError
from graphiti_core.search.search import search
from graphiti_core.search.search_config import (
    CommunitySearchConfig,
    EdgeSearchConfig,
    EpisodeSearchConfig,
    NodeSearchConfig,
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
from tests.graphiti_test_helpers import make_bare_graphiti


@pytest.mark.parametrize(
    ('scope', 'expected_methods'),
    [
        (SearchScope.edges, [SearchMethod.bm25, SearchMethod.cosine_similarity]),
        (SearchScope.nodes, [SearchMethod.bm25, SearchMethod.cosine_similarity]),
        (SearchScope.episodes, [SearchMethod.bm25]),
        (
            SearchScope.communities,
            [SearchMethod.bm25, SearchMethod.cosine_similarity],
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
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
        SearchMethod.bfs,
    ]
    assert config.node_config is not None
    assert config.node_config.search_methods == [
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
        SearchMethod.bfs,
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
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
        SearchMethod.bfs,
    ]
    assert config.node_config is not None
    assert config.node_config.search_methods == [
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
        SearchMethod.bfs,
    ]
    assert config.episode_config is not None
    assert config.episode_config.search_methods == [SearchMethod.bm25]
    assert config.community_config is not None
    assert config.community_config.search_methods == [
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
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


def test_search_config_rejects_non_positive_limit():
    # Direct construction (as in search_config_recipes) must enforce the same
    # limit >= 1 invariant as build_search_config; a negative limit would
    # slice reranked results from the tail and reach the database as a
    # negative LIMIT parameter.
    for limit in (0, -1):
        with pytest.raises(ValueError):
            SearchConfig(limit=limit)

    assert SearchConfig(limit=1).limit == 1
    assert SearchConfig().limit == 10


def test_build_search_config_coerces_strings_and_deduplicates_scopes():
    config = build_search_config(
        scopes=['nodes', SearchScope.nodes],
        search_methods=['bm25', 'breadth_first_search'],
        reranker='rrf',
    )

    assert config.edge_config is None
    assert config.node_config is not None
    assert config.node_config.search_methods == [SearchMethod.bm25, SearchMethod.bfs]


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

    second = build_search_config(scopes=[SearchScope.edges])

    assert second.edge_config is not None
    assert first is not second
    assert first.edge_config is not second.edge_config
    assert first.edge_config.search_methods is not second.edge_config.search_methods
    assert first.edge_config.search_methods == [
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
    ]
    assert second.edge_config.search_methods == [
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
    ]


def test_build_search_config_supports_edges_and_episodes_with_defaults():
    config = build_search_config(scopes=[SearchScope.edges, SearchScope.episodes])

    assert config.edge_config is not None
    assert config.episode_config is not None
    assert not hasattr(config.episode_config, 'sim_min_score')


@pytest.mark.asyncio
async def test_graphiti_search_builds_config_and_calls_low_level_search():
    client = make_bare_graphiti()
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
    assert args == (client.clients, 'query')
    config = kwargs['config']
    assert isinstance(config, SearchConfig)
    assert config.edge_config is not None
    assert config.edge_config.search_methods == [
        SearchMethod.bm25,
        SearchMethod.cosine_similarity,
    ]
    assert config.edge_config.mmr_lambda == 0.3
    assert config.edge_config.sim_min_score == 0.7
    assert config.edge_config.bfs_max_depth == 4
    assert config.episode_config is not None
    assert config.episode_config.search_methods == [SearchMethod.bm25]
    assert config.limit == 7
    assert config.reranker_min_score == 0.2
    assert kwargs == {
        'group_ids': ['tenant'],
        'config': config,
        'search_filter': search_filters,
        'center_node_uuid': 'center',
        'bfs_origin_node_uuids': ['origin'],
        'query_vector': [0.1, 0.2],
        'driver': None,
    }


@pytest.mark.asyncio
async def test_graphiti_search_requires_group_ids():
    client = make_bare_graphiti()
    client.clients = SimpleNamespace(driver=SimpleNamespace(provider=None))

    with pytest.raises(TypeError):
        await client.search('query')

    with pytest.raises(GroupIdValidationError):
        await client.search('query', group_ids=[])

    with pytest.raises(GroupIdValidationError):
        await client.search('query', group_ids=[''])

    with pytest.raises(GroupIdValidationError):
        await client.search('query', group_ids=['tenant', ''])


@pytest.mark.asyncio
async def test_graphiti_search_accepts_a_single_scope_string():
    client = make_bare_graphiti()
    client.clients = SimpleNamespace(driver=SimpleNamespace(provider=None))

    with patch(
        'graphiti_core.graphiti.search',
        new_callable=AsyncMock,
        return_value=SearchResults(),
    ) as low_level_search:
        await client.search('query', group_ids=['tenant'], scope='nodes')

    config = low_level_search.await_args.kwargs['config']
    assert config.edge_config is None
    assert config.node_config is not None


@pytest.mark.asyncio
async def test_graphiti_search_routes_falkordb_group():
    client = make_bare_graphiti()
    scoped_driver = object()
    driver = SimpleNamespace(
        provider=GraphProvider.FALKORDB,
        _database='default',
        clone=Mock(return_value=scoped_driver),
    )
    client.clients = SimpleNamespace(driver=driver)

    with patch(
        'graphiti_core.graphiti.search',
        new_callable=AsyncMock,
        return_value=SearchResults(),
    ) as low_level_search:
        await client.search('query', group_ids=['tenant'])

    driver.clone.assert_called_once_with(database='tenant')
    assert low_level_search.await_args.kwargs['driver'] is scoped_driver


@pytest.mark.parametrize(
    ('config_type', 'scope', 'unsupported_method', 'unsupported_reranker'),
    [
        (EdgeSearchConfig, 'edges', 'not_a_method', 'not_a_reranker'),
        (NodeSearchConfig, 'nodes', 'not_a_method', 'not_a_reranker'),
        (EpisodeSearchConfig, 'episodes', 'cosine_similarity', 'mmr'),
        (CommunitySearchConfig, 'communities', 'breadth_first_search', 'node_distance'),
    ],
)
def test_layer_search_configs_reject_unsupported_values(
    config_type,
    scope,
    unsupported_method,
    unsupported_reranker,
):
    with pytest.raises(ValidationError) as method_error:
        config_type(search_methods=[unsupported_method])
    assert scope in str(method_error.value)
    assert unsupported_method in str(method_error.value)

    with pytest.raises(ValidationError) as reranker_error:
        config_type(search_methods=['bm25'], reranker=unsupported_reranker)
    assert scope in str(reranker_error.value)
    assert unsupported_reranker in str(reranker_error.value)


@pytest.mark.parametrize(
    ('config_type', 'method', 'reranker'),
    [
        (EdgeSearchConfig, 'bm25', 'rrf'),
        (NodeSearchConfig, 'breadth_first_search', 'node_distance'),
        (EpisodeSearchConfig, 'bm25', 'cross_encoder'),
        (CommunitySearchConfig, 'cosine_similarity', 'mmr'),
    ],
)
def test_layer_search_configs_coerce_strings_to_enums(config_type, method, reranker):
    config = config_type(search_methods=[method], reranker=reranker)

    assert config.search_methods == [SearchMethod(method)]
    assert config.reranker is Reranker(reranker)


def test_layer_search_configs_forbid_unsupported_fields():
    with pytest.raises(ValidationError):
        EpisodeSearchConfig(search_methods=['bm25'], sim_min_score=0.5)

    with pytest.raises(ValidationError):
        CommunitySearchConfig(search_methods=['bm25'], bfs_max_depth=2)


def test_search_recipes_are_frozen_and_model_copy_returns_a_changed_copy():
    recipe_limit = EDGE_HYBRID_SEARCH_RRF.limit

    with pytest.raises(ValidationError):
        EDGE_HYBRID_SEARCH_RRF.limit = 5

    assert EDGE_HYBRID_SEARCH_RRF.limit == recipe_limit

    updated_recipe = EDGE_HYBRID_SEARCH_RRF.model_copy(update={'limit': 5})

    assert updated_recipe is not EDGE_HYBRID_SEARCH_RRF
    assert updated_recipe.limit == 5
    assert EDGE_HYBRID_SEARCH_RRF.limit == recipe_limit


@pytest.mark.asyncio
async def test_low_level_search_requires_keyword_group_ids():
    with pytest.raises(TypeError):
        await search(SimpleNamespace(), 'query', ['tenant'], config=SearchConfig())


@pytest.mark.parametrize('group_ids', [None, [], [''], ['tenant', '']])
@pytest.mark.asyncio
async def test_low_level_search_rejects_missing_or_empty_group_ids(group_ids):
    with pytest.raises(GroupIdValidationError):
        await search(
            SimpleNamespace(),
            'query',
            group_ids=group_ids,
            config=SearchConfig(),
        )


@pytest.mark.asyncio
async def test_low_level_search_defaults_to_an_empty_search_filter(monkeypatch):
    captured_filters = []

    async def fake_edge_search(*args, **kwargs):
        captured_filters.append(args[6])
        return [], []

    monkeypatch.setattr('graphiti_core.search.search.edge_search', fake_edge_search)

    clients = SimpleNamespace(
        driver=SimpleNamespace(),
        embedder=SimpleNamespace(),
        cross_encoder=SimpleNamespace(),
    )
    await search(
        clients,
        'query',
        group_ids=['tenant'],
        config=SearchConfig(
            edge_config=EdgeSearchConfig(search_methods=[SearchMethod.bm25]),
        ),
    )

    assert captured_filters == [SearchFilters()]
