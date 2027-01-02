"""Regression tests for null/empty/mismatched embeddings in similarity search (#1328)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.edges import EntityEdge
from graphiti_core.graph_queries import get_vector_valid_filter_query
from graphiti_core.nodes import CommunityNode, EntityNode
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils_helpers import calculate_cosine_similarity


def _mock_driver(provider: GraphProvider) -> MagicMock:
    driver = MagicMock()
    driver.provider = provider
    driver.execute_query = AsyncMock(return_value=([], None, None))
    return driver


class TestVectorValidFilterQuery:
    def test_neo4j_uses_dimension_check_without_per_element_scan(self):
        clause = get_vector_valid_filter_query(
            'e.fact_embedding', '$search_vector', GraphProvider.NEO4J
        )
        assert clause == 'size(e.fact_embedding) = size($search_vector)'
        assert 'ALL(' not in clause

    def test_relate_includes_null_dimension_and_finite_guards(self):
        clause = get_vector_valid_filter_query(
            'e.fact_embedding', '$search_vector', GraphProvider.RELATE
        )
        assert clause is not None
        assert 'e.fact_embedding IS NOT NULL' in clause
        assert 'size(e.fact_embedding) = size($search_vector)' in clause
        assert 'ALL(x IN e.fact_embedding WHERE x IS NOT NULL AND x - x = 0)' in clause

    def test_falkordb_returns_none(self):
        assert (
            get_vector_valid_filter_query(
                'e.fact_embedding', '$search_vector', GraphProvider.FALKORDB
            )
            is None
        )


class TestCalculateCosineSimilarityGuards:
    def test_empty_and_mismatched_vectors_return_zero(self):
        assert calculate_cosine_similarity([], [1.0, 0.0]) == 0.0
        assert calculate_cosine_similarity([1.0, 0.0], []) == 0.0
        assert calculate_cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0, 0.0]) == 0.0
        assert calculate_cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
        assert calculate_cosine_similarity([float('nan'), 1.0], [1.0, 0.0]) == 0.0
        assert calculate_cosine_similarity([1.0, 0.0], [float('nan'), 1.0]) == 0.0
        assert calculate_cosine_similarity([float('inf'), 1.0], [1.0, 0.0]) == 0.0
        assert calculate_cosine_similarity([float('-inf'), 1.0], [1.0, 0.0]) == 0.0
        assert calculate_cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


class TestSimilaritySearchCypherGuards:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('group_ids', [['g1'], None])
    async def test_edge_similarity_search_neo4j_guards_embedding_before_cosine(
        self, group_ids: list[str] | None
    ):
        ops = SearchOperations()
        driver = _mock_driver(GraphProvider.NEO4J)
        await ops.edge_similarity_search(
            driver, [1.0, 0.0, 0.0, 0.0], SearchFilters(), group_ids=group_ids
        )
        query = driver.execute_query.call_args.args[0]
        expected_guard = get_vector_valid_filter_query(
            'e.fact_embedding', '$search_vector', GraphProvider.NEO4J
        )
        assert expected_guard is not None
        assert 'WHERE ' in query
        assert expected_guard in query
        assert 'ALL(' not in query
        assert query.index(expected_guard) < query.index('AS score')

    @pytest.mark.asyncio
    @pytest.mark.parametrize('group_ids', [['g1'], None])
    async def test_node_similarity_search_neo4j_guards_embedding_before_cosine(
        self, group_ids: list[str] | None
    ):
        ops = SearchOperations()
        driver = _mock_driver(GraphProvider.NEO4J)
        await ops.node_similarity_search(
            driver, [1.0, 0.0, 0.0, 0.0], SearchFilters(), group_ids=group_ids
        )
        query = driver.execute_query.call_args.args[0]
        expected_guard = get_vector_valid_filter_query(
            'n.name_embedding', '$search_vector', GraphProvider.NEO4J
        )
        assert expected_guard is not None
        assert 'WHERE ' in query
        assert expected_guard in query
        assert 'ALL(' not in query
        assert query.index(expected_guard) < query.index('AS score')

    @pytest.mark.asyncio
    @pytest.mark.parametrize('group_ids', [['g1'], None])
    async def test_community_similarity_search_neo4j_guards_embedding_before_cosine(
        self, group_ids: list[str] | None
    ):
        ops = SearchOperations()
        driver = _mock_driver(GraphProvider.NEO4J)
        await ops.community_similarity_search(driver, [1.0, 0.0, 0.0, 0.0], group_ids=group_ids)
        query = driver.execute_query.call_args.args[0]
        expected_guard = get_vector_valid_filter_query(
            'c.name_embedding', '$search_vector', GraphProvider.NEO4J
        )
        assert expected_guard is not None
        assert 'WHERE ' in query
        assert expected_guard in query
        assert 'ALL(' not in query
        assert query.index(expected_guard) < query.index('AS score')

    @pytest.mark.asyncio
    @pytest.mark.parametrize('group_ids', [['g1'], None])
    async def test_falkordb_similarity_searches_do_not_add_vector_filter(
        self, group_ids: list[str] | None
    ):
        ops = SearchOperations()
        for call_fn in (
            lambda d: ops.edge_similarity_search(
                d, [1.0, 0.0, 0.0, 0.0], SearchFilters(), group_ids=group_ids
            ),
            lambda d: ops.node_similarity_search(
                d, [1.0, 0.0, 0.0, 0.0], SearchFilters(), group_ids=group_ids
            ),
            lambda d: ops.community_similarity_search(d, [1.0, 0.0, 0.0, 0.0], group_ids=group_ids),
        ):
            driver = _mock_driver(GraphProvider.FALKORDB)
            await call_fn(driver)
            query = driver.execute_query.call_args.args[0]
            pre_with = query.split('WITH ')[0]
            assert 'IS NOT NULL' not in pre_with
            assert 'size(' not in pre_with
            if group_ids is None:
                assert 'WHERE ' not in pre_with
            else:
                assert 'WHERE ' in pre_with

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'bad_vector',
        [[], [float('nan'), 0.0], [float('inf'), 0.0], [float('-inf'), 0.0]],
    )
    async def test_empty_or_non_finite_search_vector_returns_empty_without_querying(
        self, bad_vector: list[float]
    ):
        ops = SearchOperations()
        driver = _mock_driver(GraphProvider.NEO4J)

        assert (
            await ops.edge_similarity_search(driver, bad_vector, SearchFilters(), group_ids=['g1'])
            == []
        )
        assert (
            await ops.node_similarity_search(driver, bad_vector, SearchFilters(), group_ids=['g1'])
            == []
        )
        assert await ops.community_similarity_search(driver, bad_vector, group_ids=['g1']) == []
        driver.execute_query.assert_not_called()


class TestNeptuneSimilaritySearchGuards:
    @pytest.mark.asyncio
    async def test_neptune_edge_similarity_skips_invalid_embeddings(self):
        ops = SearchOperations()
        driver = _mock_driver(GraphProvider.NEPTUNE)
        driver.execute_query = AsyncMock(
            return_value=(
                [
                    {'id': 1, 'embedding': None},
                    {'id': 2, 'embedding': ''},
                    {'id': 3, 'embedding': '1.0,0.0'},  # wrong dimension
                    {'id': 4, 'embedding': 'not,a,float,vec'},  # malformed
                    {'id': 5, 'embedding': 'nan,1.0,0.0,0.0'},  # NaN
                    {'id': 6, 'embedding': 'inf,1.0,0.0,0.0'},  # +Inf
                    {'id': 7, 'embedding': '-inf,1.0,0.0,0.0'},  # -Inf
                ],
                None,
                None,
            )
        )
        result = await ops.edge_similarity_search(
            driver, [1.0, 0.0, 0.0, 0.0], SearchFilters(), group_ids=['g1']
        )
        assert result == []
        # Should skip the second UNWIND query when no valid embeddings matched
        assert driver.execute_query.await_count == 1

    @pytest.mark.asyncio
    async def test_neptune_node_and_community_skip_invalid_embeddings(self):
        ops = SearchOperations()
        for method_call in (
            lambda d: ops.node_similarity_search(
                d, [1.0, 0.0, 0.0, 0.0], SearchFilters(), group_ids=['g1']
            ),
            lambda d: ops.community_similarity_search(d, [1.0, 0.0, 0.0, 0.0], group_ids=['g1']),
        ):
            driver = _mock_driver(GraphProvider.NEPTUNE)
            driver.execute_query = AsyncMock(
                return_value=(
                    [
                        {'id': 1, 'embedding': None},
                        {'id': 2, 'embedding': '1.0,0.0'},
                    ],
                    None,
                    None,
                )
            )
            assert await method_call(driver) == []
            assert driver.execute_query.await_count == 1


class TestRelateSimilaritySearchIntegration:
    @pytest.mark.asyncio
    async def test_relate_similarity_searches_skip_null_empty_and_mismatched_embeddings(self):
        pytest.importorskip('relate')
        from graphiti_core.driver.relate_driver import RelateDriver

        driver = RelateDriver(':memory:')
        await driver.build_indices_and_constraints()
        now = datetime.now(UTC)
        gid = 'test-invalid-embeddings'

        try:
            n_valid = EntityNode(
                uuid=str(uuid4()),
                name='ValidNode',
                group_id=gid,
                summary='valid',
                created_at=now,
                name_embedding=[1.0, 0.0, 0.0, 0.0],
            )
            n_null = EntityNode(
                uuid=str(uuid4()),
                name='NullNode',
                group_id=gid,
                summary='null',
                created_at=now,
                name_embedding=None,
            )
            n_empty = EntityNode(
                uuid=str(uuid4()),
                name='EmptyNode',
                group_id=gid,
                summary='empty',
                created_at=now,
                name_embedding=[],
            )
            n_bad_dim = EntityNode(
                uuid=str(uuid4()),
                name='BadDimNode',
                group_id=gid,
                summary='bad dim',
                created_at=now,
                name_embedding=[1.0, 0.0],
            )
            n_nan = EntityNode(
                uuid=str(uuid4()),
                name='NaNNode',
                group_id=gid,
                summary='nan',
                created_at=now,
                name_embedding=[float('nan'), 1.0, 0.0, 0.0],
            )
            n_inf = EntityNode(
                uuid=str(uuid4()),
                name='InfNode',
                group_id=gid,
                summary='inf',
                created_at=now,
                name_embedding=[float('inf'), 1.0, 0.0, 0.0],
            )
            for node in (n_valid, n_null, n_empty, n_bad_dim, n_nan, n_inf):
                await driver.entity_node_ops.save(driver, node)

            e_valid = EntityEdge(
                uuid=str(uuid4()),
                group_id=gid,
                source_node_uuid=n_valid.uuid,
                target_node_uuid=n_null.uuid,
                name='RELATES_TO',
                fact='valid fact',
                created_at=now,
                fact_embedding=[1.0, 0.0, 0.0, 0.0],
            )
            e_null = EntityEdge(
                uuid=str(uuid4()),
                group_id=gid,
                source_node_uuid=n_valid.uuid,
                target_node_uuid=n_empty.uuid,
                name='RELATES_TO',
                fact='null fact',
                created_at=now,
                fact_embedding=None,
            )
            e_bad_dim = EntityEdge(
                uuid=str(uuid4()),
                group_id=gid,
                source_node_uuid=n_valid.uuid,
                target_node_uuid=n_bad_dim.uuid,
                name='RELATES_TO',
                fact='bad dim fact',
                created_at=now,
                fact_embedding=[1.0, 0.0],
            )
            e_nan = EntityEdge(
                uuid=str(uuid4()),
                group_id=gid,
                source_node_uuid=n_valid.uuid,
                target_node_uuid=n_nan.uuid,
                name='RELATES_TO',
                fact='nan fact',
                created_at=now,
                fact_embedding=[float('nan'), 1.0, 0.0, 0.0],
            )
            e_inf = EntityEdge(
                uuid=str(uuid4()),
                group_id=gid,
                source_node_uuid=n_valid.uuid,
                target_node_uuid=n_inf.uuid,
                name='RELATES_TO',
                fact='inf fact',
                created_at=now,
                fact_embedding=[float('-inf'), 1.0, 0.0, 0.0],
            )
            for edge in (e_valid, e_null, e_bad_dim, e_nan, e_inf):
                await driver.entity_edge_ops.save(driver, edge)

            c_valid = CommunityNode(
                uuid=str(uuid4()),
                name='ValidCommunity',
                group_id=gid,
                summary='valid',
                created_at=now,
                name_embedding=[1.0, 0.0, 0.0, 0.0],
            )
            c_null = CommunityNode(
                uuid=str(uuid4()),
                name='NullCommunity',
                group_id=gid,
                summary='null',
                created_at=now,
                name_embedding=None,
            )
            c_bad_dim = CommunityNode(
                uuid=str(uuid4()),
                name='BadDimCommunity',
                group_id=gid,
                summary='bad dim',
                created_at=now,
                name_embedding=[1.0, 0.0],
            )
            c_nan = CommunityNode(
                uuid=str(uuid4()),
                name='NaNCommunity',
                group_id=gid,
                summary='nan',
                created_at=now,
                name_embedding=[float('nan'), 1.0, 0.0, 0.0],
            )
            c_inf = CommunityNode(
                uuid=str(uuid4()),
                name='InfCommunity',
                group_id=gid,
                summary='inf',
                created_at=now,
                name_embedding=[float('inf'), 1.0, 0.0, 0.0],
            )
            for comm in (c_valid, c_null, c_bad_dim, c_nan, c_inf):
                await driver.community_node_ops.save(driver, comm)

            qvec = [1.0, 0.0, 0.0, 0.0]

            edges = await driver.search_ops.edge_similarity_search(
                driver, qvec, SearchFilters(), group_ids=[gid], min_score=0.5
            )
            assert [e.uuid for e in edges] == [e_valid.uuid]

            nodes = await driver.search_ops.node_similarity_search(
                driver, qvec, SearchFilters(), group_ids=[gid], min_score=0.5
            )
            assert [n.uuid for n in nodes] == [n_valid.uuid]

            communities = await driver.search_ops.community_similarity_search(
                driver, qvec, group_ids=[gid], min_score=0.5
            )
            assert [c.uuid for c in communities] == [c_valid.uuid]

            # Empty and non-finite search vectors short-circuit cleanly
            for bad_vec in ([], [float('nan'), 0.0, 0.0, 0.0], [float('inf'), 0.0, 0.0, 0.0]):
                assert (
                    await driver.search_ops.edge_similarity_search(
                        driver, bad_vec, SearchFilters(), group_ids=[gid]
                    )
                    == []
                )
                assert (
                    await driver.search_ops.node_similarity_search(
                        driver, bad_vec, SearchFilters(), group_ids=[gid]
                    )
                    == []
                )
                assert (
                    await driver.search_ops.community_similarity_search(
                        driver, bad_vec, group_ids=[gid]
                    )
                    == []
                )
        finally:
            await driver.close()
