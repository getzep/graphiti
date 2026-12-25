from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

import graphiti_core.search.search as search_module
from graphiti_core.edges import EntityEdge
from graphiti_core.search.search import edge_search
from graphiti_core.search.search_config import EdgeSearchConfig, Reranker, SearchMethod
from graphiti_core.search.search_filters import SearchFilters


def _edge(uuid: str, episodes: list[str]) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        source_node_uuid=f'source-{uuid}',
        target_node_uuid=f'target-{uuid}',
        name='RELATES_TO',
        fact=f'fact-{uuid}',
        group_id='group',
        created_at=datetime.now(UTC),
        episodes=episodes,
    )


@pytest.mark.asyncio
async def test_episode_mentions_reranker_keeps_each_score_with_its_edge(monkeypatch):
    few_mentions = _edge('few', ['ep1'])
    many_mentions = _edge('many', ['ep1', 'ep2', 'ep3'])
    # The fulltext search ranks the edge with fewer mentions first, so RRF scores it higher.
    monkeypatch.setattr(
        search_module,
        'edge_fulltext_search',
        AsyncMock(return_value=[few_mentions, many_mentions]),
    )
    rrf_edges, rrf_scores = await edge_search(
        driver=Mock(),
        cross_encoder=Mock(),
        query='query',
        query_vector=[],
        group_ids=['group'],
        config=EdgeSearchConfig(search_methods=[SearchMethod.bm25], reranker=Reranker.rrf),
        search_filter=SearchFilters(),
    )
    rrf_score_by_uuid = {
        edge.uuid: score for edge, score in zip(rrf_edges, rrf_scores, strict=True)
    }

    reranked_edges, scores = await edge_search(
        driver=Mock(),
        cross_encoder=Mock(),
        query='query',
        query_vector=[],
        group_ids=['group'],
        config=EdgeSearchConfig(
            search_methods=[SearchMethod.bm25], reranker=Reranker.episode_mentions
        ),
        search_filter=SearchFilters(),
    )

    assert [edge.uuid for edge in reranked_edges] == ['many', 'few']
    assert scores == [rrf_score_by_uuid['many'], rrf_score_by_uuid['few']]
