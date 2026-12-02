from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest

import graphiti_core.search.search as search_module
from graphiti_core.edges import EntityEdge
from graphiti_core.search.search import edge_search
from graphiti_core.search.search_config import EdgeSearchConfig, Reranker, SearchMethod
from graphiti_core.search.search_filters import SearchFilters


@pytest.mark.asyncio
async def test_node_distance_reranker_returns_one_score_per_edge(monkeypatch):
    source_uuid = 'source'
    edges = [
        EntityEdge(
            source_node_uuid=source_uuid,
            target_node_uuid=f'target-{index}',
            name='RELATES_TO',
            fact=f'fact-{index}',
            group_id='group',
            created_at=datetime.now(timezone.utc),
        )
        for index in range(2)
    ]
    monkeypatch.setattr(search_module, 'edge_fulltext_search', AsyncMock(return_value=edges))
    monkeypatch.setattr(
        search_module,
        'node_distance_reranker',
        AsyncMock(return_value=([source_uuid], [0.5])),
    )

    reranked_edges, scores = await edge_search(
        driver=Mock(),
        cross_encoder=Mock(),
        query='query',
        query_vector=[],
        group_ids=['group'],
        config=EdgeSearchConfig(
            search_methods=[SearchMethod.bm25],
            reranker=Reranker.node_distance,
        ),
        search_filter=SearchFilters(),
        center_node_uuid='center',
    )

    assert [edge.uuid for edge in reranked_edges] == [edge.uuid for edge in edges]
    assert scores == [0.5, 0.5]
