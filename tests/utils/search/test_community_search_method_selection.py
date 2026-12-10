from unittest.mock import AsyncMock, Mock

import pytest

import graphiti_core.search.search as search_module
from graphiti_core.search.search import community_search
from graphiti_core.search.search_config import CommunitySearchConfig, SearchMethod


@pytest.mark.parametrize(
    ('search_methods', 'fulltext_count', 'similarity_count'),
    [
        ([SearchMethod.bm25], 1, 0),
        ([SearchMethod.cosine_similarity], 0, 1),
        ([SearchMethod.bm25, SearchMethod.cosine_similarity], 1, 1),
    ],
)
async def test_community_search_runs_only_configured_methods(
    monkeypatch, search_methods, fulltext_count, similarity_count
):
    fulltext_search = AsyncMock(return_value=[])
    similarity_search = AsyncMock(return_value=[])
    monkeypatch.setattr(search_module, 'community_fulltext_search', fulltext_search)
    monkeypatch.setattr(search_module, 'community_similarity_search', similarity_search)

    await community_search(
        driver=Mock(),
        cross_encoder=Mock(),
        query='query',
        query_vector=[],
        group_ids=['group'],
        config=CommunitySearchConfig(search_methods=search_methods),
    )

    assert fulltext_search.await_count == fulltext_count
    assert similarity_search.await_count == similarity_count
