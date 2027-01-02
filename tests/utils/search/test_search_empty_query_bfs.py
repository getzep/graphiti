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

# Breadth-first search needs origin node UUIDs, not a text query. An empty query with
# bfs_origin_node_uuids must still traverse from those origins, without embedding the
# empty string; an empty query with no origins still returns nothing.

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from graphiti_core.nodes import EntityNode
from graphiti_core.search.search import search
from graphiti_core.search.search_config import (
    NodeSearchConfig,
    Reranker,
    SearchConfig,
    SearchMethod,
)

_CONFIG = SearchConfig(
    node_config=NodeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity, SearchMethod.bfs],
        reranker=Reranker.node_distance,
    )
)


@pytest.fixture
def node_search_calls(monkeypatch):
    calls = []
    neighbour = EntityNode(name='Neighbour', group_id='tenant', labels=['Entity'])

    async def fake_node_search(*args, **kwargs):
        calls.append({'query': args[2], 'bfs_origin_node_uuids': args[8]})
        return [neighbour], [1.0]

    monkeypatch.setattr('graphiti_core.search.search.node_search', fake_node_search)
    return calls


def _clients():
    return SimpleNamespace(
        driver=SimpleNamespace(),
        embedder=SimpleNamespace(create=AsyncMock(return_value=[0.1] * 8)),
        cross_encoder=SimpleNamespace(),
    )


@pytest.mark.asyncio
async def test_empty_query_with_bfs_origins_runs_the_traversal(node_search_calls):
    clients = _clients()

    results = await search(
        clients,
        '',
        group_ids=['tenant'],
        config=_CONFIG,
        center_node_uuid='origin',
        bfs_origin_node_uuids=['origin'],
    )

    assert [n.name for n in results.nodes] == ['Neighbour']
    assert node_search_calls == [{'query': '', 'bfs_origin_node_uuids': ['origin']}]
    clients.embedder.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_query_without_bfs_origins_returns_nothing(node_search_calls):
    clients = _clients()

    results = await search(clients, '   ', group_ids=['tenant'], config=_CONFIG)

    assert results.nodes == []
    assert node_search_calls == []
    clients.embedder.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_empty_query_still_embeds(node_search_calls):
    clients = _clients()

    await search(
        clients,
        'Neighbour',
        group_ids=['tenant'],
        config=_CONFIG,
        bfs_origin_node_uuids=['origin'],
    )

    clients.embedder.create.assert_awaited_once()
