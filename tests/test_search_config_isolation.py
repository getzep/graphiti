import asyncio

from unittest.mock import Mock

import pytest
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client import LLMClient

from graphiti_core.graphiti import Graphiti
from graphiti_core.search.search_config import SearchConfig
from graphiti_core.search.search_config_recipes import (
    EDGE_HYBRID_SEARCH_NODE_DISTANCE,
    EDGE_HYBRID_SEARCH_RRF,
)


@pytest.fixture
def graphiti() -> Graphiti:
    driver = Mock(spec=GraphDriver)
    driver.provider = 'neo4j'
    llm = Mock(spec=LLMClient)
    llm.set_tracer = Mock()
    embedder = Mock(spec=EmbedderClient)
    cross_encoder = Mock(spec=CrossEncoderClient)
    return Graphiti(
        graph_driver=driver,
        llm_client=llm,
        embedder=embedder,
        cross_encoder=cross_encoder,
    )


async def test_search_does_not_mutate_shared_recipes(graphiti, monkeypatch):
    captured: list[SearchConfig] = []

    async def fake_search(clients, query, group_ids, config, search_filter, **kwargs):
        captured.append(config)
        return type('R', (), {'edges': []})()

    monkeypatch.setattr('graphiti_core.graphiti.search', fake_search)

    rrf_before = EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True)
    node_before = EDGE_HYBRID_SEARCH_NODE_DISTANCE.model_copy(deep=True)

    await graphiti.search('q1', num_results=1)
    await graphiti.search('q2', num_results=100, center_node_uuid='node-a')

    assert EDGE_HYBRID_SEARCH_RRF == rrf_before
    assert EDGE_HYBRID_SEARCH_NODE_DISTANCE == node_before
    assert captured[0].limit == 1
    assert captured[1].limit == 100


async def test_concurrent_searches_get_independent_limits(graphiti, monkeypatch):
    captured: list[SearchConfig] = []

    async def fake_search(clients, query, group_ids, config, search_filter, **kwargs):
        await asyncio.sleep(0.001)
        captured.append(config)
        return type('R', (), {'edges': []})()

    monkeypatch.setattr('graphiti_core.graphiti.search', fake_search)

    await asyncio.gather(
        graphiti.search('a', num_results=1),
        graphiti.search('b', num_results=100),
    )

    limits = sorted(c.limit for c in captured)
    assert limits == [1, 100]
