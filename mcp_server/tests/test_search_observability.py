#!/usr/bin/env python3
"""Unit tests for search observability: ranker/score in search responses and
the invalidated-fact signal (issue #1645)."""

import sys
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

# Add the src directory to the path (mirrors the other unit tests)
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_config import SearchResults

import graphiti_mcp_server
from config.schema import GraphitiConfig

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def make_edge(uuid: str, invalid_at=None, expired_at=None) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        group_id='test-group',
        source_node_uuid='source-uuid',
        target_node_uuid='target-uuid',
        created_at=NOW,
        name='WORKS_AT',
        fact=f'fact {uuid}',
        invalid_at=invalid_at,
        expired_at=expired_at,
    )


def make_node(uuid: str) -> EntityNode:
    return EntityNode(uuid=uuid, name=f'node {uuid}', group_id='test-group')


@pytest.fixture
def mock_service(monkeypatch):
    """Install a mocked GraphitiService and config; yields the mocked client."""
    client = Mock()
    client.search = AsyncMock()
    service = Mock()
    service.get_client = AsyncMock(return_value=client)
    monkeypatch.setattr(graphiti_mcp_server, 'graphiti_service', service)
    monkeypatch.setattr(graphiti_mcp_server, 'config', GraphitiConfig(), raising=False)
    return client


@pytest.mark.asyncio
async def test_facts_response_reports_ranker_and_scores(mock_service):
    mock_service.search.return_value = SearchResults(
        edges=[make_edge('e1'), make_edge('e2')],
        edge_reranker_scores=[0.9, 0.4],
    )

    result = await graphiti_mcp_server.search_memory_facts(
        query='where does X work?', group_ids='test-group'
    )

    assert result['ranker'] == 'rrf'
    assert [fact['score'] for fact in result['facts']] == [0.9, 0.4]
    assert result['invalidated_count'] == 0
    assert result['invalidated_uuids'] == []


@pytest.mark.asyncio
async def test_facts_response_counts_invalidated_and_superseded(mock_service):
    mock_service.search.return_value = SearchResults(
        edges=[
            make_edge('live'),
            make_edge('invalidated', invalid_at=NOW),
            make_edge('superseded', expired_at=NOW),
        ],
        edge_reranker_scores=[0.9, 0.5, 0.1],
    )

    result = await graphiti_mcp_server.search_memory_facts(
        query='where does X work?', group_ids='test-group'
    )

    # No filtering: all facts still returned (graphiti is bi-temporal by design)
    assert len(result['facts']) == 3
    assert result['invalidated_count'] == 2
    assert result['invalidated_uuids'] == ['invalidated', 'superseded']


@pytest.mark.asyncio
async def test_facts_empty_result_still_reports_ranker(mock_service):
    mock_service.search.return_value = SearchResults()

    result = await graphiti_mcp_server.search_memory_facts(
        query='unknown topic', group_ids='test-group'
    )

    assert result['message'] == 'No relevant facts found'
    assert result['ranker'] == 'rrf'
    assert result['invalidated_count'] == 0


@pytest.mark.asyncio
async def test_facts_center_node_selects_node_distance_ranker(mock_service):
    mock_service.search.return_value = SearchResults()

    result = await graphiti_mcp_server.search_memory_facts(
        query='q', group_ids='test-group', center_node_uuid='center-uuid'
    )

    assert result['ranker'] == 'node_distance'


@pytest.mark.asyncio
async def test_facts_reported_ranker_matches_requested_reranker(mock_service):
    """The reported ranker must be the reranker actually passed to search."""
    mock_service.search.return_value = SearchResults()

    result = await graphiti_mcp_server.search_memory_facts(
        query='q', group_ids='test-group', max_facts=3
    )

    kwargs = mock_service.search.call_args.kwargs
    assert kwargs['limit'] == 3
    assert kwargs['scope'] == 'edges'
    assert kwargs['reranker'] == result['ranker'] == 'rrf'


@pytest.mark.asyncio
async def test_nodes_response_reports_ranker_and_scores(mock_service):
    mock_service.search.return_value = SearchResults(
        nodes=[make_node('n1'), make_node('n2')],
        node_reranker_scores=[0.8, 0.3],
    )

    result = await graphiti_mcp_server.search_nodes(query='who is X?', group_ids='test-group')

    assert result['ranker'] == 'rrf'
    assert [node['score'] for node in result['nodes']] == [0.8, 0.3]


@pytest.mark.asyncio
async def test_nodes_empty_result_still_reports_ranker(mock_service):
    mock_service.search.return_value = SearchResults()

    result = await graphiti_mcp_server.search_nodes(query='unknown topic', group_ids='test-group')

    assert result['message'] == 'No relevant nodes found'
    assert result['ranker'] == 'rrf'


@pytest.mark.asyncio
async def test_nodes_center_node_selects_node_distance_ranker(mock_service):
    mock_service.search.return_value = SearchResults()

    result = await graphiti_mcp_server.search_nodes(
        query='q', group_ids='test-group', center_node_uuid='center-uuid'
    )

    assert result['ranker'] == 'node_distance'
