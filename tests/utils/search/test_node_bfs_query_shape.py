"""Verify that each node takes one slot under the BFS limit and one rank in RRF."""

from unittest.mock import AsyncMock, Mock

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import node_bfs_search


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'provider',
    [GraphProvider.NEO4J, GraphProvider.FALKORDB, GraphProvider.NEPTUNE],
)
async def test_node_bfs_search_collapses_paths_after_filters_before_limit(provider):
    driver = Mock(provider=provider)
    driver.search_ops = SearchOperations()
    driver.execute_query = AsyncMock(return_value=([], None, None))

    await node_bfs_search(driver, ['a', 'b'], SearchFilters(), 2, group_ids=['group'])

    query = driver.execute_query.await_args.args[0]
    # Filtering still needs origin. Only then can paths collapse to distinct nodes.
    assert query.index('origin.group_id IN $group_ids') < query.index('WITH DISTINCT n')
    assert query.index('WITH DISTINCT n') < query.index('RETURN') < query.index('LIMIT $limit')
