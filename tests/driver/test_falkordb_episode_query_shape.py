"""Query-shape regression test for FalkorDB episode multi-group retrieval.

The multi-group path in ``FalkorEpisodeNodeOperations.retrieve_episodes``
builds Cypher by concatenating dynamic clauses (``AND e.group_id IN ...``,
``AND e.source = ...``). Each clause must start on its own line so that
Cypher tokenisation never fuses an identifier with the ``AND`` keyword.
"""

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.falkordb.operations.episode_node_ops import (
    FalkorEpisodeNodeOperations,
)

pytestmark = pytest.mark.asyncio


def _recording_driver():
    """A GraphDriver mock that captures the Cypher query it receives."""
    driver = MagicMock(spec=GraphDriver)
    driver.provider = GraphProvider.FALKORDB
    driver.queries: list[str] = []

    async def _capture(cypher_query_: str, **kwargs: Any):
        driver.queries.append(cypher_query_)
        return [], None, None

    driver.execute_query = _capture
    driver.clone = MagicMock(return_value=driver)
    return driver


async def test_multi_group_retrieve_episodes_has_newline_before_and():
    """AND clauses in the multi-group path must be separated by newlines."""
    ops = FalkorEpisodeNodeOperations()
    driver = _recording_driver()

    await ops.retrieve_episodes(
        driver,
        reference_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
        last_n=5,
        source='test-source',
        group_ids=['g1', 'g2'],
    )

    assert driver.queries, 'expected at least one query to be executed'
    cypher = driver.queries[0]

    # The group_id filter and source filter must each start on a new line.
    assert '\nAND e.group_id IN $group_ids' in cypher
    assert '\nAND e.source = $source' in cypher


async def test_multi_group_retrieve_episodes_without_source_omits_source_clause():
    """When source is None, the source clause must not appear at all."""
    ops = FalkorEpisodeNodeOperations()
    driver = _recording_driver()

    await ops.retrieve_episodes(
        driver,
        reference_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
        last_n=5,
        source=None,
        group_ids=['g1', 'g2'],
    )

    assert driver.queries
    cypher = driver.queries[0]

    assert '\nAND e.group_id IN $group_ids' in cypher
    assert 'e.source' not in cypher
