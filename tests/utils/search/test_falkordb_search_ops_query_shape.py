"""Query-shape regression tests for SearchOperations (no live database).

``edge_fulltext_search`` must read a matched relationship's endpoints off the
relationship the fulltext index already returned (``startNode``/``endNode``)
instead of re-matching them by uuid
(``MATCH (n:Entity)-[e:RELATES_TO {uuid: rel.uuid}]->(m:Entity)``). FalkorDB
plans the re-match as a full ``:Entity`` label scan for every row the index
yields, so the cost becomes O(hits x entities).

The generic search operation uses this query shape for FalkorDB.

``episode_fulltext_search`` has the same problem: it re-matches every hit with
``MATCH (e:Episodic) WHERE e.uuid = episode.uuid`` even though the index only
covers ``:Episodic``, so it pays the same O(hits x episodes) scan.

Mirrors the recording-driver approach of
tests/utils/search/test_edge_bfs_query_shape.py: a recording executor captures
the emitted Cypher, so no database connection is required.
"""

from typing import Any

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.search.search_filters import SearchFilters


class RecordingExecutor:
    """Captures the Cypher and params a search operation emits, returning no rows."""

    def __init__(self, provider: GraphProvider = GraphProvider.FALKORDB):
        self.provider = provider
        self.cypher_query = ''
        self.params: dict[str, Any] = {}

    def run_aoss_query(self, index_name: str, query: str, limit: int = 10):
        return {
            'hits': {
                'total': {'value': 1},
                'hits': [{'_source': {'uuid': 'episode-uuid'}, '_score': 1.0}],
            }
        }

    def build_fulltext_query(
        self,
        query: str,
        group_ids: list[str] | None = None,
        max_query_length: int = 128,
    ) -> str:
        return query

    async def execute_query(self, cypher_query_: str, **kwargs: Any):
        self.cypher_query = cypher_query_
        self.params = kwargs
        return [], None, None


@pytest.mark.asyncio
async def test_edge_fulltext_search_resolves_endpoints_without_re_matching():
    executor = RecordingExecutor()

    await SearchOperations().edge_fulltext_search(
        executor,  # pyright: ignore[reportArgumentType]
        'anything',
        SearchFilters(),
        group_ids=['group-a'],
        limit=10,
    )

    cypher = executor.cypher_query

    # The endpoints come from the yielded relationship.
    assert 'startNode(rel)' in cypher
    assert 'endNode(rel)' in cypher

    # And are never re-matched by uuid, which is what triggers the label scan.
    assert 'RELATES_TO {uuid: rel.uuid}' not in cypher

    # The label predicate must survive, so the result set stays identical to the
    # pattern's: the old MATCH required both endpoints to be :Entity.
    assert 'n:Entity' in cypher
    assert 'm:Entity' in cypher


@pytest.mark.asyncio
async def test_edge_fulltext_search_still_applies_group_and_limit():
    executor = RecordingExecutor()

    await SearchOperations().edge_fulltext_search(
        executor,  # pyright: ignore[reportArgumentType]
        'anything',
        SearchFilters(),
        group_ids=['group-a'],
        limit=7,
    )

    assert 'e.group_id IN $group_ids' in executor.cypher_query
    assert 'ORDER BY score DESC' in executor.cypher_query
    assert executor.params['group_ids'] == ['group-a']
    assert executor.params['limit'] == 7


@pytest.mark.asyncio
async def test_episode_fulltext_search_uses_the_yielded_node():
    executor = RecordingExecutor()

    await SearchOperations().episode_fulltext_search(
        executor,  # pyright: ignore[reportArgumentType]
        'anything',
        group_ids=['group-a'],
        limit=10,
    )

    cypher = executor.cypher_query

    # The episode comes straight from the only index that covers :Episodic.
    assert 'YIELD node AS e, score' in cypher
    assert 'WITH e, score' in cypher

    # And is never re-matched by uuid, which is what triggers the label scan.
    assert 'MATCH (e:Episodic)' not in cypher
    assert 'episode.uuid' not in cypher


@pytest.mark.asyncio
async def test_episode_fulltext_search_still_applies_group_and_limit():
    executor = RecordingExecutor()

    await SearchOperations().episode_fulltext_search(
        executor,  # pyright: ignore[reportArgumentType]
        'anything',
        group_ids=['group-a'],
        limit=7,
    )

    assert 'WHERE e.group_id IN $group_ids' in executor.cypher_query
    assert 'ORDER BY score DESC' in executor.cypher_query
    assert executor.params['group_ids'] == ['group-a']
    assert executor.params['limit'] == 7


@pytest.mark.asyncio
async def test_episode_fulltext_search_neptune_keeps_a_single_where():
    executor = RecordingExecutor(GraphProvider.NEPTUNE)

    await SearchOperations().episode_fulltext_search(
        executor,  # pyright: ignore[reportArgumentType]
        'anything',
        group_ids=['g1'],
        limit=10,
    )

    cypher = executor.cypher_query
    assert cypher.count('WHERE') == 1
    assert 'WHERE e.uuid=i.id' in cypher
    assert 'AND e.group_id IN $group_ids' in cypher
    assert executor.params['group_ids'] == ['g1']
