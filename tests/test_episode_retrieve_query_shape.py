"""
Copyright 2026, Zep Software, Inc.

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

import re
from datetime import UTC, datetime
from typing import Any

import pytest

from graphiti_core.driver.falkordb.operations.episode_node_ops import (
    FalkorEpisodeNodeOperations,
)
from graphiti_core.driver.neo4j.operations.episode_node_ops import Neo4jEpisodeNodeOperations
from graphiti_core.driver.neptune.operations.episode_node_ops import (
    NeptuneEpisodeNodeOperations,
)
from graphiti_core.driver.relate.operations.episode_node_ops import RelateEpisodeNodeOperations


class RecordingExecutor:
    def __init__(self):
        self.queries: list[str] = []

    async def execute_query(self, cypher_query_: str, **kwargs: Any):
        self.queries.append(cypher_query_)
        return [], None, None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'ops_cls',
    [
        FalkorEpisodeNodeOperations,
        Neo4jEpisodeNodeOperations,
        NeptuneEpisodeNodeOperations,
        RelateEpisodeNodeOperations,
    ],
)
@pytest.mark.parametrize('saga', [None, 'saga-a'])
async def test_retrieve_episodes_with_source_keeps_clauses_apart(ops_cls, saga):
    executor = RecordingExecutor()

    await ops_cls().retrieve_episodes(
        executor,  # pyright: ignore[reportArgumentType]
        datetime(2026, 1, 1, tzinfo=UTC),
        last_n=2,
        source='text',
        saga=saga,
        group_ids=['g1', 'g2'],
    )

    cypher = executor.queries[0]
    assert re.search(r'\$\w+AND\b', cypher) is None
    assert 'AND e.source = $source' in cypher
    assert 'ORDER BY e.valid_at DESC, e.created_at DESC' in cypher
