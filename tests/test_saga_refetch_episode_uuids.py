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

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from graphiti_core.nodes import SagaNode
from tests.graphiti_test_helpers import make_bare_graphiti

pytest_plugins = ('pytest_asyncio',)


@pytest.mark.asyncio
async def test_get_or_create_saga_refetch_preserves_episode_uuids():
    """An existing saga returned by saga_node_ops.get_by_name keeps first/last_episode_uuid
    and is not saved again.
    """
    existing_saga = SagaNode(
        uuid='saga-1',
        name='my-saga',
        group_id='g1',
        created_at=datetime(2026, 8, 13),
        first_episode_uuid='ep-1',
        last_episode_uuid='ep-2',
    )
    saga_node_ops = SimpleNamespace(
        get_by_name=AsyncMock(return_value=existing_saga),
        save=AsyncMock(),
    )
    driver = SimpleNamespace(saga_node_ops=saga_node_ops)

    graphiti = make_bare_graphiti()
    graphiti.driver = driver

    saga = await graphiti._get_or_create_saga('my-saga', 'g1', datetime(2026, 8, 13), driver=driver)

    assert saga.first_episode_uuid == 'ep-1'
    assert saga.last_episode_uuid == 'ep-2'
    # The existing-saga branch must not write anything back.
    saga_node_ops.get_by_name.assert_awaited_once_with(driver, 'my-saga', 'g1')
    saga_node_ops.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_saga_creates_when_absent():
    """No matching saga row: a fresh node is minted and saved."""
    saga_node_ops = SimpleNamespace(
        get_by_name=AsyncMock(return_value=None),
        save=AsyncMock(),
    )
    driver = SimpleNamespace(saga_node_ops=saga_node_ops)

    graphiti = make_bare_graphiti()
    graphiti.driver = driver

    saga = await graphiti._get_or_create_saga(
        'new-saga', 'g1', datetime(2026, 8, 13), driver=driver
    )

    assert saga.name == 'new-saga'
    assert saga.first_episode_uuid is None
    assert saga.last_episode_uuid is None
    saga_node_ops.get_by_name.assert_awaited_once_with(driver, 'new-saga', 'g1')
    saga_node_ops.save.assert_awaited_once_with(driver, saga)


@pytest.mark.asyncio
async def test_add_episode_bulk_saga_orders_mixed_timezone_episodes_by_utc(monkeypatch):
    """Naive and tz-aware reference times in one bulk call are compared in UTC."""
    import graphiti_core.graphiti as graphiti_module
    from graphiti_core.nodes import EpisodeType
    from graphiti_core.tracer import NoOpTracer
    from graphiti_core.utils.bulk_utils import RawEpisode

    saved_edges: list[tuple[str, str | None, str]] = []

    async def save_edge(_driver, edge):
        saved_edges.append((type(edge).__name__, edge.source_node_uuid, edge.target_node_uuid))

    driver = SimpleNamespace(
        next_episode_edge_ops=SimpleNamespace(save=save_edge),
        has_episode_edge_ops=SimpleNamespace(save=save_edge),
        saga_node_ops=SimpleNamespace(save=AsyncMock()),
    )
    saga_node = SagaNode(uuid='saga-1', name='thread', group_id='g1')

    graphiti = make_bare_graphiti()
    graphiti.tracer = NoOpTracer()
    graphiti.max_coroutines = None
    graphiti._resolve_request_scope = lambda group_id: (
        group_id,
        driver,
        SimpleNamespace(embedder=None),
    )
    graphiti._extract_and_dedupe_nodes_bulk = AsyncMock(return_value=({}, {}, []))
    graphiti._resolve_nodes_and_edges_bulk = AsyncMock(return_value=([], [], [], {}))
    graphiti._get_or_create_saga = AsyncMock(return_value=saga_node)
    graphiti._saga_get_previous_episode_uuid = AsyncMock(return_value=None)
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', AsyncMock())
    monkeypatch.setattr(
        graphiti_module,
        'retrieve_previous_episodes_bulk',
        AsyncMock(side_effect=lambda _driver, episodes, **_: [(ep, []) for ep in episodes]),
    )
    monkeypatch.setattr(graphiti_module, 'dedupe_edges_bulk', AsyncMock(return_value={}))

    later_aware = datetime(2026, 8, 13, 12, tzinfo=UTC)
    earlier_naive = datetime(2026, 8, 13, 9)
    result = await graphiti.add_episode_bulk(
        [
            RawEpisode(
                name='later',
                content='later',
                source_description='test',
                source=EpisodeType.text,
                reference_time=later_aware,
            ),
            RawEpisode(
                name='earlier',
                content='earlier',
                source_description='test',
                source=EpisodeType.text,
                reference_time=earlier_naive,
            ),
        ],
        saga='thread',
        group_id='g1',
    )

    later, earlier = result.episodes
    assert graphiti._get_or_create_saga.await_args.args[2] == earlier_naive
    assert saved_edges == [
        ('HasEpisodeEdge', 'saga-1', earlier.uuid),
        ('NextEpisodeEdge', earlier.uuid, later.uuid),
        ('HasEpisodeEdge', 'saga-1', later.uuid),
    ]
    assert (saga_node.first_episode_uuid, saga_node.last_episode_uuid) == (
        earlier.uuid,
        later.uuid,
    )
