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

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip('relate')

from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: E402
from graphiti_core.driver.relate_driver import RelateDriver  # noqa: E402
from graphiti_core.embedder.client import EmbedderClient  # noqa: E402
from graphiti_core.graphiti import Graphiti  # noqa: E402
from graphiti_core.ingestion.change_set import ChangeSet, SagaLink  # noqa: E402
from graphiti_core.ingestion.config import ConcurrentIngestionConfig  # noqa: E402
from graphiti_core.ingestion.phases import _write_saga_links  # noqa: E402
from graphiti_core.llm_client import LLMClient  # noqa: E402
from graphiti_core.nodes import EpisodeType, EpisodicNode, SagaNode  # noqa: E402
from graphiti_core.saga_utils import plan_saga_links  # noqa: E402
from graphiti_core.utils.bulk_utils import RawEpisode  # noqa: E402
from tests.llm_runtime_helpers import make_llm_runtime  # noqa: E402

GROUP = 'saga-order-test'


class _StubEmbedder(EmbedderClient):
    async def create(self, input_data):
        return [1.0, 0.0, 0.0]

    async def create_batch(self, input_data_list):
        return [[1.0, 0.0, 0.0] for _ in input_data_list]


def _make_graphiti(
    driver: RelateDriver,
    *,
    concurrent: bool = False,
) -> Graphiti:
    async def generate_response(_messages, *, prompt_name=None, **_kwargs):
        if prompt_name and 'extract_nodes_and_edges' in prompt_name:
            return {'extracted_entities': [], 'edges': []}
        if prompt_name and 'extract_nodes' in prompt_name:
            return {'extracted_entities': []}
        if prompt_name and 'extract_edges' in prompt_name:
            return {'edges': []}
        return {'extracted_entities': [], 'edges': []}

    llm_client = Mock(spec=LLMClient)
    llm_client.generate_response = AsyncMock(side_effect=generate_response)
    config = (
        ConcurrentIngestionConfig(window=4, poll_interval_seconds=0.001) if concurrent else None
    )
    return Graphiti(
        graph_driver=driver,
        llm_runtime=make_llm_runtime(llm_client),
        embedder=_StubEmbedder(),
        cross_encoder=Mock(spec=CrossEncoderClient),
        concurrent_ingestion=config,
    )


async def _next_episode_pairs(driver: RelateDriver, group_id: str) -> list[tuple[str, str]]:
    edges = await driver.next_episode_edge_ops.get_by_group_ids(driver, [group_id])
    return sorted((edge.source_node_uuid, edge.target_node_uuid) for edge in edges)


async def _assert_chain(
    driver: RelateDriver,
    saga_name: str,
    expected_uuids: list[str],
    group_id: str = GROUP,
) -> SagaNode:
    saga = await driver.saga_node_ops.get_by_name(driver, saga_name, group_id)
    assert saga is not None
    assert saga.first_episode_uuid == expected_uuids[0]
    assert saga.last_episode_uuid == expected_uuids[-1]

    expected_pairs = sorted(zip(expected_uuids, expected_uuids[1:], strict=False))
    actual_pairs = await _next_episode_pairs(driver, group_id)
    assert actual_pairs == expected_pairs

    has_edges = await driver.has_episode_edge_ops.get_by_group_ids(driver, [group_id])
    linked_episodes = {
        edge.target_node_uuid for edge in has_edges if edge.source_node_uuid == saga.uuid
    }
    assert linked_episodes == set(expected_uuids)
    return saga


@pytest.fixture
async def driver():
    instance = await RelateDriver.open(':memory:')
    try:
        yield instance
    finally:
        await instance.close()


@pytest.mark.parametrize('concurrent', [False, True], ids=['serial', 'concurrent'])
async def test_add_episode_backfill_prepends_before_existing(
    driver: RelateDriver, concurrent: bool
):
    """Issue #2445 minimal repro: adding day-2 then day-1 must yield day-1 -> day-2."""
    graphiti = _make_graphiti(driver, concurrent=concurrent)
    day2 = (
        await graphiti.add_episode(
            name='day-2',
            episode_body='Day 2 update',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 2, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
        )
    ).episode
    day1 = (
        await graphiti.add_episode(
            name='day-1',
            episode_body='Day 1 update',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
        )
    ).episode

    await _assert_chain(driver, 'onboarding', [day1.uuid, day2.uuid])


@pytest.mark.parametrize('concurrent', [False, True], ids=['serial', 'concurrent'])
async def test_add_episode_backfill_splices_middle_and_removes_bridging_edge(
    driver: RelateDriver, concurrent: bool
):
    """Adding day-3, day-1, then day-2 splices day-2 between day-1 and day-3."""
    graphiti = _make_graphiti(driver, concurrent=concurrent)
    day3 = (
        await graphiti.add_episode(
            name='day-3',
            episode_body='Day 3',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 3, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
        )
    ).episode
    day1 = (
        await graphiti.add_episode(
            name='day-1',
            episode_body='Day 1',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
        )
    ).episode
    day2 = (
        await graphiti.add_episode(
            name='day-2',
            episode_body='Day 2',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 2, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
        )
    ).episode

    await _assert_chain(driver, 'onboarding', [day1.uuid, day2.uuid, day3.uuid])


@pytest.mark.parametrize('concurrent', [False, True], ids=['serial', 'concurrent'])
async def test_add_episode_explicit_saga_previous_splices_without_fork(
    driver: RelateDriver, concurrent: bool
):
    """Explicit saga_previous_episode_uuid splices after that episode without forking."""
    graphiti = _make_graphiti(driver, concurrent=concurrent)
    day1 = (
        await graphiti.add_episode(
            name='day-1',
            episode_body='Day 1',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
        )
    ).episode
    day3 = (
        await graphiti.add_episode(
            name='day-3',
            episode_body='Day 3',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 3, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
            saga_previous_episode_uuid=day1.uuid,
        )
    ).episode
    day2 = (
        await graphiti.add_episode(
            name='day-2',
            episode_body='Day 2',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 2, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
            saga_previous_episode_uuid=day1.uuid,
        )
    ).episode

    await _assert_chain(driver, 'onboarding', [day1.uuid, day2.uuid, day3.uuid])

    day4 = (
        await graphiti.add_episode(
            name='day-4',
            episode_body='Day 4',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 4, tzinfo=UTC),
            group_id=GROUP,
            saga='onboarding',
            saga_previous_episode_uuid=day3.uuid,
        )
    ).episode

    await _assert_chain(driver, 'onboarding', [day1.uuid, day2.uuid, day3.uuid, day4.uuid])


@pytest.mark.parametrize('concurrent', [False, True], ids=['serial', 'concurrent'])
async def test_add_episode_equal_valid_at_preserves_chain_order(
    driver: RelateDriver, concurrent: bool
):
    """Equal valid_at ties insert after existing tied episodes without creating forks."""
    graphiti = _make_graphiti(driver, concurrent=concurrent)
    t_mid = datetime(2026, 1, 2, tzinfo=UTC)
    t_end = datetime(2026, 1, 3, tzinfo=UTC)
    t_start = datetime(2026, 1, 1, tzinfo=UTC)

    # Bulk-add two episodes sharing identical valid_at AND created_at.
    bulk_res = await graphiti.add_episode_bulk(
        bulk_episodes=[
            RawEpisode(
                name='mid-a',
                content='A',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=t_mid,
            ),
            RawEpisode(
                name='mid-b',
                content='B',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=t_mid,
            ),
        ],
        group_id=GROUP,
        saga='ties',
    )
    mid_a, mid_b = bulk_res.episodes

    # Append after the tied pair: must link from mid-b (tail of the tie-group), not mid-a.
    end_ep = (
        await graphiti.add_episode(
            name='end',
            episode_body='End',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=t_end,
            group_id=GROUP,
            saga='ties',
        )
    ).episode

    # Prepend before the tied pair: must link to mid-a (head of the tie-group), not mid-b.
    start_ep = (
        await graphiti.add_episode(
            name='start',
            episode_body='Start',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=t_start,
            group_id=GROUP,
            saga='ties',
        )
    ).episode

    # Add another episode at t_mid (later created_at): splices between mid-b and end_ep.
    mid_c = (
        await graphiti.add_episode(
            name='mid-c',
            episode_body='C',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=t_mid,
            group_id=GROUP,
            saga='ties',
        )
    ).episode

    await _assert_chain(
        driver,
        'ties',
        [start_ep.uuid, mid_a.uuid, mid_b.uuid, mid_c.uuid, end_ep.uuid],
    )


@pytest.mark.parametrize('concurrent', [False, True], ids=['serial', 'concurrent'])
async def test_add_episode_bulk_backfill_earlier_contiguous_block(
    driver: RelateDriver, concurrent: bool
):
    """A bulk backfill of an earlier window links before the existing saga episodes."""
    graphiti = _make_graphiti(driver, concurrent=concurrent)
    day4 = (
        await graphiti.add_episode(
            name='day-4',
            episode_body='Day 4',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 4, tzinfo=UTC),
            group_id=GROUP,
            saga='bulk-earlier',
        )
    ).episode
    day5 = (
        await graphiti.add_episode(
            name='day-5',
            episode_body='Day 5',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 5, tzinfo=UTC),
            group_id=GROUP,
            saga='bulk-earlier',
        )
    ).episode

    bulk_res = await graphiti.add_episode_bulk(
        bulk_episodes=[
            RawEpisode(
                name='day-3',
                content='Day 3',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=datetime(2026, 1, 3, tzinfo=UTC),
            ),
            RawEpisode(
                name='day-1',
                content='Day 1',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            ),
            RawEpisode(
                name='day-2',
                content='Day 2',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=datetime(2026, 1, 2, tzinfo=UTC),
            ),
        ],
        group_id=GROUP,
        saga='bulk-earlier',
    )
    by_name = {ep.name: ep.uuid for ep in bulk_res.episodes}

    await _assert_chain(
        driver,
        'bulk-earlier',
        [by_name['day-1'], by_name['day-2'], by_name['day-3'], day4.uuid, day5.uuid],
    )


@pytest.mark.parametrize('concurrent', [False, True], ids=['serial', 'concurrent'])
async def test_add_episode_bulk_backfill_interleaved_across_existing(
    driver: RelateDriver, concurrent: bool
):
    """A bulk batch whose valid_at range spans existing episodes splices every gap cleanly."""
    graphiti = _make_graphiti(driver, concurrent=concurrent)
    day2 = (
        await graphiti.add_episode(
            name='day-2',
            episode_body='Day 2',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 2, tzinfo=UTC),
            group_id=GROUP,
            saga='bulk-interleaved',
        )
    ).episode
    day4 = (
        await graphiti.add_episode(
            name='day-4',
            episode_body='Day 4',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 4, tzinfo=UTC),
            group_id=GROUP,
            saga='bulk-interleaved',
        )
    ).episode

    bulk_res = await graphiti.add_episode_bulk(
        bulk_episodes=[
            RawEpisode(
                name='day-5',
                content='Day 5',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=datetime(2026, 1, 5, tzinfo=UTC),
            ),
            RawEpisode(
                name='day-1',
                content='Day 1',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            ),
            RawEpisode(
                name='day-3b',
                content='Day 3 afternoon',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=datetime(2026, 1, 3, 12, tzinfo=UTC),
            ),
            RawEpisode(
                name='day-3a',
                content='Day 3 morning',
                source=EpisodeType.text,
                source_description='chat',
                reference_time=datetime(2026, 1, 3, 6, tzinfo=UTC),
            ),
        ],
        group_id=GROUP,
        saga='bulk-interleaved',
    )
    by_name = {ep.name: ep.uuid for ep in bulk_res.episodes}

    await _assert_chain(
        driver,
        'bulk-interleaved',
        [
            by_name['day-1'],
            day2.uuid,
            by_name['day-3a'],
            by_name['day-3b'],
            day4.uuid,
            by_name['day-5'],
        ],
    )


async def test_add_episode_with_saga_node_object_backfill(driver: RelateDriver):
    """Passing a SagaNode object directly preserves chronological first/last endpoints."""
    graphiti = _make_graphiti(driver, concurrent=False)
    saga = SagaNode(
        name='explicit-saga',
        group_id=GROUP,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    await driver.saga_node_ops.save(driver, saga)

    day2 = (
        await graphiti.add_episode(
            name='day-2',
            episode_body='Day 2',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 2, tzinfo=UTC),
            group_id=GROUP,
            saga=saga,
        )
    ).episode
    day1 = (
        await graphiti.add_episode(
            name='day-1',
            episode_body='Day 1',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            group_id=GROUP,
            saga=saga,
        )
    ).episode

    await _assert_chain(driver, 'explicit-saga', [day1.uuid, day2.uuid])
    assert saga.first_episode_uuid == day1.uuid
    assert saga.last_episode_uuid == day2.uuid


async def test_add_episode_backfill_handles_non_utc_offsets(driver: RelateDriver):
    """Episodes with non-UTC offsets sort and splice by true UTC instant."""
    graphiti = _make_graphiti(driver, concurrent=False)
    utc_midnight = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)
    earlier_in_utc = datetime(2026, 1, 2, 1, 0, tzinfo=timezone(timedelta(hours=5)))  # Jan 1 20:00Z

    ep_later = (
        await graphiti.add_episode(
            name='later-utc',
            episode_body='Jan 2 00:00 UTC',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=utc_midnight,
            group_id=GROUP,
            saga='tz-saga',
        )
    ).episode
    ep_earlier = (
        await graphiti.add_episode(
            name='earlier-plus5',
            episode_body='Jan 2 01:00+05:00 (= Jan 1 20:00 UTC)',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=earlier_in_utc,
            group_id=GROUP,
            saga='tz-saga',
        )
    ).episode

    await _assert_chain(driver, 'tz-saga', [ep_earlier.uuid, ep_later.uuid])


async def test_saga_splice_isolates_groups(driver: RelateDriver):
    """Backfilling a saga in one group must not read or mutate another group's saga."""
    graphiti = _make_graphiti(driver, concurrent=False)
    group_a = 'group-a'
    group_b = 'group-b'

    a3 = (
        await graphiti.add_episode(
            name='a-3',
            episode_body='A3',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 3, tzinfo=UTC),
            group_id=group_a,
            saga='shared-name',
        )
    ).episode
    b2 = (
        await graphiti.add_episode(
            name='b-2',
            episode_body='B2',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 2, tzinfo=UTC),
            group_id=group_b,
            saga='shared-name',
        )
    ).episode
    a1 = (
        await graphiti.add_episode(
            name='a-1',
            episode_body='A1',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            group_id=group_a,
            saga='shared-name',
        )
    ).episode

    await _assert_chain(driver, 'shared-name', [a1.uuid, a3.uuid], group_id=group_a)
    await _assert_chain(driver, 'shared-name', [b2.uuid], group_id=group_b)


async def test_concurrent_saga_splice_change_set_round_trip_and_idempotent_retry(
    driver: RelateDriver,
):
    """Serialized splice ChangeSet round-trips and re-applies idempotently after a crash."""
    graphiti = _make_graphiti(driver, concurrent=False)
    day1 = (
        await graphiti.add_episode(
            name='day-1',
            episode_body='Day 1',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            group_id=GROUP,
            saga='retry-saga',
        )
    ).episode
    day3 = (
        await graphiti.add_episode(
            name='day-3',
            episode_body='Day 3',
            source=EpisodeType.text,
            source_description='chat',
            reference_time=datetime(2026, 1, 3, tzinfo=UTC),
            group_id=GROUP,
            saga='retry-saga',
        )
    ).episode
    saga = await driver.saga_node_ops.get_by_name(driver, 'retry-saga', GROUP)
    assert saga is not None

    now = datetime(2026, 1, 4, tzinfo=UTC)
    day2 = EpisodicNode(
        name='day-2',
        group_id=GROUP,
        source=EpisodeType.text,
        source_description='chat',
        content='Day 2',
        created_at=now,
        valid_at=datetime(2026, 1, 2, tzinfo=UTC),
    )
    await driver.episode_node_ops.save(driver, day2)

    link = SagaLink(
        saga_uuid=saga.uuid,
        episode_uuid=day2.uuid,
        previous_episode_uuid=day1.uuid,
        next_episode_uuid=day3.uuid,
        has_episode_edge_uuid='has-day2',
        next_episode_edge_uuid='next-day1-day2',
        to_next_episode_edge_uuid='next-day2-day3',
        replaced_next_episode_target_uuid=day3.uuid,
        created_at=now,
    )
    change_set = ChangeSet(
        group_id=GROUP,
        unit_id='u-retry',
        seq=1,
        snapshot_seq=0,
        analysis_started_at=0.0,
        episodes=[day2],
        saga_links=[link],
        saga_node=saga,
        create_saga=False,
    )

    reloaded = ChangeSet.from_bytes(change_set.to_bytes())
    assert reloaded.saga_links == [link]

    async def budget() -> float:
        return 10.0

    # Apply twice to simulate crash recovery after partial/complete write.
    await _write_saga_links(graphiti.clients, reloaded, budget)
    await _write_saga_links(graphiti.clients, reloaded, budget)

    await _assert_chain(driver, 'retry-saga', [day1.uuid, day2.uuid, day3.uuid])
    edges = await driver.next_episode_edge_ops.get_by_group_ids(driver, [GROUP])
    assert len(edges) == 2


async def test_plan_saga_links_contiguous_bulk_uses_constant_lookups():
    """Contiguous bulk batches only query boundary episodes (O(1) lookups)."""
    now = datetime(2026, 1, 10, tzinfo=UTC)
    episodes = [
        EpisodicNode(
            uuid=f'ep-{i}',
            name=f'ep-{i}',
            group_id=GROUP,
            source=EpisodeType.text,
            source_description='chat',
            content=f'body {i}',
            created_at=now,
            valid_at=datetime(2026, 1, i + 1, tzinfo=UTC),
        )
        for i in range(10)
    ]
    find_previous = AsyncMock(return_value='existing-head')
    find_next = AsyncMock(return_value='existing-tail')
    find_next_after = AsyncMock(return_value=None)

    links = await plan_saga_links(
        'saga-1',
        episodes,
        now,
        find_previous=find_previous,
        find_next=find_next,
        find_next_after=find_next_after,
    )

    assert find_previous.await_count == 2
    assert find_next.await_count == 2
    find_next_after.assert_not_awaited()
    assert len(links) == 10
    assert links[0].previous_episode_uuid == 'existing-head'
    assert links[0].replaced_next_episode_target_uuid == 'existing-tail'
    assert links[0].next_episode_uuid is None
    assert links[-1].previous_episode_uuid == 'ep-8'
    assert links[-1].next_episode_uuid == 'existing-tail'
    assert links[-1].to_next_episode_edge_uuid is not None
    assert all(link.replaced_next_episode_target_uuid is None for link in links[1:])
