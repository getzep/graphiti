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

import pytest

from graphiti_core.decorators import handle_multiple_group_ids
from graphiti_core.driver.driver import GraphProvider


class _FakeDriver:
    def __init__(self, database: str, provider: GraphProvider = GraphProvider.FALKORDB):
        self._database = database
        self.provider = provider
        self.clone_calls: list[str] = []

    def clone(self, database: str) -> '_FakeDriver':
        self.clone_calls.append(database)
        return _FakeDriver(database, self.provider)


class _Host:
    def __init__(self, driver: _FakeDriver):
        self.clients = SimpleNamespace(driver=driver)
        self.max_coroutines = None
        self.seen_drivers: list[str | None] = []

    @handle_multiple_group_ids
    async def search(
        self,
        query: str,
        group_ids: list[str] | None = None,
        driver=None,
    ):
        db = getattr(driver, '_database', None) if driver is not None else None
        self.seen_drivers.append(db)
        return [f'{query}:{db}:{group_ids}']


@pytest.mark.asyncio
async def test_falkor_single_group_id_clones_driver_when_database_differs():
    """Single group_id must route to that graph, not the driver's default (#1659)."""
    driver = _FakeDriver('reggraph')
    host = _Host(driver)

    result = await host.search('q', group_ids=['acptprobe'])

    assert driver.clone_calls == ['acptprobe']
    # Shared driver must not be reassigned (call-scoped clone only)
    assert host.clients.driver is driver
    assert host.clients.driver._database == 'reggraph'
    assert host.seen_drivers == ['acptprobe']
    assert result == ["q:acptprobe:['acptprobe']"]


@pytest.mark.asyncio
async def test_falkor_single_group_id_skips_clone_when_already_on_graph():
    driver = _FakeDriver('acptprobe')
    host = _Host(driver)

    result = await host.search('q', group_ids=['acptprobe'])

    assert driver.clone_calls == []
    assert host.seen_drivers == [None]  # uses default path without injecting driver
    assert result == ["q:None:['acptprobe']"]


@pytest.mark.asyncio
async def test_falkor_multi_group_ids_still_clones_each():
    driver = _FakeDriver('reggraph')
    host = _Host(driver)

    result = await host.search('q', group_ids=['a', 'b'])

    assert driver.clone_calls == ['a', 'b']
    assert host.clients.driver is driver
    assert set(host.seen_drivers) == {'a', 'b'}
    assert sorted(result) == ["q:a:['a']", "q:b:['b']"]


@pytest.mark.asyncio
async def test_non_falkor_single_group_id_is_passthrough():
    driver = _FakeDriver('neo4j', provider=GraphProvider.NEO4J)
    host = _Host(driver)

    result = await host.search('q', group_ids=['tenant'])

    assert driver.clone_calls == []
    assert host.seen_drivers == [None]
    assert result == ["q:None:['tenant']"]


@pytest.mark.asyncio
async def test_falkor_multi_group_ids_with_positional_driver():
    """A positional `driver` must not collide with the injected keyword (#1758).

    The multi-group branch pops `group_ids` from its original positional slot
    and re-invokes `func` with the shifted positional args plus `driver` as a
    keyword — which raised `TypeError: got multiple values for argument
    'driver'` whenever the caller also passed `driver` positionally."""
    driver = _FakeDriver('reggraph')
    host = _Host(driver)

    result = await host.search('q', ['a', 'b'], driver)

    assert driver.clone_calls == ['a', 'b']
    assert host.clients.driver is driver
    assert set(host.seen_drivers) == {'a', 'b'}
    assert sorted(result) == ["q:a:['a']", "q:b:['b']"]


@pytest.mark.asyncio
async def test_falkor_multi_group_ids_with_positional_group_ids_and_kwarg_driver():
    """`group_ids` positional with `driver` as a keyword: the wrapper must keep
    serving positional `group_ids` after the positional-slot pop is replaced by
    name-based binding."""
    driver = _FakeDriver('reggraph')
    host = _Host(driver)

    result = await host.search('q', ['a', 'b'], driver=driver)

    assert driver.clone_calls == ['a', 'b']
    assert host.clients.driver is driver
    assert set(host.seen_drivers) == {'a', 'b'}
    assert sorted(result) == ["q:a:['a']", "q:b:['b']"]


class _EpisodeHost:
    def __init__(self, driver: _FakeDriver, episodes_by_group: dict[str, list[SimpleNamespace]]):
        self.clients = SimpleNamespace(driver=driver)
        self.max_coroutines = None
        self.episodes_by_group = episodes_by_group

    @handle_multiple_group_ids
    async def retrieve_episodes(
        self,
        reference_time: datetime,
        last_n: int = 3,
        *,
        group_ids: list[str],
        driver=None,
    ):
        # Like retrieve_episodes: the last_n most recent episodes, in chronological order.
        episodes = sorted(self.episodes_by_group[group_ids[0]], key=lambda e: e.valid_at)
        return [e for e in episodes if e.valid_at <= reference_time][-last_n:]


def _episode(name: str, day: int) -> SimpleNamespace:
    timestamp = datetime(2025, 1, day, tzinfo=UTC)
    return SimpleNamespace(name=name, valid_at=timestamp, created_at=timestamp)


@pytest.mark.asyncio
async def test_falkor_multi_group_retrieve_episodes_applies_last_n_to_the_merge():
    host = _EpisodeHost(
        _FakeDriver('reggraph'),
        {
            'a': [_episode('a1', 1), _episode('a2', 2), _episode('a5', 5)],
            'b': [_episode('b3', 3), _episode('b4', 4), _episode('b6', 6)],
        },
    )
    reference_time = datetime(2025, 2, 1, tzinfo=UTC)

    two = await host.retrieve_episodes(reference_time, last_n=2, group_ids=['a', 'b'])
    default = await host.retrieve_episodes(reference_time, group_ids=['a', 'b'])

    assert [episode.name for episode in two] == ['a5', 'b6']
    assert [episode.name for episode in default] == ['b4', 'a5', 'b6']

    repeated = await host.retrieve_episodes(reference_time, last_n=2, group_ids=['a', 'b', 'b'])
    assert repeated == two
