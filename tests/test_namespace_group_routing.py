from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.namespaces.routing import route_grouped_namespace


class FakeFalkorDriver:
    provider = GraphProvider.FALKORDB

    def __init__(self, database: str = 'default_db'):
        self._database = database

    @property
    def database(self) -> str:
        return self._database

    def clone(self, database: str):
        return FakeFalkorDriver(database)


@route_grouped_namespace
class GroupedNamespace:
    def __init__(
        self,
        driver: FakeFalkorDriver,
        items_by_group: dict[str, list[str]] | None = None,
    ):
        self._driver = driver
        self._items_by_group = items_by_group or {}

    async def get_by_group_ids(
        self,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ):
        items = [
            SimpleNamespace(uuid=uuid)
            for uuid in self._items_by_group[group_ids[0]]
            if uuid_cursor is None or uuid < uuid_cursor
        ]
        return items if limit is None else items[:limit]


@pytest.mark.asyncio
async def test_grouped_namespace_merges_one_global_uuid_page_without_skips():
    namespace = GroupedNamespace(
        FakeFalkorDriver(),
        {'group-a': ['f', 'd', 'b'], 'group-b': ['e', 'c', 'a']},
    )

    first_page = await namespace.get_by_group_ids(['group-a', 'group-b'], limit=2)
    second_page = await namespace.get_by_group_ids(
        ['group-a', 'group-b'], limit=2, uuid_cursor=first_page[-1].uuid
    )
    third_page = await namespace.get_by_group_ids(
        ['group-a', 'group-b'], limit=2, uuid_cursor=second_page[-1].uuid
    )

    assert [item.uuid for item in first_page] == ['f', 'e']
    assert [item.uuid for item in second_page] == ['d', 'c']
    assert [item.uuid for item in third_page] == ['b', 'a']


@pytest.mark.asyncio
async def test_grouped_namespace_keeps_concatenation_when_limit_is_none():
    namespace = GroupedNamespace(
        FakeFalkorDriver(),
        {'group-a': ['f', 'd'], 'group-b': ['e', 'c']},
    )

    items = await namespace.get_by_group_ids(['group-a', 'group-b'])

    assert [item.uuid for item in items] == ['f', 'd', 'e', 'c']


@route_grouped_namespace
class EpisodeNamespace:
    def __init__(
        self, driver: FakeFalkorDriver, episodes_by_group: dict[str, list[SimpleNamespace]]
    ):
        self._driver = driver
        self._episodes_by_group = episodes_by_group

    async def retrieve_episodes(
        self,
        reference_time: datetime,
        last_n: int = 3,
        *,
        group_ids: list[str],
    ):
        # Like the episode operations: the last_n most recent episodes, newest first.
        episodes = [
            episode
            for episode in self._episodes_by_group[group_ids[0]]
            if episode.valid_at <= reference_time
        ]
        return sorted(episodes, key=lambda episode: episode.valid_at, reverse=True)[:last_n]


def _episode(uuid: str, day: int) -> SimpleNamespace:
    timestamp = datetime(2025, 1, day, tzinfo=UTC)
    return SimpleNamespace(uuid=uuid, valid_at=timestamp, created_at=timestamp)


@pytest.mark.asyncio
async def test_grouped_namespace_applies_last_n_across_groups():
    namespace = EpisodeNamespace(
        FakeFalkorDriver(),
        {
            'group-a': [_episode('a1', 1), _episode('a2', 2), _episode('a5', 5)],
            'group-b': [_episode('b3', 3), _episode('b4', 4), _episode('b6', 6)],
        },
    )
    reference_time = datetime(2025, 2, 1, tzinfo=UTC)

    two = await namespace.retrieve_episodes(
        reference_time, last_n=2, group_ids=['group-a', 'group-b']
    )
    default = await namespace.retrieve_episodes(reference_time, group_ids=['group-a', 'group-b'])

    assert [episode.uuid for episode in two] == ['b6', 'a5']
    assert [episode.uuid for episode in default] == ['b6', 'a5', 'b4']
