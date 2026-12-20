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
