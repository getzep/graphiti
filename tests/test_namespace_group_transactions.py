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
class TransactionNamespace:
    def __init__(self, driver: FakeFalkorDriver):
        self._driver = driver

    async def write(self, group_id: str, tx=None):
        return self._driver._database


@pytest.mark.asyncio
async def test_grouped_namespace_accepts_transaction_for_target_graph():
    namespace = TransactionNamespace(FakeFalkorDriver())
    tx = SimpleNamespace(graph=SimpleNamespace(name='group-a'))

    assert await namespace.write('group-a', tx=tx) == 'group-a'


@pytest.mark.asyncio
async def test_grouped_namespace_rejects_transaction_for_another_graph():
    namespace = TransactionNamespace(FakeFalkorDriver())
    tx = SimpleNamespace(graph=SimpleNamespace(name='group-b'))

    with pytest.raises(ValueError, match='applies to one graph.*group-a'):
        await namespace.write('group-a', tx=tx)


@pytest.mark.asyncio
async def test_grouped_namespace_checks_base_database_when_transaction_has_no_graph_name():
    namespace = TransactionNamespace(FakeFalkorDriver(database='group-a'))

    assert await namespace.write('group-a', tx=SimpleNamespace()) == 'group-a'

    namespace = TransactionNamespace(FakeFalkorDriver(database='default_db'))
    with pytest.raises(ValueError, match='applies to one graph.*group-a'):
        await namespace.write('group-a', tx=SimpleNamespace())
