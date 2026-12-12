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

# Tests for the `MATCH`-only update queries and for the write time limit.

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.falkordb_driver import FalkorDriver, FalkorDriverSession
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.models.edges.edge_db_queries import (
    get_entity_edge_save_bulk_query,
    get_entity_edge_update_bulk_query,
)
from graphiti_core.models.nodes.node_db_queries import (
    get_entity_node_save_bulk_query,
    get_entity_node_update_bulk_query,
)
from graphiti_core.nodes import EntityNode
from graphiti_core.utils import bulk_utils
from graphiti_core.utils.bulk_utils import (
    add_nodes_and_edges_bulk,
    update_entity_edges_tx,
    update_entity_nodes_tx,
)
from tests.ingestion.ingestion_fixtures import GROUP, T0

NODES = [{'uuid': 'n1', 'name': 'Ana', 'labels': ['Entity', 'Person']}]


def query_text(queries) -> str:
    if isinstance(queries, str):
        return queries
    return '\n'.join(query[0] if isinstance(query, tuple) else query for query in queries)


@pytest.mark.parametrize('provider', list(GraphProvider))
def test_edge_update_query_has_no_merge(provider):
    save = get_entity_edge_save_bulk_query(provider)
    update = get_entity_edge_update_bulk_query(provider)
    assert 'MERGE' in save
    assert 'MERGE' not in update
    # The update query is the save query with one word changed.
    assert update == save.replace('MERGE (source)-[', 'MATCH (source)-[')


@pytest.mark.parametrize('provider', list(GraphProvider))
def test_node_update_query_has_no_merge(provider):
    save = get_entity_node_save_bulk_query(provider, NODES)
    update = get_entity_node_update_bulk_query(provider, NODES)
    assert type(update) is type(save)
    assert 'MERGE' in query_text(save)
    assert 'MERGE' not in query_text(update)
    assert query_text(update) == query_text(save).replace(
        'MERGE (n:Entity {uuid: ', 'MATCH (n:Entity {uuid: '
    )


class FakeSession:
    def __init__(self):
        self.execute_write = AsyncMock(return_value='result')
        self.close = AsyncMock()


async def test_bulk_write_with_no_timeout_calls_driver_execute_write():
    driver = SimpleNamespace(execute_write=AsyncMock())

    await add_nodes_and_edges_bulk(driver, [], [], [], [], AsyncMock())

    args, kwargs = driver.execute_write.await_args
    assert args[0] is bulk_utils.add_nodes_and_edges_bulk_tx
    assert kwargs == {'timeout': None, 'driver': driver}


async def test_driver_execute_write_without_timeout_closes_the_session():
    session = FakeSession()
    driver = SimpleNamespace(session=lambda: session)

    async def work(tx, value):
        return value

    assert await GraphDriver.execute_write(driver, work, 'x') == 'result'
    session.execute_write.assert_awaited_once_with(work, 'x')
    session.close.assert_awaited_once()


async def test_neo4j_write_gets_the_limit_as_transaction_timeout():
    session = FakeSession()
    driver = SimpleNamespace(session=lambda: session)

    async def work(tx, value):
        return value

    assert await Neo4jDriver.execute_write(driver, work, 'x', timeout=7.5) == 'result'
    wrapped = session.execute_write.await_args.args[0]
    assert wrapped.timeout == 7.5
    assert session.execute_write.await_args.args[1:] == ('x',)
    session.close.assert_awaited_once()


async def test_falkordb_write_gets_the_limit_as_query_timeout():
    graph = SimpleNamespace(query=AsyncMock())
    session = FalkorDriverSession(graph)  # type: ignore[arg-type]
    driver = SimpleNamespace(session=lambda: session)

    async def work(tx):
        await tx.run('RETURN 1', value=1)

    await FalkorDriver.execute_write(driver, work, timeout=2.5)
    assert graph.query.await_args.kwargs == {'timeout': 2500}

    # A session with no limit sends no timeout argument.
    plain_graph = SimpleNamespace(query=AsyncMock())
    await FalkorDriverSession(plain_graph).run('RETURN 1', value=1)  # type: ignore[arg-type]
    assert plain_graph.query.await_args.kwargs == {}


async def test_write_is_cancelled_at_the_limit_on_a_driver_with_no_server_limit():
    import asyncio

    class SlowSession(FakeSession):
        def __init__(self):
            super().__init__()

            async def slow(func, *args, **kwargs):
                await asyncio.sleep(5)

            self.execute_write = slow

    session = SlowSession()
    driver = SimpleNamespace(session=lambda: session)
    with pytest.raises(asyncio.TimeoutError):
        await GraphDriver.execute_write(driver, AsyncMock(), timeout=0.05)
    session.close.assert_awaited_once()


async def test_update_functions_call_graph_ops_of_the_driver():
    graph_ops = SimpleNamespace(
        update_entity_nodes_bulk=AsyncMock(),
        update_entity_edges_bulk=AsyncMock(),
    )
    driver = MagicMock(graph_ops=graph_ops)
    embedder = MagicMock()
    node = EntityNode(uuid='n1', name='Acme', group_id=GROUP, name_embedding=[0.1, 0.2])
    edge = EntityEdge(
        uuid='e1',
        group_id=GROUP,
        source_node_uuid='n1',
        target_node_uuid='n2',
        name='RELATES',
        fact='fact',
        created_at=T0,
        fact_embedding=[0.1, 0.2],
    )
    tx = MagicMock()
    tx.run = AsyncMock()

    await update_entity_nodes_tx(tx, [node], embedder, driver)
    await update_entity_edges_tx(tx, [edge], embedder, driver)

    node_records = graph_ops.update_entity_nodes_bulk.await_args.args[2]
    edge_records = graph_ops.update_entity_edges_bulk.await_args.args[2]
    assert graph_ops.update_entity_nodes_bulk.await_args.args[:2] == (driver, tx)
    assert graph_ops.update_entity_edges_bulk.await_args.args[:2] == (driver, tx)
    assert node_records[0]['uuid'] == 'n1'
    assert edge_records[0]['uuid'] == 'e1'
    tx.run.assert_not_awaited()
