"""Tests for required MCP groups and group-aware Graphiti calls.

FalkorDB stores each non-default group_id in its own graph (FalkorDriver.clone).
These tests verify that the tools pass the requested group and route calls to its graph.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import graphiti_mcp_server as server
from config.schema import GraphitiConfig, RerankerConfig


class FakeGraphitiService:
    def __init__(self, client=None, config=None):
        self.client = client or SimpleNamespace()
        self.config = config or GraphitiConfig()

    async def get_client(self):
        return self.client


GROUP_TOOLS = [
    ('add_memory', {'name': 'episode', 'episode_body': 'content'}, 'group_id', ''),
    ('search_nodes', {'query': 'query'}, 'group_ids', []),
    ('search_nodes', {'query': 'query'}, 'group_ids', ''),
    ('search_memory_facts', {'query': 'query'}, 'group_ids', []),
    ('search_memory_facts', {'query': 'query'}, 'group_ids', ''),
    ('delete_entity_edge', {'uuid': 'edge'}, 'group_id', ''),
    ('delete_episode', {'uuid': 'episode'}, 'group_id', ''),
    ('get_entity_edge', {'uuid': 'edge'}, 'group_id', ''),
    ('get_episodes', {}, 'group_ids', []),
    ('get_episodes', {}, 'group_ids', ''),
    ('summarize_saga', {'saga_name': 'saga'}, 'group_id', ''),
    ('build_communities', {}, 'group_ids', []),
    ('build_communities', {}, 'group_ids', ''),
    (
        'add_triplet',
        {
            'source_node_name': 'source',
            'edge_name': 'RELATED_TO',
            'fact': 'source is related to target',
            'target_node_name': 'target',
        },
        'group_id',
        '',
    ),
    ('get_episode_entities', {'episode_uuids': ['episode']}, 'group_id', ''),
    ('clear_graph', {}, 'group_ids', []),
    ('clear_graph', {}, 'group_ids', ''),
]


@pytest.mark.parametrize('tool_name', ['search_nodes', 'search_memory_facts'])
@pytest.mark.parametrize(
    ('reranker', 'center_node_uuid', 'expected'),
    [
        (RerankerConfig(provider='bge'), None, 'cross_encoder'),
        (RerankerConfig(model='custom-model'), None, 'cross_encoder'),
        (RerankerConfig(), None, 'rrf'),
        (RerankerConfig(provider='bge'), 'center', 'node_distance'),
    ],
)
async def test_search_selects_reranker(
    tool_name, reranker, center_node_uuid, expected, monkeypatch
):
    search = AsyncMock(return_value=SimpleNamespace(nodes=[], edges=[]))
    service = FakeGraphitiService(SimpleNamespace(search=search), GraphitiConfig(reranker=reranker))
    monkeypatch.setattr(server, 'graphiti_service', service)

    response = await getattr(server, tool_name)(
        query='query', group_ids=['group-a'], center_node_uuid=center_node_uuid
    )

    assert not response.get('error')
    assert search.await_args is not None
    assert search.await_args.kwargs['reranker'] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(('tool_name', 'arguments', 'group_key', 'empty_value'), GROUP_TOOLS)
async def test_group_tools_require_non_empty_groups(
    tool_name, arguments, group_key, empty_value, monkeypatch
):
    with pytest.raises(ToolError):
        await server.mcp.call_tool(tool_name, arguments)

    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService())
    monkeypatch.setattr(server, 'queue_service', object())
    response = await getattr(server, tool_name)(**arguments, **{group_key: empty_value})
    assert response.get('error')


@pytest.mark.asyncio
async def test_get_episodes_queries_each_group_and_sorts_before_truncating(monkeypatch):
    calls = []
    newest = SimpleNamespace(
        uuid='newest',
        name='newest',
        content='newest',
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        source=SimpleNamespace(value='text'),
        source_description='test',
        group_id='group-b',
    )
    older = SimpleNamespace(
        uuid='older',
        name='older',
        content='older',
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
        source=SimpleNamespace(value='text'),
        source_description='test',
        group_id='group-a',
    )

    async def get_by_group_ids(group_ids, limit=None):
        calls.append((group_ids, limit))
        return {'group-a': [older], 'group-b': [newest]}[group_ids[0]]

    client = SimpleNamespace(
        nodes=SimpleNamespace(episode=SimpleNamespace(get_by_group_ids=get_by_group_ids))
    )
    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService(client))

    response = await server.get_episodes(group_ids=['group-a', 'group-b'], max_episodes=1)

    assert calls == [(['group-a'], 1), (['group-b'], 1)]
    episodes_response = cast(dict[str, Any], response)
    assert [episode['uuid'] for episode in episodes_response['episodes']] == ['newest']


@pytest.mark.asyncio
async def test_clear_graph_uses_a_driver_for_each_group(monkeypatch):
    class Driver:
        def __init__(self, database='default'):
            self.database = database

        def clone(self, database):
            return Driver(database)

    client = SimpleNamespace(driver=Driver())
    calls = []

    async def clear_data(driver, group_ids):
        calls.append((driver.database, group_ids))

    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService(client))
    monkeypatch.setattr(server, 'clear_data', clear_data)

    await server.clear_graph(group_ids=['group-a', 'group-b'])

    assert calls == [('group-a', ['group-a']), ('group-b', ['group-b'])]


@pytest.mark.asyncio
async def test_entity_edge_calls_use_the_group_namespace(monkeypatch):
    calls = []
    edge = SimpleNamespace(uuid='edge')

    async def get_by_uuid(uuid, group_id):
        calls.append(('get', uuid, group_id))
        return edge

    async def delete(entity_edge):
        calls.append(('delete', entity_edge))

    entity_namespace = SimpleNamespace(get_by_uuid=get_by_uuid, delete=delete)
    client = SimpleNamespace(edges=SimpleNamespace(entity=entity_namespace))
    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService(client))
    monkeypatch.setattr(server, 'format_fact_result', lambda result: {'uuid': result.uuid})

    await server.get_entity_edge('edge', group_id='group-a')
    await server.delete_entity_edge('edge', group_id='group-a')

    assert calls == [
        ('get', 'edge', 'group-a'),
        ('get', 'edge', 'group-a'),
        ('delete', edge),
    ]


@pytest.mark.asyncio
async def test_delete_episode_forwards_the_group(monkeypatch):
    calls = []

    async def remove_episode(uuid, group_id):
        calls.append((uuid, group_id))

    monkeypatch.setattr(
        server,
        'graphiti_service',
        FakeGraphitiService(SimpleNamespace(remove_episode=remove_episode)),
    )

    await server.delete_episode('episode', group_id='group-a')

    assert calls == [('episode', 'group-a')]


@pytest.mark.asyncio
async def test_summarize_saga_forwards_the_group(monkeypatch):
    calls = []
    saga = SimpleNamespace(name='saga', uuid='saga-uuid')
    saga_namespace = SimpleNamespace(
        get_by_group_ids=lambda group_ids: _async_result(calls, ('get', group_ids), [saga])
    )

    async def summarize_saga(uuid, group_id):
        calls.append(('summarize', uuid, group_id))
        return SimpleNamespace(uuid=uuid, name='saga', summary='summary')

    client = SimpleNamespace(
        nodes=SimpleNamespace(saga=saga_namespace), summarize_saga=summarize_saga
    )
    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService(client))

    response = await server.summarize_saga('saga', group_id='group-a')

    assert cast(dict[str, Any], response)['uuid'] == 'saga-uuid'
    assert calls == [('get', ['group-a']), ('summarize', 'saga-uuid', 'group-a')]


@pytest.mark.asyncio
async def test_get_episode_entities_forwards_the_group(monkeypatch):
    calls = []

    async def get_nodes_and_edges_by_episode(uuids, group_id):
        calls.append((uuids, group_id))
        return SimpleNamespace(nodes=[], edges=[])

    client = SimpleNamespace(get_nodes_and_edges_by_episode=get_nodes_and_edges_by_episode)
    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService(client))

    await server.get_episode_entities(['episode'], group_id='group-a')

    assert calls == [(['episode'], 'group-a')]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('center_node_uuid', 'expected_reranker'),
    [(None, 'rrf'), ('center-node', 'node_distance')],
)
async def test_search_memory_facts_uses_center_node_reranker(
    center_node_uuid, expected_reranker, monkeypatch
):
    calls = []

    async def search(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(edges=[])

    monkeypatch.setattr(
        server, 'graphiti_service', FakeGraphitiService(SimpleNamespace(search=search))
    )

    await server.search_memory_facts(
        query='query',
        group_ids=['group-a'],
        center_node_uuid=center_node_uuid,
    )

    assert calls[0]['reranker'] == expected_reranker


async def _async_result(calls, call, result):
    calls.append(call)
    return result


@pytest.mark.asyncio
async def test_add_triplet_uses_a_group_scoped_client(monkeypatch):
    calls = []

    class Driver:
        def __init__(self, database='default'):
            self.database = database

        def clone(self, database):
            return Driver(database)

    class Clients:
        def __init__(self, driver):
            self.driver = driver

        def model_copy(self, update):
            return Clients(update['driver'])

    class Client:
        def __init__(self, driver, calls):
            self.driver = driver
            self.clients = Clients(driver)
            self.calls = calls

        async def add_triplet(self, source_node, edge, target_node):
            self.calls.append((self.driver.database, edge.group_id))
            return SimpleNamespace(nodes=[], edges=[])

    client = Client(Driver(), calls)
    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService(client))
    monkeypatch.setattr(server, 'to_node_result', lambda node: node)
    monkeypatch.setattr(server, 'to_edge_result', lambda edge: edge)

    await server.add_triplet(
        'source', 'RELATED_TO', 'source is related to target', 'target', group_id='group-a'
    )

    assert calls == [('group-a', 'group-a')]
