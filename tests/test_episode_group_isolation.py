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

# Regression coverage for group-scoped episode UUID resolution.

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

import graphiti_core.graphiti as graphiti_module
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neo4j.operations.entity_edge_ops import Neo4jEntityEdgeOperations
from graphiti_core.driver.neo4j.operations.episode_node_ops import Neo4jEpisodeNodeOperations
from graphiti_core.driver.neo4j.operations.graph_ops import Neo4jGraphMaintenanceOperations
from graphiti_core.driver.neo4j.operations.saga_node_ops import Neo4jSagaNodeOperations
from graphiti_core.driver.operations.episode_node_ops import (
    get_episode_by_uuid,
    get_episodes_by_uuids,
)
from graphiti_core.driver.relate.operations.search_ops import RelateSearchOperations
from graphiti_core.edges import EntityEdge, HasEpisodeEdge
from graphiti_core.errors import EdgeNotFoundError, GroupIdValidationError, NodeNotFoundError
from graphiti_core.models.edges.edge_db_queries import (
    HAS_EPISODE_EDGE_SAVE,
    NEXT_EPISODE_EDGE_SAVE,
)
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode, SagaNode
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.llm_runtime_helpers import make_llm_runtime


def episode_record(uuid: str = 'episode-a', group_id: str = 'group-a') -> dict[str, Any]:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return {
        'uuid': uuid,
        'name': 'episode',
        'group_id': group_id,
        'created_at': now,
        'source': EpisodeType.text.value,
        'source_description': 'test',
        'content': 'safe content',
        'valid_at': now,
        'entity_edges': [],
    }


def entity_edge_record(uuid: str = 'edge-a', group_id: str = 'group-a') -> dict[str, Any]:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    return {
        'uuid': uuid,
        'source_node_uuid': 'source-a',
        'target_node_uuid': 'target-a',
        'fact': 'source relates to target',
        'fact_embedding': None,
        'name': 'RELATED_TO',
        'group_id': group_id,
        'episodes': [],
        'created_at': now,
        'expired_at': None,
        'valid_at': None,
        'invalid_at': None,
        'reference_time': None,
        'attributes': {},
    }


class StubDriver:
    provider = GraphProvider.NEO4J

    def __init__(self, records: list[dict[str, Any]] | None = None):
        self.entity_edge_ops = Neo4jEntityEdgeOperations()
        self.episode_node_ops = Neo4jEpisodeNodeOperations()
        self.entity_node_ops = Mock()
        self.entity_node_ops.get_by_uuid = AsyncMock()
        self.entity_node_ops.delete_by_uuids = AsyncMock()
        self.saga_node_ops = Neo4jSagaNodeOperations()
        self.graph_ops = Neo4jGraphMaintenanceOperations()
        self.records = records or []
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute_query(self, query: str, **params: Any):
        self.calls.append((query, params))
        return self.records, None, None


@pytest.mark.asyncio
async def test_episode_uuid_query_binds_requested_group():
    driver = StubDriver([episode_record()])

    episode = await get_episode_by_uuid(driver, 'episode-a', group_id='group-a')

    query, params = driver.calls[0]
    assert 'group_id: $group_id' in query
    assert params['group_id'] == 'group-a'
    assert episode.group_id == 'group-a'


@pytest.mark.asyncio
async def test_predecessor_list_rejects_missing_scoped_uuid():
    driver = StubDriver([episode_record(), episode_record(uuid='episode-b', group_id='group-b')])

    with pytest.raises(NodeNotFoundError, match='episode-b'):
        await get_episodes_by_uuids(
            driver, ['episode-a', 'episode-b'], group_id='group-a', require_all=True
        )

    query, params = driver.calls[0]
    assert 'AND e.group_id = $group_id' in query
    assert params['group_id'] == 'group-a'


@pytest.mark.asyncio
async def test_custom_episode_lookup_rejects_foreign_result():
    driver = StubDriver()
    driver.episode_node_ops.get_by_uuid = AsyncMock(
        return_value=EpisodicNode(
            uuid='episode-b',
            name='foreign',
            group_id='group-b',
            source=EpisodeType.text,
            source_description='test',
            content='foreign content',
            valid_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    )

    with pytest.raises(NodeNotFoundError, match='episode-b'):
        await get_episode_by_uuid(driver, 'episode-b', group_id='group-a')

    assert driver.calls == []


@pytest.mark.asyncio
async def test_episode_lookup_requires_group_filter():
    driver = StubDriver([episode_record()])

    episode = await driver.episode_node_ops.get_by_uuid(driver, 'episode-a', group_id='group-a')

    query, params = driver.calls[0]
    assert 'group_id: $group_id' in query
    assert params['group_id'] == 'group-a'
    assert episode.uuid == 'episode-a'


@pytest.mark.asyncio
async def test_saga_predecessor_query_binds_saga_and_episode_group():
    driver = StubDriver()
    graphiti = make_bare_graphiti()

    result = await graphiti._saga_get_previous_episode_uuid(
        'saga-a',
        'episode-a',
        'group-a',
        driver=driver,  # type: ignore[arg-type]
    )

    query, params = driver.calls[0]
    assert 'Saga {uuid: $saga_uuid, group_id: $group_id}' in query
    assert 'Episodic {group_id: $group_id}' in query
    assert params['group_id'] == 'group-a'
    assert result is None


@pytest.mark.asyncio
async def test_concurrent_ingestion_rejects_foreign_uuid_before_scheduler():
    driver = StubDriver([episode_record(uuid='episode-b', group_id='group-b')])
    graphiti = make_bare_graphiti()
    graphiti._resolve_request_scope = lambda group_id: (  # type: ignore[method-assign]
        group_id,
        driver,
        object(),
    )
    graphiti._concurrent_ingestion_enabled = lambda group_id: True  # type: ignore[method-assign]
    get_ingestor = Mock(side_effect=AssertionError('scheduler must not run'))
    graphiti._get_concurrent_ingestor = get_ingestor  # type: ignore[method-assign]

    with pytest.raises(NodeNotFoundError, match='episode-b'):
        await graphiti.add_episode(
            name='episode',
            episode_body='caller content',
            source_description='test',
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
            group_id='group-a',
            uuid='episode-b',
        )

    get_ingestor.assert_not_called()


def test_saga_edge_queries_bind_both_endpoints():
    assert 'Saga {uuid: $saga_uuid, group_id: $group_id}' in HAS_EPISODE_EDGE_SAVE
    assert 'Episodic {uuid: $episode_uuid, group_id: $group_id}' in HAS_EPISODE_EDGE_SAVE
    assert 'Episodic {uuid: $source_episode_uuid, group_id: $group_id}' in NEXT_EPISODE_EDGE_SAVE
    assert 'Episodic {uuid: $target_episode_uuid, group_id: $group_id}' in NEXT_EPISODE_EDGE_SAVE


@pytest.mark.asyncio
async def test_triplet_rejects_mismatched_group_before_processing():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    source = EntityNode(name='source', group_id='group-b')
    target = EntityNode(name='target', group_id='group-a')
    edge = EntityEdge(
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='RELATES_TO',
        fact='source relates to target',
        group_id='group-a',
        created_at=now,
    )

    with pytest.raises(ValueError, match='same group'):
        graphiti = make_bare_graphiti()
        await graphiti.add_triplet(source, edge, target)


@pytest.mark.asyncio
async def test_entity_edge_uuid_lookup_filters_requested_group():
    driver = StubDriver([entity_edge_record()])

    edge = await driver.entity_edge_ops.get_by_uuid(driver, 'edge-a', group_id='group-a')

    query, params = driver.calls[0]
    assert 'group_id: $group_id' in query
    assert params['group_id'] == 'group-a'
    assert edge.group_id == 'group-a'


@pytest.mark.asyncio
async def test_entity_edge_uuid_lookup_rejects_foreign_query_result():
    driver = StubDriver([entity_edge_record(group_id='group-b')])

    with pytest.raises(EdgeNotFoundError, match='edge-a'):
        await driver.entity_edge_ops.get_by_uuid(driver, 'edge-a', group_id='group-a')


@pytest.mark.asyncio
async def test_entity_edge_uuid_lookup_requires_group_filter():
    driver = StubDriver([entity_edge_record(group_id='group-b')])

    with pytest.raises(EdgeNotFoundError, match='edge-a'):
        await driver.entity_edge_ops.get_by_uuid(driver, 'edge-a', group_id='group-a')

    query, params = driver.calls[0]
    assert 'group_id: $group_id' in query
    assert params['group_id'] == 'group-a'


@pytest.mark.asyncio
async def test_entity_edge_bulk_lookup_filters_foreign_edges():
    driver = StubDriver(
        [entity_edge_record(), entity_edge_record(uuid='edge-b', group_id='group-b')]
    )

    edges = await driver.entity_edge_ops.get_by_uuids(
        driver, ['edge-a', 'edge-b'], group_id='group-a'
    )

    query, params = driver.calls[0]
    assert 'AND e.group_id = $group_id' in query
    assert params['group_id'] == 'group-a'
    assert [edge.uuid for edge in edges] == ['edge-a']


@pytest.mark.asyncio
async def test_entity_edge_uuid_lookup_filters_operation_result():
    driver = StubDriver([entity_edge_record(uuid='edge-b', group_id='group-b')])

    with pytest.raises(EdgeNotFoundError, match='edge-b'):
        await driver.entity_edge_ops.get_by_uuid(driver, 'edge-b', group_id='group-a')


@pytest.mark.asyncio
async def test_entity_edge_bulk_lookup_filters_operation_result():
    driver = StubDriver(
        [entity_edge_record(), entity_edge_record(uuid='edge-b', group_id='group-b')]
    )

    result = await driver.entity_edge_ops.get_by_uuids(
        driver, ['edge-a', 'edge-b'], group_id='group-a'
    )

    assert [edge.uuid for edge in result] == ['edge-a']


@pytest.mark.asyncio
async def test_episode_provenance_forwards_group_to_entity_edge_lookup(monkeypatch):
    driver = StubDriver()
    episode = EpisodicNode(
        uuid='episode-a',
        name='episode',
        group_id='group-a',
        source=EpisodeType.text,
        source_description='test',
        content='content',
        valid_at=datetime(2026, 1, 1, tzinfo=UTC),
        entity_edges=['edge-a'],
    )
    edge_group_ids = []

    async def get_episodes(driver, uuids, group_id=None):
        return [episode]

    async def get_edges(driver, uuids, group_id=None):
        edge_group_ids.append(group_id)
        return []

    async def get_nodes(driver, episodes):
        return []

    monkeypatch.setattr(driver.episode_node_ops, 'get_by_uuids', get_episodes)
    monkeypatch.setattr(driver.entity_edge_ops, 'get_by_uuids', get_edges)
    monkeypatch.setattr(graphiti_module, 'get_mentioned_nodes', get_nodes)
    graphiti = make_bare_graphiti()
    graphiti.driver = driver
    graphiti.max_coroutines = 1
    graphiti._resolve_request_scope = lambda group_id: (  # type: ignore[method-assign]
        group_id,
        driver,
        SimpleNamespace(driver=driver),
    )

    await graphiti.get_nodes_and_edges_by_episode(['episode-a'], group_id='group-a')

    assert edge_group_ids == ['group-a']


@pytest.fixture
def provenance_graph(monkeypatch):
    driver = StubDriver()
    graphiti = make_bare_graphiti()
    graphiti.driver = driver
    graphiti.max_coroutines = 2
    monkeypatch.setattr(
        graphiti, '_resolve_request_scope', lambda group_id: (group_id, driver, None)
    )
    monkeypatch.setattr(graphiti_module, 'get_mentioned_nodes', AsyncMock(return_value=[]))
    return graphiti


@pytest.mark.asyncio
async def test_episode_provenance_returns_each_edge_uuid_once(provenance_graph, monkeypatch):
    driver = provenance_graph.driver
    a = EpisodicNode(**episode_record('a'))
    b = EpisodicNode(**episode_record('b'))
    a.entity_edges = ['shared', 'first']
    b.entity_edges = ['shared', 'second']
    shared = EntityEdge(**entity_edge_record('shared'))
    shared.episodes = ['a', 'b']
    # Identical fact text with different UUIDs must survive.
    first = EntityEdge(**entity_edge_record('first'))
    second = EntityEdge(**entity_edge_record('second'))
    foreign = EntityEdge(**entity_edge_record('shared', group_id='group-b'))

    async def get_edges(driver, uuids, group_id):
        if uuids == a.entity_edges:
            # A foreign UUID collision must not mask the first in-group edge.
            return [foreign, shared, first]
        assert uuids == b.entity_edges
        return [shared.model_copy(), second]

    monkeypatch.setattr(driver.episode_node_ops, 'get_by_uuids', AsyncMock(return_value=[a, b]))
    monkeypatch.setattr(driver.entity_edge_ops, 'get_by_uuids', get_edges)

    result = await provenance_graph.get_nodes_and_edges_by_episode(['a', 'b'], group_id='group-a')

    assert [edge.uuid for edge in result.edges] == ['shared', 'first', 'second']
    assert result.edges[0] is shared
    assert result.edges[0].episodes == ['a', 'b']


@pytest.mark.asyncio
async def test_episode_provenance_empty_and_missing_episodes(provenance_graph, monkeypatch):
    driver = provenance_graph.driver
    empty = EpisodicNode(**episode_record('empty'))
    monkeypatch.setattr(driver.episode_node_ops, 'get_by_uuids', AsyncMock(return_value=[empty]))
    monkeypatch.setattr(driver.entity_edge_ops, 'get_by_uuids', AsyncMock(return_value=[]))

    result = await provenance_graph.get_nodes_and_edges_by_episode(['empty'], group_id='group-a')
    assert result.edges == []

    with pytest.raises(NodeNotFoundError, match='missing'):
        await provenance_graph.get_nodes_and_edges_by_episode(
            ['empty', 'missing'], group_id='group-a'
        )


@pytest.mark.asyncio
async def test_remove_episode_forwards_group_to_its_writes(monkeypatch):
    driver = StubDriver()
    episode = EpisodicNode(
        uuid='episode-a',
        name='episode',
        group_id='group-a',
        source=EpisodeType.text,
        source_description='test',
        content='content',
        valid_at=datetime(2026, 1, 1, tzinfo=UTC),
        entity_edges=['edge-a'],
    )
    edge_calls = []
    node_calls = []

    async def get_episode(driver, uuid, group_id=None):
        return episode

    async def remove_from_edges(driver, uuids, episode_uuid, group_id):
        edge_calls.append((uuids, episode_uuid, group_id))
        return []

    async def delete_entities(driver, uuids, episode_uuid, group_id):
        node_calls.append((uuids, episode_uuid, group_id))
        return []

    async def get_nodes(driver, episodes):
        return []

    monkeypatch.setattr(driver.episode_node_ops, 'get_by_uuid', get_episode)
    monkeypatch.setattr(driver.entity_edge_ops, 'remove_episode_from_edges', remove_from_edges)
    monkeypatch.setattr(driver.episode_node_ops, 'delete', AsyncMock())
    monkeypatch.setattr(driver.entity_node_ops, 'delete_mentioned_only_by', delete_entities)
    monkeypatch.setattr(graphiti_module, 'get_mentioned_nodes', get_nodes)
    graphiti = make_bare_graphiti()
    graphiti.driver = driver
    graphiti.clients = SimpleNamespace(llm_client=object())
    graphiti.max_coroutines = 1
    graphiti._resolve_request_scope = lambda group_id: (  # type: ignore[method-assign]
        group_id,
        driver,
        graphiti.clients,
    )

    await graphiti.remove_episode('episode-a', group_id='group-a')

    assert edge_calls == [(['edge-a'], 'episode-a', 'group-a')]
    assert node_calls == [([], 'episode-a', 'group-a')]


@pytest.mark.asyncio
async def test_summarize_saga_rejects_foreign_group_before_llm_or_write(monkeypatch):
    driver = StubDriver()
    saga = SagaNode(uuid='saga-b', name='saga', group_id='group-b')
    saga_lookup_drivers = []

    async def get_saga(driver, uuid, group_id):
        saga_lookup_drivers.append(driver)
        return saga

    monkeypatch.setattr(driver.saga_node_ops, 'get_by_uuid', get_saga)
    summary_fetch = AsyncMock()
    llm_call = AsyncMock()
    save_call = AsyncMock()
    monkeypatch.setattr(graphiti_module, 'generate_prompt_response', llm_call)
    monkeypatch.setattr(driver.saga_node_ops, 'save', save_call)
    graphiti = make_bare_graphiti()
    graphiti.driver = StubDriver()
    graphiti.clients = SimpleNamespace()
    graphiti._resolve_request_scope = lambda group_id: (  # type: ignore[method-assign]
        group_id,
        driver,
        graphiti.clients,
    )
    graphiti._saga_get_episode_contents = summary_fetch

    with pytest.raises(NodeNotFoundError, match='saga-b'):
        await graphiti.summarize_saga('saga-b', group_id='group-a')

    assert saga_lookup_drivers == [driver]
    summary_fetch.assert_not_awaited()
    llm_call.assert_not_awaited()
    save_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_saga_uuid_in_another_group_is_rejected(monkeypatch):
    driver = StubDriver([{'group_id': 'group-b'}])
    saga = SagaNode(uuid='saga-a', name='saga', group_id='group-a')

    async def get_saga(driver, uuid, group_id):
        raise NodeNotFoundError(uuid)

    monkeypatch.setattr(driver.saga_node_ops, 'get_by_uuid', get_saga)

    with pytest.raises(GroupIdValidationError):
        await graphiti_module._validate_saga_scope(saga, 'group-a', driver)

    query, params = driver.calls[0]
    assert 'MATCH (n:Saga {uuid: $uuid})' in query
    assert params == {'uuid': 'saga-a'}


@pytest.mark.asyncio
async def test_add_triplet_rejects_endpoint_uuid_in_another_group(monkeypatch):
    driver = StubDriver([{'group_id': 'group-b'}])

    async def node_not_found(driver, uuid, group_id):
        raise NodeNotFoundError(uuid)

    driver.entity_node_ops.get_by_uuid = AsyncMock(side_effect=node_not_found)
    driver.entity_edge_ops.get_by_uuid = AsyncMock(side_effect=EdgeNotFoundError('edge-a'))
    source_node = EntityNode(
        uuid='source-a', name='source', group_id='group-a', name_embedding=[0.0]
    )
    target_node = EntityNode(
        uuid='target-a', name='target', group_id='group-a', name_embedding=[0.0]
    )
    edge = EntityEdge(
        uuid='edge-a',
        source_node_uuid=source_node.uuid,
        target_node_uuid=target_node.uuid,
        name='RELATED_TO',
        fact='source relates to target',
        group_id='group-a',
        created_at=datetime.now(UTC),
        fact_embedding=[0.0],
    )
    graphiti = make_bare_graphiti()
    graphiti.driver = driver
    graphiti.clients = SimpleNamespace()
    graphiti._resolve_request_scope = lambda group_id: (  # type: ignore[method-assign]
        group_id,
        driver,
        graphiti.clients,
    )
    graphiti.embedder = object()
    graphiti.llm_runtime = make_llm_runtime(object())
    resolve_nodes = AsyncMock(return_value=([source_node], [], []))
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_nodes', resolve_nodes)
    monkeypatch.setattr(
        graphiti_module, 'search', AsyncMock(return_value=SimpleNamespace(edges=[]))
    )
    monkeypatch.setattr(
        graphiti_module, 'resolve_extracted_edge', AsyncMock(return_value=(edge, [], []))
    )
    monkeypatch.setattr(graphiti_module, 'create_entity_edge_embeddings', AsyncMock())
    monkeypatch.setattr(graphiti_module, 'create_entity_node_embeddings', AsyncMock())
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', AsyncMock())

    with pytest.raises(GroupIdValidationError):
        await graphiti.add_triplet(source_node, edge, target_node)

    resolve_nodes.assert_not_awaited()


@pytest.mark.asyncio
async def test_relate_node_embedding_load_partitions_candidates_by_group():
    nodes = [
        EntityNode(uuid='node-a', name='A', group_id='group-a'),
        EntityNode(uuid='node-b', name='B', group_id='group-b'),
    ]
    calls = []

    async def load_embeddings(driver, group_nodes, group_id):
        calls.append((group_id, group_nodes))
        for node in group_nodes:
            node.name_embedding = [1.0]

    driver = SimpleNamespace(
        entity_node_ops=SimpleNamespace(load_embeddings_bulk=AsyncMock(side_effect=load_embeddings))
    )

    result = await RelateSearchOperations().get_embeddings_for_nodes(driver, nodes)

    assert [group_id for group_id, _ in calls] == ['group-a', 'group-b']
    assert result == {'node-a': [1.0], 'node-b': [1.0]}


@pytest.mark.asyncio
async def test_relate_edge_embedding_load_partitions_candidates_by_group():
    edges = [
        EntityEdge(
            uuid='edge-a',
            source_node_uuid='source-a',
            target_node_uuid='target-a',
            name='RELATED_TO',
            fact='A relates to B',
            group_id='group-a',
            created_at=datetime.now(UTC),
        ),
        EntityEdge(
            uuid='edge-b',
            source_node_uuid='source-b',
            target_node_uuid='target-b',
            name='RELATED_TO',
            fact='C relates to D',
            group_id='group-b',
            created_at=datetime.now(UTC),
        ),
    ]
    calls = []

    async def load_embeddings(driver, group_edges, group_id):
        calls.append((group_id, group_edges))
        for edge in group_edges:
            edge.fact_embedding = [1.0]

    driver = SimpleNamespace(
        entity_edge_ops=SimpleNamespace(load_embeddings_bulk=AsyncMock(side_effect=load_embeddings))
    )

    result = await RelateSearchOperations().get_embeddings_for_edges(driver, edges)

    assert [group_id for group_id, _ in calls] == ['group-a', 'group-b']
    assert result == {'edge-a': [1.0], 'edge-b': [1.0]}


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize('graph_driver', [GraphProvider.NEO4J], indirect=True)
async def test_summarize_saga_excludes_legacy_foreign_group_episode(graph_driver):
    group_a = f'saga-summary-a-{uuid4()}'
    group_b = f'saga-summary-b-{uuid4()}'
    created_at = datetime.now(UTC)
    saga = SagaNode(
        uuid=str(uuid4()),
        name='saga summary group test',
        group_id=group_a,
        created_at=created_at,
    )
    episode_a = EpisodicNode(
        uuid=str(uuid4()),
        name='group A episode',
        group_id=group_a,
        source=EpisodeType.text,
        source_description='test',
        content='alphamarker group A episode content',
        valid_at=created_at,
        created_at=created_at,
    )
    episode_b = EpisodicNode(
        uuid=str(uuid4()),
        name='group B episode',
        group_id=group_b,
        source=EpisodeType.text,
        source_description='test',
        content='betamarker group B episode content',
        valid_at=created_at,
        created_at=created_at,
    )

    captured_messages = []

    async def generate_response(messages, **_kwargs):
        captured_messages.append(messages)
        return {'summary': 'updated summary'}

    llm_client = Mock()
    llm_client.generate_response = AsyncMock(side_effect=generate_response)
    graphiti = make_bare_graphiti()
    graphiti.driver = graph_driver
    graphiti.llm_runtime = make_llm_runtime(llm_client)
    graphiti._resolve_request_scope = lambda requested_group_id: (  # type: ignore[method-assign]
        requested_group_id,
        graph_driver,
        None,
    )

    try:
        await graph_driver.saga_node_ops.save(graph_driver, saga)
        await graph_driver.episode_node_ops.save(graph_driver, episode_a)
        await graph_driver.episode_node_ops.save(graph_driver, episode_b)
        await graph_driver.has_episode_edge_ops.save(
            graph_driver,
            HasEpisodeEdge(
                source_node_uuid=saga.uuid,
                target_node_uuid=episode_a.uuid,
                group_id=group_a,
                created_at=created_at,
            ),
        )
        await graph_driver.execute_query(
            """
            MATCH (s:Saga {uuid: $saga_uuid}), (e:Episodic {uuid: $episode_uuid})
            CREATE (s)-[link:HAS_EPISODE]->(e)
            SET link.uuid = randomUUID(),
                link.group_id = s.group_id,
                link.created_at = datetime()
            """,
            saga_uuid=saga.uuid,
            episode_uuid=episode_b.uuid,
        )

        await graphiti.summarize_saga(saga.uuid, group_id=group_a)
        scoped_prompt = '\n'.join(message.content for message in captured_messages[-1])
        assert 'alphamarker group A episode content' in scoped_prompt
        assert 'betamarker' not in scoped_prompt

        await graph_driver.execute_query(
            """
            MATCH (s:Saga {uuid: $saga_uuid})
            SET s.last_summarized_at = null,
                s.last_summarized_episode_valid_at = null,
                s.summary = ''
            """,
            saga_uuid=saga.uuid,
        )
        await graphiti.summarize_saga(saga.uuid, group_id=group_a)
        unscoped_prompt = '\n'.join(message.content for message in captured_messages[-1])
        assert 'alphamarker group A episode content' in unscoped_prompt
        assert 'betamarker' not in unscoped_prompt
    finally:
        await clear_data(graph_driver, [group_a, group_b])


@pytest.mark.asyncio
async def test_add_triplet_rejects_foreign_edge_uuid_without_saving(monkeypatch):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    source = EntityNode(name='source', group_id='group-a', name_embedding=[0.1])
    target = EntityNode(name='target', group_id='group-a', name_embedding=[0.1])
    edge = EntityEdge(
        uuid='edge-b',
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='RELATED_TO',
        fact='source relates to target',
        fact_embedding=[0.1],
        group_id='group-a',
        created_at=now,
    )
    foreign_edge = EntityEdge(
        uuid='edge-b',
        source_node_uuid='foreign-source',
        target_node_uuid='foreign-target',
        name='RELATED_TO',
        fact='foreign fact',
        group_id='group-b',
        created_at=now,
    )
    edge_lookup_calls = []

    async def get_node(driver, uuid, group_id):
        return source if uuid == source.uuid else target

    async def get_edge(driver, uuid, *args, **kwargs):
        edge_lookup_calls.append((uuid, args, kwargs))
        return foreign_edge

    persist = AsyncMock()
    graph_driver = StubDriver()
    monkeypatch.setattr(graph_driver.entity_node_ops, 'get_by_uuid', get_node)
    monkeypatch.setattr(graph_driver.entity_edge_ops, 'get_by_uuid', get_edge)
    monkeypatch.setattr(graphiti_module, 'add_nodes_and_edges_bulk', persist)
    graphiti = make_bare_graphiti()
    graphiti.driver = graph_driver
    graphiti.clients = SimpleNamespace()
    graphiti._resolve_request_scope = lambda group_id: (  # type: ignore[method-assign]
        group_id,
        graphiti.driver,
        graphiti.clients,
    )
    graphiti.embedder = object()

    with pytest.raises(EdgeNotFoundError, match='edge-b'):
        await graphiti.add_triplet(source, edge, target)

    assert edge_lookup_calls == [('edge-b', ('group-a',), {})]
    persist.assert_not_awaited()
