# Copyright 2026, Zep Software, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contract, unit, and embedded integration tests for HelixDriver."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

helixdb = pytest.importorskip('helixdb')

from graphiti_core.driver.driver import GraphProvider  # noqa: E402
from graphiti_core.driver.helix_driver import HelixDriver  # noqa: E402
from graphiti_core.driver.operations import (  # noqa: E402
    CommunityEdgeOperations,
    CommunityNodeOperations,
    EntityEdgeOperations,
    EntityNodeOperations,
    EpisodeNodeOperations,
    EpisodicEdgeOperations,
    GraphMaintenanceOperations,
    HasEpisodeEdgeOperations,
    NextEpisodeEdgeOperations,
    SagaNodeOperations,
    SearchOperations,
)
from graphiti_core.edges import (  # noqa: E402
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError  # noqa: E402
from graphiti_core.nodes import (  # noqa: E402
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    SagaNode,
)
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters  # noqa: E402


@pytest.fixture
async def helix_driver():
    driver = await HelixDriver.open()
    await driver.build_indices_and_constraints()
    try:
        yield driver
    finally:
        await driver.close()


def test_provider_and_interfaces():
    assert GraphProvider.HELIXDB.value == 'helixdb'


async def test_operations_properties_and_no_cypher(helix_driver: HelixDriver):
    assert helix_driver.provider == GraphProvider.HELIXDB
    assert isinstance(helix_driver.entity_node_ops, EntityNodeOperations)
    assert isinstance(helix_driver.episode_node_ops, EpisodeNodeOperations)
    assert isinstance(helix_driver.community_node_ops, CommunityNodeOperations)
    assert isinstance(helix_driver.saga_node_ops, SagaNodeOperations)
    assert isinstance(helix_driver.entity_edge_ops, EntityEdgeOperations)
    assert isinstance(helix_driver.episodic_edge_ops, EpisodicEdgeOperations)
    assert isinstance(helix_driver.community_edge_ops, CommunityEdgeOperations)
    assert isinstance(helix_driver.has_episode_edge_ops, HasEpisodeEdgeOperations)
    assert isinstance(helix_driver.next_episode_edge_ops, NextEpisodeEdgeOperations)
    assert isinstance(helix_driver.search_ops, SearchOperations)
    assert isinstance(helix_driver.graph_ops, GraphMaintenanceOperations)

    with pytest.raises(NotImplementedError):
        await helix_driver.execute_query('MATCH (n) RETURN n')


async def test_http_driver_construction():
    mock_client = AsyncMock()
    driver = HelixDriver('http://localhost:6969', client=mock_client)
    assert driver.provider == GraphProvider.HELIXDB
    await driver.close()
    mock_client.close.assert_awaited_once()


async def test_entity_node_crud_and_embeddings(helix_driver: HelixDriver):
    node1 = EntityNode(
        uuid='ent-1',
        name='Alice',
        group_id='g1',
        labels=['Entity', 'Person'],
        summary='Alice is an engineer.',
        name_embedding=[1.0, 0.0, 0.0, 0.0],
        attributes={'role': 'staff', 'team': 'core'},
    )
    node2 = EntityNode(
        uuid='ent-2',
        name='Bob',
        group_id='g1',
        labels=['Entity', 'Person'],
        summary='Bob is a designer.',
        name_embedding=[0.0, 1.0, 0.0, 0.0],
        attributes={'role': 'lead'},
    )

    await helix_driver.entity_node_ops.save(helix_driver, node1)
    await helix_driver.entity_node_ops.save_bulk(helix_driver, [node2])

    fetched = await helix_driver.entity_node_ops.get_by_uuid(helix_driver, 'ent-1', 'g1')
    assert fetched.name == 'Alice'
    assert fetched.attributes == {'role': 'staff', 'team': 'core'}
    assert 'Person' in fetched.labels

    await helix_driver.entity_node_ops.load_embeddings(helix_driver, fetched, 'g1')
    assert fetched.name_embedding == pytest.approx([1.0, 0.0, 0.0, 0.0])

    by_names = await helix_driver.entity_node_ops.get_by_names(helix_driver, ['Alice', 'Bob'], ['g1'])
    assert {n.uuid for n in by_names} == {'ent-1', 'ent-2'}

    by_attr = await helix_driver.entity_node_ops.get_by_attribute_values(
        helix_driver, 'g1', {'role': 'staff'}, labels=['Person']
    )
    assert [n.uuid for n in by_attr] == ['ent-1']

    # Update node1
    node1.summary = 'Alice is a principal engineer.'
    await helix_driver.entity_node_ops.save(helix_driver, node1)
    updated = await helix_driver.entity_node_ops.get_by_uuid(helix_driver, 'ent-1', 'g1')
    assert updated.summary == 'Alice is a principal engineer.'

    await helix_driver.entity_node_ops.delete(helix_driver, node2)
    with pytest.raises(NodeNotFoundError):
        await helix_driver.entity_node_ops.get_by_uuid(helix_driver, 'ent-2', 'g1')


async def test_episode_saga_and_edges_lifecycle(helix_driver: HelixDriver):
    now = datetime.now(UTC)
    ep1 = EpisodicNode(
        uuid='ep-1',
        name='Episode 1',
        group_id='g1',
        source=EpisodeType.text,
        source_description='chat',
        content='Alice works with Bob on Graphiti.',
        valid_at=now - timedelta(hours=2),
        created_at=now - timedelta(hours=2),
        entity_edges=['edge-1'],
    )
    ep2 = EpisodicNode(
        uuid='ep-2',
        name='Episode 2',
        group_id='g1',
        source=EpisodeType.text,
        source_description='chat',
        content='Alice deployed HelixDB.',
        valid_at=now - timedelta(hours=1),
        created_at=now - timedelta(hours=1),
        entity_edges=[],
    )
    await helix_driver.episode_node_ops.save_bulk(helix_driver, [ep1, ep2])

    ent1 = EntityNode(
        uuid='ent-a',
        name='Alice',
        group_id='g1',
        labels=['Entity'],
        name_embedding=[1.0, 0.0, 0.0, 0.0],
    )
    ent2 = EntityNode(
        uuid='ent-b',
        name='Bob',
        group_id='g1',
        labels=['Entity'],
        name_embedding=[0.0, 1.0, 0.0, 0.0],
    )
    await helix_driver.entity_node_ops.save_bulk(helix_driver, [ent1, ent2])

    m_edge = EpisodicEdge(
        uuid='m-1',
        group_id='g1',
        source_node_uuid='ep-1',
        target_node_uuid='ent-a',
        created_at=now,
    )
    await helix_driver.episodic_edge_ops.save(helix_driver, m_edge)

    e_edge = EntityEdge(
        uuid='edge-1',
        group_id='g1',
        source_node_uuid='ent-a',
        target_node_uuid='ent-b',
        name='WORKS_WITH',
        fact='Alice works with Bob.',
        fact_embedding=[0.8, 0.6, 0.0, 0.0],
        episodes=['ep-1'],
        valid_at=now - timedelta(hours=2),
        created_at=now - timedelta(hours=2),
    )
    await helix_driver.entity_edge_ops.save(helix_driver, e_edge)

    mention_count = await helix_driver.entity_node_ops.get_episode_mention_count(
        helix_driver, 'ent-a', 'g1'
    )
    assert mention_count == 1

    mentioned_nodes = await helix_driver.graph_ops.get_mentioned_nodes(helix_driver, [ep1])
    assert [n.uuid for n in mentioned_nodes] == ['ent-a']

    between = await helix_driver.entity_edge_ops.get_between_nodes(
        helix_driver, 'ent-a', 'ent-b', 'g1'
    )
    assert [e.uuid for e in between] == ['edge-1']

    # Saga + HasEpisode + NextEpisode
    saga = SagaNode(uuid='saga-1', name='main-saga', group_id='g1', created_at=now)
    await helix_driver.saga_node_ops.save(helix_driver, saga)
    fetched_saga = await helix_driver.saga_node_ops.get_by_name(helix_driver, 'main-saga', 'g1')
    assert fetched_saga is not None and fetched_saga.uuid == 'saga-1'

    await helix_driver.has_episode_edge_ops.save(
        helix_driver,
        HasEpisodeEdge(
            uuid='he-1',
            group_id='g1',
            source_node_uuid='saga-1',
            target_node_uuid='ep-1',
            created_at=now,
        ),
    )
    await helix_driver.has_episode_edge_ops.save(
        helix_driver,
        HasEpisodeEdge(
            uuid='he-2',
            group_id='g1',
            source_node_uuid='saga-1',
            target_node_uuid='ep-2',
            created_at=now,
        ),
    )
    await helix_driver.next_episode_edge_ops.save(
        helix_driver,
        NextEpisodeEdge(
            uuid='ne-1',
            group_id='g1',
            source_node_uuid='ep-1',
            target_node_uuid='ep-2',
            created_at=now,
        ),
    )

    prev_ep = await helix_driver.saga_node_ops.get_previous_episode_uuid(
        helix_driver, 'saga-1', 'ep-2', 'g1'
    )
    assert prev_ep == 'ep-1'

    recent = await helix_driver.episode_node_ops.retrieve_episodes(
        helix_driver, now, last_n=2, saga='main-saga', group_ids=['g1']
    )
    assert [e.uuid for e in recent] == ['ep-1', 'ep-2']

    # Search operations
    node_hits = await helix_driver.search_ops.node_similarity_search(
        helix_driver, [1.0, 0.0, 0.0, 0.0], SearchFilters(), group_ids=['g1'], limit=5
    )
    assert any(n.uuid == 'ent-a' for n in node_hits)

    edge_hits = await helix_driver.search_ops.edge_similarity_search(
        helix_driver,
        [0.8, 0.6, 0.0, 0.0],
        source_node_uuid=None,
        target_node_uuid=None,
        search_filter=SearchFilters(
            valid_at=[[DateFilter(date=now - timedelta(hours=3), comparison_operator=ComparisonOperator.greater_than)]]
        ),
        group_ids=['g1'],
        limit=5,
    )
    assert [e.uuid for e in edge_hits] == ['edge-1']

    ft_nodes = await helix_driver.search_ops.node_fulltext_search(
        helix_driver, 'Alice', SearchFilters(), group_ids=['g1'], limit=5
    )
    assert any(n.uuid == 'ent-a' for n in ft_nodes)

    ft_edges = await helix_driver.search_ops.edge_fulltext_search(
        helix_driver, 'Bob', SearchFilters(), group_ids=['g1'], limit=5
    )
    assert any(e.uuid == 'edge-1' for e in ft_edges)

    # Community node & edge
    comm = CommunityNode(
        uuid='comm-1',
        name='Engineering',
        group_id='g1',
        summary='Engineers',
        name_embedding=[0.5, 0.5, 0.0, 0.0],
    )
    await helix_driver.community_node_ops.save(helix_driver, comm)
    await helix_driver.community_edge_ops.save(
        helix_driver,
        CommunityEdge(
            uuid='ce-1',
            group_id='g1',
            source_node_uuid='comm-1',
            target_node_uuid='ent-a',
            created_at=now,
        ),
    )
    clusters = await helix_driver.graph_ops.get_community_clusters(helix_driver, ['g1'])
    assert len(clusters) >= 1

    await helix_driver.entity_edge_ops.delete(helix_driver, e_edge)
    with pytest.raises(EdgeNotFoundError):
        await helix_driver.entity_edge_ops.get_by_uuid(helix_driver, 'edge-1', 'g1')


async def test_disk_persistence_across_restart(tmp_path: Path):
    db_path = tmp_path / 'helix_store'
    driver1 = await HelixDriver.open(db_path)
    await driver1.entity_node_ops.save(
        driver1,
        EntityNode(uuid='persist-1', name='Persisted', group_id='g1', labels=['Entity']),
    )
    await driver1.close()

    driver2 = await HelixDriver.open(db_path)
    try:
        node = await driver2.entity_node_ops.get_by_uuid(driver2, 'persist-1', 'g1')
        assert node.name == 'Persisted'
    finally:
        await driver2.close()
