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

from datetime import datetime

import numpy as np
import pytest

from graphiti_core.edges import CommunityEdge, EntityEdge, EpisodicEdge
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodeType, EpisodicNode
from tests.helpers_test import (
    GraphProvider,
    assert_datetimes_equal,
    get_edge_count,
    get_node_count,
    group_id,
)

pytest_plugins = ('pytest_asyncio',)


@pytest.mark.asyncio
async def test_episodic_edge(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)
    now = datetime.now()

    # Create episodic node
    episode_node = EpisodicNode(
        name='test_episode',
        labels=[],
        created_at=now,
        valid_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice likes Bob',
        entity_edges=[],
        group_id=group_id,
    )
    node_count = await get_node_count(graph_driver, [episode_node.uuid])
    assert node_count == 0
    await graph_driver.episode_node_ops.save(graph_driver, episode_node)
    node_count = await get_node_count(graph_driver, [episode_node.uuid])
    assert node_count == 1

    # Create entity node
    alice_node = EntityNode(
        name='Alice',
        labels=[],
        created_at=now,
        summary='Alice summary',
        group_id=group_id,
    )
    await alice_node.generate_name_embedding(mock_embedder)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    await graph_driver.entity_node_ops.save(graph_driver, alice_node)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 1

    # Create episodic to entity edge
    episodic_edge = EpisodicEdge(
        source_node_uuid=episode_node.uuid,
        target_node_uuid=alice_node.uuid,
        created_at=now,
        group_id=group_id,
    )
    edge_count = await get_edge_count(graph_driver, [episodic_edge.uuid])
    assert edge_count == 0
    await graph_driver.episodic_edge_ops.save(graph_driver, episodic_edge)
    edge_count = await get_edge_count(graph_driver, [episodic_edge.uuid])
    assert edge_count == 1

    # Get edge by uuid
    retrieved = await graph_driver.episodic_edge_ops.get_by_uuid(
        graph_driver, episodic_edge.uuid, group_id=group_id
    )
    assert retrieved.uuid == episodic_edge.uuid
    assert retrieved.source_node_uuid == episode_node.uuid
    assert retrieved.target_node_uuid == alice_node.uuid
    assert_datetimes_equal(retrieved.created_at, now)
    assert retrieved.group_id == group_id

    # Get edge by uuids
    retrieved = await graph_driver.episodic_edge_ops.get_by_uuids(
        graph_driver, [episodic_edge.uuid], group_id=group_id
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == episodic_edge.uuid
    assert retrieved[0].source_node_uuid == episode_node.uuid
    assert retrieved[0].target_node_uuid == alice_node.uuid
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Get edge by group ids
    retrieved = await graph_driver.episodic_edge_ops.get_by_group_ids(
        graph_driver, [group_id], limit=2
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == episodic_edge.uuid
    assert retrieved[0].source_node_uuid == episode_node.uuid
    assert retrieved[0].target_node_uuid == alice_node.uuid
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Get episodic node by entity node uuid
    retrieved = await graph_driver.episode_node_ops.get_by_entity_node_uuid(
        graph_driver, alice_node.uuid, group_id=group_id
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == episode_node.uuid
    assert retrieved[0].name == 'test_episode'
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Delete edge by uuid
    await graph_driver.episodic_edge_ops.delete(graph_driver, episodic_edge)
    edge_count = await get_edge_count(graph_driver, [episodic_edge.uuid])
    assert edge_count == 0

    # Delete edge by uuids
    await graph_driver.episodic_edge_ops.save(graph_driver, episodic_edge)
    await graph_driver.episodic_edge_ops.delete_by_uuids(
        graph_driver, [episodic_edge.uuid], group_id=group_id
    )
    edge_count = await get_edge_count(graph_driver, [episodic_edge.uuid])
    assert edge_count == 0

    # Cleanup nodes
    await graph_driver.episode_node_ops.delete(graph_driver, episode_node)
    node_count = await get_node_count(graph_driver, [episode_node.uuid])
    assert node_count == 0
    await graph_driver.entity_node_ops.delete(graph_driver, alice_node)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0

    await graph_driver.close()


@pytest.mark.asyncio
async def test_entity_edge(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)
    now = datetime.now()

    # Create entity node
    alice_node = EntityNode(
        name='Alice',
        labels=[],
        created_at=now,
        summary='Alice summary',
        group_id=group_id,
    )
    await alice_node.generate_name_embedding(mock_embedder)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    await graph_driver.entity_node_ops.save(graph_driver, alice_node)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 1

    # Create entity node
    bob_node = EntityNode(
        name='Bob', labels=[], created_at=now, summary='Bob summary', group_id=group_id
    )
    await bob_node.generate_name_embedding(mock_embedder)
    node_count = await get_node_count(graph_driver, [bob_node.uuid])
    assert node_count == 0
    await graph_driver.entity_node_ops.save(graph_driver, bob_node)
    node_count = await get_node_count(graph_driver, [bob_node.uuid])
    assert node_count == 1

    # Create entity to entity edge
    entity_edge = EntityEdge(
        source_node_uuid=alice_node.uuid,
        target_node_uuid=bob_node.uuid,
        created_at=now,
        name='likes',
        fact='Alice likes Bob',
        episodes=[],
        expired_at=now,
        valid_at=now,
        invalid_at=now,
        group_id=group_id,
    )
    edge_embedding = await entity_edge.generate_embedding(mock_embedder)
    edge_count = await get_edge_count(graph_driver, [entity_edge.uuid])
    assert edge_count == 0
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge)
    edge_count = await get_edge_count(graph_driver, [entity_edge.uuid])
    assert edge_count == 1

    # Get edge by uuid
    retrieved = await graph_driver.entity_edge_ops.get_by_uuid(
        graph_driver, entity_edge.uuid, group_id=group_id
    )
    assert retrieved.uuid == entity_edge.uuid
    assert retrieved.source_node_uuid == alice_node.uuid
    assert retrieved.target_node_uuid == bob_node.uuid
    assert_datetimes_equal(retrieved.created_at, now)
    assert retrieved.group_id == group_id

    # Get edge by uuids
    retrieved = await graph_driver.entity_edge_ops.get_by_uuids(
        graph_driver, [entity_edge.uuid], group_id=group_id
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == entity_edge.uuid
    assert retrieved[0].source_node_uuid == alice_node.uuid
    assert retrieved[0].target_node_uuid == bob_node.uuid
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Get edge by group ids
    retrieved = await graph_driver.entity_edge_ops.get_by_group_ids(
        graph_driver, [group_id], limit=2
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == entity_edge.uuid
    assert retrieved[0].source_node_uuid == alice_node.uuid
    assert retrieved[0].target_node_uuid == bob_node.uuid
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Get edge by node uuid
    retrieved = await graph_driver.entity_edge_ops.get_by_node_uuid(
        graph_driver, alice_node.uuid, group_id=group_id
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == entity_edge.uuid
    assert retrieved[0].source_node_uuid == alice_node.uuid
    assert retrieved[0].target_node_uuid == bob_node.uuid
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Get edge by node uuid from the target side — direction must be preserved
    # (regression test: previously the queried node was always bound to `n`,
    # flipping source/target when the queried node was the relationship target).
    retrieved = await graph_driver.entity_edge_ops.get_by_node_uuid(
        graph_driver, bob_node.uuid, group_id=group_id
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == entity_edge.uuid
    assert retrieved[0].source_node_uuid == alice_node.uuid
    assert retrieved[0].target_node_uuid == bob_node.uuid

    # Get fact embedding
    await graph_driver.entity_edge_ops.load_embeddings(graph_driver, entity_edge, group_id=group_id)
    assert np.allclose(entity_edge.fact_embedding, edge_embedding)

    # Delete edge by uuid
    await graph_driver.entity_edge_ops.delete(graph_driver, entity_edge)
    edge_count = await get_edge_count(graph_driver, [entity_edge.uuid])
    assert edge_count == 0

    # Delete edge by uuids
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge)
    await graph_driver.entity_edge_ops.delete_by_uuids(
        graph_driver, [entity_edge.uuid], group_id=group_id
    )
    edge_count = await get_edge_count(graph_driver, [entity_edge.uuid])
    assert edge_count == 0

    # Deleting node should delete the edge
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge)
    await graph_driver.entity_node_ops.delete(graph_driver, alice_node)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    edge_count = await get_edge_count(graph_driver, [entity_edge.uuid])
    assert edge_count == 0

    # Deleting node by uuids should delete the edge
    await graph_driver.entity_node_ops.save(graph_driver, alice_node)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge)
    await graph_driver.entity_node_ops.delete_by_uuids(
        graph_driver, [alice_node.uuid], group_id=group_id
    )
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    edge_count = await get_edge_count(graph_driver, [entity_edge.uuid])
    assert edge_count == 0

    # Deleting node by group id should delete the edge
    await graph_driver.entity_node_ops.save(graph_driver, alice_node)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge)
    await graph_driver.entity_node_ops.delete_by_group_id(graph_driver, alice_node.group_id)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    edge_count = await get_edge_count(graph_driver, [entity_edge.uuid])
    assert edge_count == 0

    # Cleanup nodes
    await graph_driver.entity_node_ops.delete(graph_driver, alice_node)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    await graph_driver.entity_node_ops.delete(graph_driver, bob_node)
    node_count = await get_node_count(graph_driver, [bob_node.uuid])
    assert node_count == 0

    await graph_driver.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('bulk_save', [False, True])
async def test_entity_edge_nested_attribute_values_round_trip(graph_driver, bulk_save):
    now = datetime.now()
    source_node = EntityNode(
        name='Nested Attribute Source',
        name_embedding=[0.1, 0.2],
        group_id=group_id,
    )
    target_node = EntityNode(
        name='Nested Attribute Target',
        name_embedding=[0.3, 0.4],
        group_id=group_id,
    )
    edge = EntityEdge(
        source_node_uuid=source_node.uuid,
        target_node_uuid=target_node.uuid,
        created_at=now,
        name='nested_attributes',
        fact='The source connects to the target.',
        fact_embedding=[0.5, 0.6],
        group_id=group_id,
        attributes={
            'address': {'city': 'X'},
            'places': [{'city': 'X'}],
        },
    )
    driver = graph_driver
    if driver.provider == GraphProvider.FALKORDB:
        driver = driver.clone(database=group_id)
        init_task = getattr(driver, '_init_task', None)
        if init_task is not None:
            await init_task

    try:
        await driver.entity_node_ops.save_bulk(driver, [source_node, target_node])
        if bulk_save:
            await driver.entity_edge_ops.save_bulk(driver, [edge])
        else:
            await driver.entity_edge_ops.save(driver, edge)

        retrieved = await driver.entity_edge_ops.get_by_uuid(driver, edge.uuid, group_id=group_id)
        assert retrieved.attributes == {
            'address': '{"city": "X"}',
            'places': '[{"city": "X"}]',
        }
    finally:
        await driver.entity_edge_ops.delete_by_uuids(driver, [edge.uuid], group_id=group_id)
        await driver.entity_node_ops.delete_by_uuids(
            driver, [source_node.uuid, target_node.uuid], group_id=group_id
        )
        if driver is not graph_driver:
            await driver.close()


@pytest.mark.asyncio
async def test_community_edge(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)
    now = datetime.now()

    # Create community node
    community_node_1 = CommunityNode(
        name='test_community_1',
        group_id=group_id,
        summary='Community A summary',
    )
    await community_node_1.generate_name_embedding(mock_embedder)
    node_count = await get_node_count(graph_driver, [community_node_1.uuid])
    assert node_count == 0
    await graph_driver.community_node_ops.save(graph_driver, community_node_1)
    node_count = await get_node_count(graph_driver, [community_node_1.uuid])
    assert node_count == 1

    # Create community node
    community_node_2 = CommunityNode(
        name='test_community_2',
        group_id=group_id,
        summary='Community B summary',
    )
    await community_node_2.generate_name_embedding(mock_embedder)
    node_count = await get_node_count(graph_driver, [community_node_2.uuid])
    assert node_count == 0
    await graph_driver.community_node_ops.save(graph_driver, community_node_2)
    node_count = await get_node_count(graph_driver, [community_node_2.uuid])
    assert node_count == 1

    # Create entity node
    alice_node = EntityNode(
        name='Alice', labels=[], created_at=now, summary='Alice summary', group_id=group_id
    )
    await alice_node.generate_name_embedding(mock_embedder)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    await graph_driver.entity_node_ops.save(graph_driver, alice_node)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 1

    # Create community to community edge
    community_edge = CommunityEdge(
        source_node_uuid=community_node_1.uuid,
        target_node_uuid=community_node_2.uuid,
        created_at=now,
        group_id=group_id,
    )
    edge_count = await get_edge_count(graph_driver, [community_edge.uuid])
    assert edge_count == 0
    await graph_driver.community_edge_ops.save(graph_driver, community_edge)
    edge_count = await get_edge_count(graph_driver, [community_edge.uuid])
    assert edge_count == 1

    # Get edge by uuid
    retrieved = await graph_driver.community_edge_ops.get_by_uuid(
        graph_driver, community_edge.uuid, group_id=group_id
    )
    assert retrieved.uuid == community_edge.uuid
    assert retrieved.source_node_uuid == community_node_1.uuid
    assert retrieved.target_node_uuid == community_node_2.uuid
    assert_datetimes_equal(retrieved.created_at, now)
    assert retrieved.group_id == group_id

    # Get edge by uuids
    retrieved = await graph_driver.community_edge_ops.get_by_uuids(
        graph_driver, [community_edge.uuid], group_id=group_id
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == community_edge.uuid
    assert retrieved[0].source_node_uuid == community_node_1.uuid
    assert retrieved[0].target_node_uuid == community_node_2.uuid
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Get edge by group ids
    retrieved = await graph_driver.community_edge_ops.get_by_group_ids(
        graph_driver, [group_id], limit=1
    )
    assert len(retrieved) == 1
    assert retrieved[0].uuid == community_edge.uuid
    assert retrieved[0].source_node_uuid == community_node_1.uuid
    assert retrieved[0].target_node_uuid == community_node_2.uuid
    assert_datetimes_equal(retrieved[0].created_at, now)
    assert retrieved[0].group_id == group_id

    # Delete edge by uuid
    await graph_driver.community_edge_ops.delete(graph_driver, community_edge)
    edge_count = await get_edge_count(graph_driver, [community_edge.uuid])
    assert edge_count == 0

    # Delete edge by uuids
    await graph_driver.community_edge_ops.save(graph_driver, community_edge)
    await graph_driver.community_edge_ops.delete_by_uuids(
        graph_driver, [community_edge.uuid], group_id=group_id
    )
    edge_count = await get_edge_count(graph_driver, [community_edge.uuid])
    assert edge_count == 0

    # Cleanup nodes
    await graph_driver.entity_node_ops.delete(graph_driver, alice_node)
    node_count = await get_node_count(graph_driver, [alice_node.uuid])
    assert node_count == 0
    await graph_driver.community_node_ops.delete(graph_driver, community_node_1)
    node_count = await get_node_count(graph_driver, [community_node_1.uuid])
    assert node_count == 0
    await graph_driver.community_node_ops.delete(graph_driver, community_node_2)
    node_count = await get_node_count(graph_driver, [community_node_2.uuid])
    assert node_count == 0

    await graph_driver.close()
