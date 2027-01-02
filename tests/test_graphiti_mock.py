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

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from graphiti_core import graphiti as graphiti_module
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.edges import CommunityEdge, EntityEdge, EpisodicEdge
from graphiti_core.errors import GroupIdValidationError
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters
from graphiti_core.search.search_utils import (
    community_fulltext_search,
    community_similarity_search,
    edge_bfs_search,
    edge_fulltext_search,
    edge_similarity_search,
    episode_fulltext_search,
    episode_mentions_reranker,
    get_communities_by_nodes,
    get_embeddings_for_communities,
    get_embeddings_for_edges,
    get_embeddings_for_nodes,
    get_mentioned_nodes,
    node_bfs_search,
    node_distance_reranker,
    node_fulltext_search,
    node_similarity_search,
)
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk
from graphiti_core.utils.maintenance.community_operations import (
    get_community_clusters,
)
from tests.helpers_test import (
    GraphProvider,
    assert_entity_edge_equals,
    assert_entity_node_equals,
    assert_episodic_edge_equals,
    assert_episodic_node_equals,
    get_edge_count,
    get_node_count,
    group_id,
    group_id_2,
)
from tests.llm_runtime_helpers import make_llm_runtime

pytest_plugins = ('pytest_asyncio',)


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM"""
    mock_llm = Mock(spec=LLMClient)
    mock_llm.config = Mock()
    mock_llm.model = 'test-model'
    mock_llm.small_model = 'test-small-model'
    mock_llm.temperature = 0.0
    mock_llm.max_tokens = 1000

    # Mock the public method that's actually called
    mock_llm.generate_response = Mock()
    mock_llm.generate_response.return_value = {
        'tool_calls': [
            {
                'name': 'extract_entities',
                'arguments': {'entities': [{'entity': 'test_entity', 'entity_type': 'test_type'}]},
            }
        ]
    }

    return mock_llm


@pytest.fixture
def mock_cross_encoder_client():
    """Create a mock LLM"""
    mock_llm = Mock(spec=CrossEncoderClient)
    mock_llm.config = Mock()

    # Mock the public method that's actually called
    mock_llm.rerank = Mock()
    mock_llm.rerank.return_value = {
        'tool_calls': [
            {
                'name': 'extract_entities',
                'arguments': {'entities': [{'entity': 'test_entity', 'entity_type': 'test_type'}]},
            }
        ]
    }

    return mock_llm


@pytest.mark.asyncio
async def test_add_bulk(graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder_client):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as test fails on FalkorDB')

    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )

    await graphiti.build_indices_and_constraints()

    now = datetime.now()

    # Create episodic nodes
    episode_node_1 = EpisodicNode(
        name='test_episode',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice likes Bob',
        valid_at=now,
        entity_edges=[],  # Filled in later
    )
    episode_node_2 = EpisodicNode(
        name='test_episode_2',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Bob adores Alice',
        valid_at=now,
        entity_edges=[],  # Filled in later
    )

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='test_entity_1 summary',
        attributes={'age': 30, 'location': 'New York'},
    )
    await entity_node_1.generate_name_embedding(mock_embedder)

    entity_node_2 = EntityNode(
        name='test_entity_2',
        group_id=group_id,
        labels=['Entity', 'Person2'],
        created_at=now,
        summary='test_entity_2 summary',
        attributes={'age': 25, 'location': 'Los Angeles'},
    )
    await entity_node_2.generate_name_embedding(mock_embedder)

    entity_node_3 = EntityNode(
        name='test_entity_3',
        group_id=group_id,
        labels=['Entity', 'City', 'Location'],
        created_at=now,
        summary='test_entity_3 summary',
        attributes={'age': 25, 'location': 'Los Angeles'},
    )
    await entity_node_3.generate_name_embedding(mock_embedder)

    entity_node_4 = EntityNode(
        name='test_entity_4',
        group_id=group_id,
        labels=['Entity'],
        created_at=now,
        summary='test_entity_4 summary',
        attributes={'age': 25, 'location': 'Los Angeles'},
    )
    await entity_node_4.generate_name_embedding(mock_embedder)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        created_at=now,
        name='likes',
        fact='test_entity_1 relates to test_entity_2',
        episodes=[],
        expired_at=now,
        valid_at=now,
        invalid_at=now,
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)

    entity_edge_2 = EntityEdge(
        source_node_uuid=entity_node_3.uuid,
        target_node_uuid=entity_node_4.uuid,
        created_at=now,
        name='relates_to',
        fact='test_entity_3 relates to test_entity_4',
        episodes=[],
        expired_at=now,
        valid_at=now,
        invalid_at=now,
        group_id=group_id,
    )
    await entity_edge_2.generate_embedding(mock_embedder)

    # Create episodic to entity edges
    episodic_edge_1 = EpisodicEdge(
        source_node_uuid=episode_node_1.uuid,
        target_node_uuid=entity_node_1.uuid,
        created_at=now,
        group_id=group_id,
    )
    episodic_edge_2 = EpisodicEdge(
        source_node_uuid=episode_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        created_at=now,
        group_id=group_id,
    )
    episodic_edge_3 = EpisodicEdge(
        source_node_uuid=episode_node_2.uuid,
        target_node_uuid=entity_node_3.uuid,
        created_at=now,
        group_id=group_id,
    )
    episodic_edge_4 = EpisodicEdge(
        source_node_uuid=episode_node_2.uuid,
        target_node_uuid=entity_node_4.uuid,
        created_at=now,
        group_id=group_id,
    )

    # Cross reference the ids
    episode_node_1.entity_edges = [entity_edge_1.uuid]
    episode_node_2.entity_edges = [entity_edge_2.uuid]
    entity_edge_1.episodes = [episode_node_1.uuid, episode_node_2.uuid]
    entity_edge_2.episodes = [episode_node_2.uuid]

    # Test add bulk
    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode_node_1, episode_node_2],
        [episodic_edge_1, episodic_edge_2, episodic_edge_3, episodic_edge_4],
        [entity_node_1, entity_node_2, entity_node_3, entity_node_4],
        [entity_edge_1, entity_edge_2],
        mock_embedder,
    )

    node_ids = [
        episode_node_1.uuid,
        episode_node_2.uuid,
        entity_node_1.uuid,
        entity_node_2.uuid,
        entity_node_3.uuid,
        entity_node_4.uuid,
    ]
    edge_ids = [
        episodic_edge_1.uuid,
        episodic_edge_2.uuid,
        episodic_edge_3.uuid,
        episodic_edge_4.uuid,
        entity_edge_1.uuid,
        entity_edge_2.uuid,
    ]
    node_count = await get_node_count(graph_driver, node_ids)
    assert node_count == len(node_ids)
    edge_count = await get_edge_count(graph_driver, edge_ids)
    assert edge_count == len(edge_ids)

    # Test episodic nodes
    retrieved_episode = await graph_driver.episode_node_ops.get_by_uuid(
        graph_driver, episode_node_1.uuid, group_id=group_id
    )
    await assert_episodic_node_equals(retrieved_episode, episode_node_1)

    retrieved_episode = await graph_driver.episode_node_ops.get_by_uuid(
        graph_driver, episode_node_2.uuid, group_id=group_id
    )
    await assert_episodic_node_equals(retrieved_episode, episode_node_2)

    # Test entity nodes
    retrieved_entity_node = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, entity_node_1.uuid, group_id=group_id
    )
    await assert_entity_node_equals(graph_driver, retrieved_entity_node, entity_node_1)

    retrieved_entity_node = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, entity_node_2.uuid, group_id=group_id
    )
    await assert_entity_node_equals(graph_driver, retrieved_entity_node, entity_node_2)

    retrieved_entity_node = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, entity_node_3.uuid, group_id=group_id
    )
    await assert_entity_node_equals(graph_driver, retrieved_entity_node, entity_node_3)

    retrieved_entity_node = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, entity_node_4.uuid, group_id=group_id
    )
    await assert_entity_node_equals(graph_driver, retrieved_entity_node, entity_node_4)

    # Test episodic edges
    retrieved_episode_edge = await graph_driver.episodic_edge_ops.get_by_uuid(
        graph_driver, episodic_edge_1.uuid, group_id=group_id
    )
    await assert_episodic_edge_equals(retrieved_episode_edge, episodic_edge_1)

    retrieved_episode_edge = await graph_driver.episodic_edge_ops.get_by_uuid(
        graph_driver, episodic_edge_2.uuid, group_id=group_id
    )
    await assert_episodic_edge_equals(retrieved_episode_edge, episodic_edge_2)

    retrieved_episode_edge = await graph_driver.episodic_edge_ops.get_by_uuid(
        graph_driver, episodic_edge_3.uuid, group_id=group_id
    )
    await assert_episodic_edge_equals(retrieved_episode_edge, episodic_edge_3)

    retrieved_episode_edge = await graph_driver.episodic_edge_ops.get_by_uuid(
        graph_driver, episodic_edge_4.uuid, group_id=group_id
    )
    await assert_episodic_edge_equals(retrieved_episode_edge, episodic_edge_4)

    # Test entity edges
    retrieved_entity_edge = await graph_driver.entity_edge_ops.get_by_uuid(
        graph_driver, entity_edge_1.uuid, group_id=group_id
    )
    await assert_entity_edge_equals(graph_driver, retrieved_entity_edge, entity_edge_1)

    retrieved_entity_edge = await graph_driver.entity_edge_ops.get_by_uuid(
        graph_driver, entity_edge_2.uuid, group_id=group_id
    )
    await assert_entity_edge_equals(graph_driver, retrieved_entity_edge, entity_edge_2)


@pytest.mark.asyncio
async def test_remove_episode(
    graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder_client
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )

    await graphiti.build_indices_and_constraints()

    now = datetime.now()

    # Create episodic nodes
    episode_node = EpisodicNode(
        name='test_episode',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice likes Bob',
        valid_at=now,
        entity_edges=[],  # Filled in later
    )

    # Create entity nodes
    alice_node = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice summary',
        attributes={'age': 30, 'location': 'New York'},
    )
    await alice_node.generate_name_embedding(mock_embedder)

    bob_node = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person2'],
        created_at=now,
        summary='Bob summary',
        attributes={'age': 25, 'location': 'Los Angeles'},
    )
    await bob_node.generate_name_embedding(mock_embedder)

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
    await entity_edge.generate_embedding(mock_embedder)

    # Create episodic to entity edges
    episodic_alice_edge = EpisodicEdge(
        source_node_uuid=episode_node.uuid,
        target_node_uuid=alice_node.uuid,
        created_at=now,
        group_id=group_id,
    )
    episodic_bob_edge = EpisodicEdge(
        source_node_uuid=episode_node.uuid,
        target_node_uuid=bob_node.uuid,
        created_at=now,
        group_id=group_id,
    )

    # Cross reference the ids
    episode_node.entity_edges = [entity_edge.uuid]
    entity_edge.episodes = [episode_node.uuid]

    # Test add bulk
    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode_node],
        [episodic_alice_edge, episodic_bob_edge],
        [alice_node, bob_node],
        [entity_edge],
        mock_embedder,
    )

    node_ids = [episode_node.uuid, alice_node.uuid, bob_node.uuid]
    edge_ids = [episodic_alice_edge.uuid, episodic_bob_edge.uuid, entity_edge.uuid]
    node_count = await get_node_count(graph_driver, node_ids)
    assert node_count == 3
    edge_count = await get_edge_count(graph_driver, edge_ids)
    assert edge_count == 3

    # Test remove episode
    await graphiti.remove_episode(episode_node.uuid, group_id=group_id)
    node_count = await get_node_count(graph_driver, node_ids)
    assert node_count == 0
    edge_count = await get_edge_count(graph_driver, edge_ids)
    assert edge_count == 0

    # Test add bulk again
    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode_node],
        [episodic_alice_edge, episodic_bob_edge],
        [alice_node, bob_node],
        [entity_edge],
        mock_embedder,
    )
    node_count = await get_node_count(graph_driver, node_ids)
    assert node_count == 3
    edge_count = await get_edge_count(graph_driver, edge_ids)
    assert edge_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize('remove_first_episode_first', [True, False])
async def test_remove_episode_keeps_restated_fact(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
    remove_first_episode_first,
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    mock_llm_client.generate_response = AsyncMock(
        return_value={
            'summaries': [
                {'name': 'Alice', 'summary': 'Alice summary'},
                {'name': 'Bob', 'summary': 'Bob summary'},
            ]
        }
    )
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    episode1 = EpisodicNode(
        name='episode1',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice likes Bob',
        valid_at=now,
    )
    episode2 = EpisodicNode(
        name='episode2',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice likes Bob',
        valid_at=now,
    )
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice summary',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Bob summary',
    )
    await alice.generate_name_embedding(mock_embedder)
    await bob.generate_name_embedding(mock_embedder)

    edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='likes',
        fact='Alice likes Bob',
        episodes=[episode1.uuid, episode2.uuid],
        valid_at=now,
        group_id=group_id,
    )
    await edge.generate_embedding(mock_embedder)
    fact_embedding = edge.fact_embedding

    episode1.entity_edges = [edge.uuid]
    episode2.entity_edges = [edge.uuid]
    mention_edges = [
        EpisodicEdge(
            source_node_uuid=episode.uuid,
            target_node_uuid=node.uuid,
            created_at=now,
            group_id=group_id,
        )
        for episode in [episode1, episode2]
        for node in [alice, bob]
    ]

    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode1, episode2],
        mention_edges,
        [alice, bob],
        [edge],
        mock_embedder,
    )

    episode_to_remove_first = episode1 if remove_first_episode_first else episode2
    episode_to_remove_second = episode2 if remove_first_episode_first else episode1

    await graphiti.remove_episode(episode_to_remove_first.uuid, group_id=group_id)

    surviving_edge = await graph_driver.entity_edge_ops.get_by_uuid(
        graph_driver, edge.uuid, group_id=group_id
    )
    await graph_driver.entity_edge_ops.load_embeddings(
        graph_driver, surviving_edge, group_id=group_id
    )
    assert surviving_edge.episodes == [episode_to_remove_second.uuid]
    assert np.allclose(surviving_edge.fact_embedding, fact_embedding)
    assert (
        await get_node_count(graph_driver, [episode_to_remove_first.uuid, alice.uuid, bob.uuid])
        == 2
    )

    await graphiti.remove_episode(episode_to_remove_second.uuid, group_id=group_id)

    assert await get_edge_count(graph_driver, [edge.uuid]) == 0
    assert (
        await get_node_count(graph_driver, [episode_to_remove_second.uuid, alice.uuid, bob.uuid])
        == 0
    )


@pytest.mark.asyncio
async def test_remove_episode_rebuilds_summary_from_remaining_episodes(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    mock_llm_client.generate_response = AsyncMock(
        return_value={
            'summaries': [
                {'name': 'Alice', 'summary': 'Alice works on the pilot project.'},
            ]
        }
    )
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    episode1 = EpisodicNode(
        name='episode1',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=1),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice mentioned OLD_MARKER and spoke with Bob.',
        valid_at=now - timedelta(days=1),
    )
    episode2 = EpisodicNode(
        name='episode2',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice works on the pilot project with Carol.',
        valid_at=now,
    )
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice has marker OLD_MARKER\nAlice works on the pilot project.',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Bob summary',
    )
    carol = EntityNode(
        name='Carol',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Carol summary',
    )
    await alice.generate_name_embedding(mock_embedder)
    await bob.generate_name_embedding(mock_embedder)
    carol.name_embedding = [0.3] * 384

    edge1 = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='has_marker',
        fact='Alice has marker OLD_MARKER',
        episodes=[episode1.uuid],
        valid_at=now - timedelta(days=1),
        group_id=group_id,
    )
    edge2 = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=carol.uuid,
        created_at=now,
        name='works_on',
        fact='Alice works on the pilot project',
        episodes=[episode2.uuid],
        valid_at=now,
        group_id=group_id,
    )
    edge1.fact_embedding = [0.1] * 384
    edge2.fact_embedding = [0.2] * 384
    episode1.entity_edges = [edge1.uuid]
    episode2.entity_edges = [edge2.uuid]
    mention_edges = [
        EpisodicEdge(
            source_node_uuid=episode.uuid,
            target_node_uuid=node.uuid,
            created_at=now,
            group_id=group_id,
        )
        for episode, nodes in [(episode1, [alice, bob]), (episode2, [alice, carol])]
        for node in nodes
    ]

    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode1, episode2],
        mention_edges,
        [alice, bob, carol],
        [edge1, edge2],
        mock_embedder,
    )
    await graph_driver.entity_node_ops.load_embeddings(graph_driver, alice, group_id=group_id)
    alice_name_embedding = alice.name_embedding

    await graphiti.remove_episode(episode1.uuid, group_id=group_id)

    prompt_texts = [
        '\n'.join(message.content for message in call.args[0])
        for call in mock_llm_client.generate_response.await_args_list
    ]
    assert len(prompt_texts) == 1
    assert episode2.content in prompt_texts[0]
    assert all('OLD_MARKER' not in prompt_text for prompt_text in prompt_texts)

    retrieved_alice = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, alice.uuid, group_id=group_id
    )
    await graphiti.nodes.entity.load_name_embedding(retrieved_alice, group_id=group_id)
    assert retrieved_alice.summary == 'Alice works on the pilot project.'
    assert retrieved_alice.name_embedding == alice_name_embedding
    assert await get_node_count(graph_driver, [bob.uuid]) == 0
    assert await get_edge_count(graph_driver, [edge1.uuid]) == 0
    assert await get_node_count(graph_driver, [carol.uuid]) == 1
    assert await get_edge_count(graph_driver, [edge2.uuid]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('rebuild_response', 'with_remaining_edge', 'expected_summary'),
    [
        pytest.param(
            {'summaries': []},
            False,
            '',
            id='model_skips_entity-no_remaining_facts',
        ),
        pytest.param(
            {'summaries': [{'name': 'Alicia', 'summary': 'Not the stored name.'}]},
            False,
            '',
            id='model_names_unknown_entity-no_remaining_facts',
        ),
        pytest.param(
            {'summaries': []},
            True,
            'Alice works with Bob',
            id='model_skips_entity-reconstructs_from_remaining_facts',
        ),
        pytest.param(
            {'summaries': [{'name': 'Alicia', 'summary': 'Not the stored name.'}]},
            True,
            'Alice works with Bob',
            id='model_names_unknown_entity-reconstructs_from_remaining_facts',
        ),
    ],
)
async def test_remove_episode_replaces_summary_when_rebuild_returns_none(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
    rebuild_response,
    with_remaining_edge,
    expected_summary,
):
    """An empty rebuild uses current facts or clears the previous summary."""
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    mock_llm_client.generate_response = AsyncMock(return_value=rebuild_response)
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    episode1 = EpisodicNode(
        name='episode1',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=1),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice works on the pilot project.',
        valid_at=now - timedelta(days=1),
    )
    episode2 = EpisodicNode(
        name='episode2',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice still works with Bob.',
        valid_at=now,
    )
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice summary from removed episode',
    )
    await alice.generate_name_embedding(mock_embedder)

    entity_edges: list[EntityEdge] = []
    nodes = [alice]
    if with_remaining_edge:
        bob = EntityNode(
            name='Bob',
            group_id=group_id,
            labels=['Entity', 'Person'],
            created_at=now,
            summary='Bob summary',
        )
        await bob.generate_name_embedding(mock_embedder)
        edge = EntityEdge(
            source_node_uuid=alice.uuid,
            target_node_uuid=bob.uuid,
            created_at=now,
            name='works_with',
            fact='Alice works with Bob',
            episodes=[episode2.uuid],
            valid_at=now,
            expired_at=now,
            invalid_at=now + timedelta(days=7),
            group_id=group_id,
        )
        await edge.generate_embedding(mock_embedder)
        entity_edges.append(edge)
        nodes.append(bob)
        episode2.entity_edges = [edge.uuid]

    mention_edges = [
        EpisodicEdge(
            source_node_uuid=episode.uuid,
            target_node_uuid=node.uuid,
            created_at=now,
            group_id=group_id,
        )
        for episode in [episode1, episode2]
        for node in nodes
    ]

    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode1, episode2],
        mention_edges,
        nodes,
        entity_edges,
        mock_embedder,
    )

    await graphiti.remove_episode(episode1.uuid, group_id=group_id)

    retrieved_alice = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, alice.uuid, group_id=group_id
    )
    assert retrieved_alice.summary == expected_summary


@pytest.mark.asyncio
@pytest.mark.parametrize('with_current_fact', [False, True])
async def test_remove_episode_fallback_only_uses_current_facts(monkeypatch, with_current_fact):
    now = graphiti_module.utc_now()
    removed = Mock(uuid='removed', group_id=group_id, entity_edges=['removed-edge'])
    remaining = Mock(uuid='remaining', group_id=group_id, valid_at=now)
    node = EntityNode(name='Alice', group_id=group_id, summary='Removed information')
    edges = [
        Mock(group_id=group_id, fact='Future information', valid_at=now + timedelta(days=1)),
    ]
    if with_current_fact:
        edges.append(
            Mock(
                group_id=group_id,
                fact='Current information',
                valid_at=now - timedelta(days=1),
                invalid_at=now + timedelta(days=1),
                uuid='current-edge',
            )
        )
    driver = Mock(
        entity_edge_ops=AsyncMock(),
        entity_node_ops=AsyncMock(),
        episode_node_ops=AsyncMock(),
    )
    driver.entity_node_ops.get_episode_mention_count.return_value = 2
    driver.entity_node_ops.delete_mentioned_only_by.return_value = []
    driver.entity_edge_ops.get_by_node_uuid.return_value = edges
    driver.episode_node_ops.get_by_entity_node_uuid.return_value = [remaining]
    graph = Mock(
        max_coroutines=1,
        _resolve_request_scope=Mock(return_value=(group_id, driver, Mock())),
    )
    monkeypatch.setattr(graphiti_module, 'get_episode_by_uuid', AsyncMock(return_value=removed))
    monkeypatch.setattr(graphiti_module, 'get_mentioned_nodes', AsyncMock(return_value=[node]))
    monkeypatch.setattr(graphiti_module, '_extract_entity_summaries_batch', AsyncMock())
    monkeypatch.setattr(graphiti_module, 'utc_now', lambda: now)

    await Graphiti.remove_episode(graph, removed.uuid, group_id)

    expected = 'Current information' if with_current_fact else ''
    driver.entity_node_ops.update_summary.assert_awaited_once_with(
        driver, node.uuid, group_id, expected
    )


@pytest.mark.asyncio
async def test_remove_episode_fallback_skips_superseded_facts(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
):
    """The fact fallback must not restate facts Graphiti has invalidated.

    get_by_node_uuid returns superseded edges (expired_at set by contradiction
    resolution) next to the facts that replaced them, so a fallback that lists
    every remaining fact verbatim can assert both sides of a contradiction --
    or only the dead side when the replacement lived in the removed episode.
    Facts whose invalid_at has passed are skipped, while a fact with a future
    invalid_at survives even when expired_at is already populated. Survivors
    are joined in valid_at order (created_at/uuid tiebreakers) so truncation
    keeps the same facts on every backend, regardless of driver return order.
    The edges below are inserted out of valid_at order to pin that ordering.
    """
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    mock_llm_client.generate_response = AsyncMock(return_value={'summaries': []})
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    episode1 = EpisodicNode(
        name='episode1',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=1),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice works on the pilot project.',
        valid_at=now - timedelta(days=1),
    )
    episode2 = EpisodicNode(
        name='episode2',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice still works with Bob.',
        valid_at=now,
    )
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice summary',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Bob summary',
    )
    charlie = EntityNode(
        name='Charlie',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Charlie summary',
    )
    for node in [alice, bob, charlie]:
        await node.generate_name_embedding(mock_embedder)

    superseded_edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='works_with',
        fact='Alice works with Bob',
        episodes=[episode2.uuid],
        valid_at=now - timedelta(days=2),
        expired_at=now,
        invalid_at=now - timedelta(days=1),
        group_id=group_id,
    )
    later_edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=charlie.uuid,
        created_at=now,
        name='knows',
        fact='Alice knows Charlie',
        episodes=[episode2.uuid],
        valid_at=now - timedelta(days=1),
        group_id=group_id,
    )
    future_ending_edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='likes',
        fact='Alice likes Bob',
        episodes=[episode2.uuid],
        valid_at=now,
        expired_at=now,
        invalid_at=now + timedelta(days=7),
        group_id=group_id,
    )
    earlier_edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='manages',
        fact='Alice manages Bob',
        episodes=[episode2.uuid],
        valid_at=now - timedelta(days=3),
        group_id=group_id,
    )
    future_starting_edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=charlie.uuid,
        created_at=now,
        name='manages',
        fact='Alice manages Charlie',
        episodes=[episode2.uuid],
        valid_at=now + timedelta(days=1),
        group_id=group_id,
    )
    entity_edges = [superseded_edge, future_ending_edge, later_edge, earlier_edge]
    for edge in entity_edges:
        await edge.generate_embedding(mock_embedder)
    future_starting_edge.fact_embedding = [0.1] * 384
    entity_edges.append(future_starting_edge)

    mention_edges = [
        EpisodicEdge(
            source_node_uuid=episode.uuid,
            target_node_uuid=node.uuid,
            created_at=now,
            group_id=group_id,
        )
        for episode in [episode1, episode2]
        for node in [alice, bob, charlie]
    ]

    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode1, episode2],
        mention_edges,
        [alice, bob, charlie],
        entity_edges,
        mock_embedder,
    )

    await graphiti.remove_episode(episode1.uuid, group_id=group_id)

    retrieved_alice = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, alice.uuid, group_id=group_id
    )
    assert retrieved_alice.summary == 'Alice manages Bob\nAlice knows Charlie\nAlice likes Bob'


@pytest.mark.asyncio
async def test_remove_episode_rebuilds_summary_in_batches(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
    monkeypatch,
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    monkeypatch.setattr('graphiti_core.graphiti.SUMMARY_REBUILD_BATCH_SIZE', 2)
    mock_llm_client.generate_response = AsyncMock(
        side_effect=[
            {'summaries': [{'name': 'Alice', 'summary': 'summary-1'}]},
            {'summaries': [{'name': 'Alice', 'summary': 'summary-2'}]},
        ]
    )
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    episode_to_remove = EpisodicNode(
        name='episode_to_remove',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=4),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice mentioned OLD_MARKER and spoke with Bob.',
        valid_at=now - timedelta(days=4),
    )
    episode_oldest = EpisodicNode(
        name='episode_oldest',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=3),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice started the first remaining project.',
        valid_at=now - timedelta(days=3),
    )
    episode_second_oldest = EpisodicNode(
        name='episode_second_oldest',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=2),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice continued the second remaining project.',
        valid_at=now - timedelta(days=2),
    )
    episode_newest = EpisodicNode(
        name='episode_newest',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=1),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice completed the newest remaining project.',
        valid_at=now - timedelta(days=1),
    )
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice original summary',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Bob summary',
    )
    await alice.generate_name_embedding(mock_embedder)
    await bob.generate_name_embedding(mock_embedder)
    edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='has_marker',
        fact='Alice has marker OLD_MARKER',
        episodes=[episode_to_remove.uuid],
        valid_at=now - timedelta(days=4),
        group_id=group_id,
    )
    edge.fact_embedding = [0.1] * 384
    episode_to_remove.entity_edges = [edge.uuid]
    mention_edges = [
        EpisodicEdge(
            source_node_uuid=episode.uuid,
            target_node_uuid=node.uuid,
            created_at=now,
            group_id=group_id,
        )
        for episode, nodes in [
            (episode_to_remove, [alice, bob]),
            (episode_oldest, [alice]),
            (episode_second_oldest, [alice]),
            (episode_newest, [alice]),
        ]
        for node in nodes
    ]
    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode_to_remove, episode_oldest, episode_second_oldest, episode_newest],
        mention_edges,
        [alice, bob],
        [edge],
        mock_embedder,
    )

    await graphiti.remove_episode(episode_to_remove.uuid, group_id=group_id)

    retrieved_alice = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, alice.uuid, group_id=group_id
    )
    await graphiti.nodes.entity.load_name_embedding(retrieved_alice, group_id=group_id)
    assert retrieved_alice.summary == 'summary-2'
    assert mock_llm_client.generate_response.await_count == 2

    prompt_texts = [
        '\n'.join(message.content for message in call.args[0])
        for call in mock_llm_client.generate_response.await_args_list
    ]
    assert episode_oldest.content in prompt_texts[0]
    assert episode_second_oldest.content in prompt_texts[0]
    assert episode_newest.content not in prompt_texts[0]
    assert episode_newest.content in prompt_texts[1]
    assert 'summary-1' in prompt_texts[1]
    assert await get_node_count(graph_driver, [episode_to_remove.uuid, bob.uuid]) == 0
    assert await get_edge_count(graph_driver, [edge.uuid]) == 0


@pytest.mark.asyncio
async def test_remove_episode_keeps_old_summary_when_rebuild_fails(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
    monkeypatch,
    caplog,
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    monkeypatch.setattr('graphiti_core.graphiti.SUMMARY_REBUILD_BATCH_SIZE', 1)
    mock_llm_client.generate_response = AsyncMock(
        side_effect=[
            {'summaries': [{'name': 'Alice', 'summary': 'summary-1'}]},
            RuntimeError('summary failure'),
        ]
    )
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    episode_to_remove = EpisodicNode(
        name='episode_to_remove',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=3),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice mentioned OLD_MARKER and spoke with Bob.',
        valid_at=now - timedelta(days=3),
    )
    episode_oldest = EpisodicNode(
        name='episode_oldest',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=2),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice started the first remaining project.',
        valid_at=now - timedelta(days=2),
    )
    episode_newest = EpisodicNode(
        name='episode_newest',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=1),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice completed the second remaining project.',
        valid_at=now - timedelta(days=1),
    )
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice has marker OLD_MARKER',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Bob summary',
    )
    await alice.generate_name_embedding(mock_embedder)
    await bob.generate_name_embedding(mock_embedder)
    edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='has_marker',
        fact='Alice has marker OLD_MARKER',
        episodes=[episode_to_remove.uuid],
        valid_at=now - timedelta(days=3),
        group_id=group_id,
    )
    edge.fact_embedding = [0.1] * 384
    episode_to_remove.entity_edges = [edge.uuid]
    mention_edges = [
        EpisodicEdge(
            source_node_uuid=episode.uuid,
            target_node_uuid=node.uuid,
            created_at=now,
            group_id=group_id,
        )
        for episode, nodes in [
            (episode_to_remove, [alice, bob]),
            (episode_oldest, [alice]),
            (episode_newest, [alice]),
        ]
        for node in nodes
    ]
    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode_to_remove, episode_oldest, episode_newest],
        mention_edges,
        [alice, bob],
        [edge],
        mock_embedder,
    )

    await graphiti.remove_episode(episode_to_remove.uuid, group_id=group_id)

    assert mock_llm_client.generate_response.await_count == 2
    assert await get_node_count(graph_driver, [episode_to_remove.uuid, bob.uuid]) == 0
    assert await get_edge_count(graph_driver, [edge.uuid]) == 0
    retrieved_alice = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, alice.uuid, group_id=group_id
    )
    assert retrieved_alice.summary == 'Alice has marker OLD_MARKER'
    assert any(
        record.levelname == 'ERROR' and alice.uuid in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_remove_episode_keeps_entities_mentioned_by_concurrent_add(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
    monkeypatch,
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    # Regression test for #2159. remove_episode counts the MENTIONS of each entity the
    # episode mentions, then deletes the entities only that episode mentions. An
    # add_episode that writes in between must not lose its mentions and facts.
    mock_llm_client.generate_response = AsyncMock(
        return_value={
            'summaries': [
                {'name': 'Alice', 'summary': 'Alice reviewed the report of Bob.'},
                {'name': 'Bob', 'summary': 'Bob wrote a report.'},
            ]
        }
    )
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    episode_to_remove = EpisodicNode(
        name='episode_to_remove',
        group_id=group_id,
        labels=[],
        created_at=now - timedelta(days=1),
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice mentioned OLD_MARKER to Bob and Carol.',
        valid_at=now - timedelta(days=1),
    )
    added_episode = EpisodicNode(
        name='added_episode',
        group_id=group_id,
        labels=[],
        created_at=now,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Alice reviewed the report of Bob.',
        valid_at=now,
    )
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice has marker OLD_MARKER',
        attributes={'location': 'London'},
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Bob summary',
    )
    carol = EntityNode(
        name='Carol',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Carol summary',
    )
    await alice.generate_name_embedding(mock_embedder)
    await bob.generate_name_embedding(mock_embedder)
    carol.name_embedding = [0.3] * 384

    removed_edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='has_marker',
        fact='Alice has marker OLD_MARKER',
        episodes=[episode_to_remove.uuid],
        valid_at=now - timedelta(days=1),
        group_id=group_id,
    )
    added_edge = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='reviewed',
        fact='Alice reviewed the report of Bob',
        episodes=[added_episode.uuid],
        valid_at=now,
        group_id=group_id,
    )
    removed_edge.fact_embedding = [0.1] * 384
    added_edge.fact_embedding = [0.2] * 384
    episode_to_remove.entity_edges = [removed_edge.uuid]
    added_episode.entity_edges = [added_edge.uuid]

    def mentions(episode: EpisodicNode, nodes: list[EntityNode]) -> list[EpisodicEdge]:
        return [
            EpisodicEdge(
                source_node_uuid=episode.uuid,
                target_node_uuid=node.uuid,
                created_at=now,
                group_id=group_id,
            )
            for node in nodes
        ]

    await add_nodes_and_edges_bulk(
        graph_driver,
        [episode_to_remove],
        mentions(episode_to_remove, [alice, bob, carol]),
        [alice, bob, carol],
        [removed_edge],
        mock_embedder,
    )
    added_mentions = mentions(added_episode, [alice, bob])

    # Force the order count -> add_episode's bulk write -> delete: remove_episode is held after
    # its last mention count until the concurrent bulk write has returned.
    counted = asyncio.Event()
    written = asyncio.Event()
    node_ops = graph_driver.entity_node_ops
    count_mentions = node_ops.get_episode_mention_count
    counts = 0

    async def count_then_wait_for_write(*args, **kwargs):
        nonlocal counts
        result = await count_mentions(*args, **kwargs)
        counts += 1
        if counts == 3:  # Alice, Bob and Carol
            counted.set()
            await asyncio.wait_for(written.wait(), timeout=30)
        return result

    monkeypatch.setattr(node_ops, 'get_episode_mention_count', count_then_wait_for_write)

    async def add_after_count():
        await asyncio.wait_for(counted.wait(), timeout=30)
        try:
            alice.attributes['location'] = 'Paris'
            await add_nodes_and_edges_bulk(
                graph_driver,
                [added_episode],
                added_mentions,
                [alice, bob],
                [added_edge],
                mock_embedder,
            )
            updated = await node_ops.get_by_uuid(graph_driver, alice.uuid, group_id=group_id)
            assert updated.attributes['location'] == 'Paris'
        finally:
            written.set()

    await asyncio.gather(
        graphiti.remove_episode(episode_to_remove.uuid, group_id=group_id), add_after_count()
    )

    # The added episode, its fact, its mentions and the entities it mentions survive.
    assert await get_node_count(graph_driver, [added_episode.uuid, alice.uuid, bob.uuid]) == 3
    assert (
        await get_edge_count(
            graph_driver, [added_edge.uuid, *[mention.uuid for mention in added_mentions]]
        )
        == 3
    )
    # The removed episode, its fact and the entity only it mentioned are still deleted.
    assert await get_node_count(graph_driver, [episode_to_remove.uuid, carol.uuid]) == 0
    assert await get_edge_count(graph_driver, [removed_edge.uuid]) == 0
    # The surviving entities are rebuilt from the added episode only.
    prompt_texts = [
        '\n'.join(message.content for message in call.args[0])
        for call in mock_llm_client.generate_response.await_args_list
    ]
    assert len(prompt_texts) == 2
    assert all(added_episode.content in prompt_text for prompt_text in prompt_texts)
    assert all('OLD_MARKER' not in prompt_text for prompt_text in prompt_texts)
    retrieved_alice = await graph_driver.entity_node_ops.get_by_uuid(
        graph_driver, alice.uuid, group_id=group_id
    )
    assert retrieved_alice.summary == 'Alice reviewed the report of Bob.'
    assert retrieved_alice.attributes['location'] == 'Paris'


@pytest.mark.asyncio
async def test_remove_episode_keeps_facts_restated_by_concurrent_add(
    graph_driver,
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
    monkeypatch,
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    # An add_episode that restates facts of the episode being removed appends its own episode
    # to them. remove_episode must keep those facts and that episode, even when the add writes
    # after remove_episode has started.
    mock_llm_client.generate_response = AsyncMock(
        return_value={
            'summaries': [
                {'name': 'Alice', 'summary': 'Alice summary'},
                {'name': 'Bob', 'summary': 'Bob summary'},
            ]
        }
    )
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()

    def make_episode(name: str, content: str) -> EpisodicNode:
        return EpisodicNode(
            name=name,
            group_id=group_id,
            labels=[],
            created_at=now,
            source=EpisodeType.message,
            source_description='conversation message',
            content=content,
            valid_at=now,
        )

    shared_episode = make_episode('shared_episode', 'Alice works with Bob.')
    episode_to_remove = make_episode(
        'episode_to_remove', 'Alice works with Bob. Alice manages Bob.'
    )
    added_episode = make_episode('added_episode', 'Alice works with Bob. Alice manages Bob.')
    alice = EntityNode(
        name='Alice',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Alice summary',
    )
    bob = EntityNode(
        name='Bob',
        group_id=group_id,
        labels=['Entity', 'Person'],
        created_at=now,
        summary='Bob summary',
    )
    await alice.generate_name_embedding(mock_embedder)
    await bob.generate_name_embedding(mock_embedder)

    # A fact only the removed episode supports, and one it shares with another episode.
    manages = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='manages',
        fact='Alice manages Bob',
        episodes=[episode_to_remove.uuid],
        valid_at=now,
        group_id=group_id,
    )
    works_with = EntityEdge(
        source_node_uuid=alice.uuid,
        target_node_uuid=bob.uuid,
        created_at=now,
        name='works_with',
        fact='Alice works with Bob',
        episodes=[shared_episode.uuid, episode_to_remove.uuid],
        valid_at=now,
        group_id=group_id,
    )
    await manages.generate_embedding(mock_embedder)
    await works_with.generate_embedding(mock_embedder)
    works_with_embedding = works_with.fact_embedding
    shared_episode.entity_edges = [works_with.uuid]
    episode_to_remove.entity_edges = [manages.uuid, works_with.uuid]
    added_episode.entity_edges = [manages.uuid, works_with.uuid]

    def mentions(episode: EpisodicNode) -> list[EpisodicEdge]:
        return [
            EpisodicEdge(
                source_node_uuid=episode.uuid,
                target_node_uuid=node.uuid,
                created_at=now,
                group_id=group_id,
            )
            for node in [alice, bob]
        ]

    await add_nodes_and_edges_bulk(
        graph_driver,
        [shared_episode, episode_to_remove],
        mentions(shared_episode) + mentions(episode_to_remove),
        [alice, bob],
        [manages, works_with],
        mock_embedder,
    )

    # The add restates both facts: it appends its episode to each and saves them, as
    # add_episode does for a fact it resolves to an existing one.
    restated = [
        manages.model_copy(update={'episodes': [*manages.episodes, added_episode.uuid]}),
        works_with.model_copy(update={'episodes': [*works_with.episodes, added_episode.uuid]}),
    ]

    # Force the order: remove_episode starts and finds what the episode mentions, then the
    # add's bulk write runs, then remove_episode changes the facts.
    started = asyncio.Event()
    written = asyncio.Event()
    get_mentioned = graphiti_module.get_mentioned_nodes

    async def get_mentioned_then_wait_for_write(driver, episodes):
        nodes = await get_mentioned(driver, episodes)
        started.set()
        await asyncio.wait_for(written.wait(), timeout=30)
        return nodes

    monkeypatch.setattr(graphiti_module, 'get_mentioned_nodes', get_mentioned_then_wait_for_write)

    async def add_after_start():
        await asyncio.wait_for(started.wait(), timeout=30)
        try:
            await add_nodes_and_edges_bulk(
                graph_driver,
                [added_episode],
                mentions(added_episode),
                [alice, bob],
                restated,
                mock_embedder,
            )
        finally:
            written.set()

    await asyncio.gather(
        graphiti.remove_episode(episode_to_remove.uuid, group_id=group_id), add_after_start()
    )

    # Both facts survive, supported by the remaining episodes only.
    retrieved_manages = await graph_driver.entity_edge_ops.get_by_uuid(
        graph_driver, manages.uuid, group_id=group_id
    )
    assert retrieved_manages.episodes == [added_episode.uuid]
    retrieved_works_with = await graph_driver.entity_edge_ops.get_by_uuid(
        graph_driver, works_with.uuid, group_id=group_id
    )
    assert retrieved_works_with.episodes == [shared_episode.uuid, added_episode.uuid]
    await graph_driver.entity_edge_ops.load_embeddings(
        graph_driver, retrieved_works_with, group_id=group_id
    )
    assert np.allclose(retrieved_works_with.fact_embedding, works_with_embedding)
    # The removed episode is deleted, and the other episodes and the entities are kept.
    assert await get_node_count(graph_driver, [episode_to_remove.uuid]) == 0
    assert (
        await get_node_count(
            graph_driver, [shared_episode.uuid, added_episode.uuid, alice.uuid, bob.uuid]
        )
        == 4
    )


@pytest.mark.asyncio
async def test_graphiti_retrieve_episodes(
    graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder_client
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as test fails on FalkorDB')

    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )

    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    valid_at_1 = now - timedelta(days=2)
    valid_at_2 = now - timedelta(days=4)
    valid_at_3 = now - timedelta(days=6)

    # Create episodic nodes
    episode_node_1 = EpisodicNode(
        name='test_episode_1',
        labels=[],
        created_at=now,
        valid_at=valid_at_1,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Test message 1',
        entity_edges=[],
        group_id=group_id,
    )
    episode_node_2 = EpisodicNode(
        name='test_episode_2',
        labels=[],
        created_at=now,
        valid_at=valid_at_2,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Test message 2',
        entity_edges=[],
        group_id=group_id,
    )
    episode_node_3 = EpisodicNode(
        name='test_episode_3',
        labels=[],
        created_at=now,
        valid_at=valid_at_3,
        source=EpisodeType.message,
        source_description='conversation message',
        content='Test message 3',
        entity_edges=[],
        group_id=group_id,
    )

    # Save the nodes
    await graph_driver.episode_node_ops.save(graph_driver, episode_node_1)
    await graph_driver.episode_node_ops.save(graph_driver, episode_node_2)
    await graph_driver.episode_node_ops.save(graph_driver, episode_node_3)

    node_ids = [episode_node_1.uuid, episode_node_2.uuid, episode_node_3.uuid]
    node_count = await get_node_count(graph_driver, node_ids)
    assert node_count == 3

    # Retrieve episodes
    query_time = now - timedelta(days=3)
    episodes = await graphiti.retrieve_episodes(
        query_time, last_n=5, group_ids=[group_id], source=EpisodeType.message
    )
    assert len(episodes) == 2
    assert episodes[0].name == episode_node_3.name
    assert episodes[1].name == episode_node_2.name


@pytest.mark.asyncio
async def test_get_community_clusters(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as test fails on FalkorDB')

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)
    entity_node_3 = EntityNode(
        name='test_entity_3',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id_2,
    )
    await entity_node_3.generate_name_embedding(mock_embedder)
    entity_node_4 = EntityNode(
        name='test_entity_4',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id_2,
    )
    await entity_node_4.generate_name_embedding(mock_embedder)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        name='RELATES_TO',
        fact='test_entity_1 relates to test_entity_2',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)
    entity_edge_2 = EntityEdge(
        source_node_uuid=entity_node_3.uuid,
        target_node_uuid=entity_node_4.uuid,
        name='RELATES_TO',
        fact='test_entity_3 relates to test_entity_4',
        created_at=datetime.now(),
        group_id=group_id_2,
    )
    await entity_edge_2.generate_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_3)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_4)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_1)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_2)

    node_ids = [entity_node_1.uuid, entity_node_2.uuid, entity_node_3.uuid, entity_node_4.uuid]
    edge_ids = [entity_edge_1.uuid, entity_edge_2.uuid]
    node_count = await get_node_count(graph_driver, node_ids)
    assert node_count == 4
    edge_count = await get_edge_count(graph_driver, edge_ids)
    assert edge_count == 2

    # Get community clusters
    clusters = await get_community_clusters(graph_driver, group_ids=None)
    assert len(clusters) == 2
    assert len(clusters[0]) == 2
    assert len(clusters[1]) == 2
    entities_1 = set([node.name for node in clusters[0]])
    entities_2 = set([node.name for node in clusters[1]])
    assert entities_1 == set(['test_entity_1', 'test_entity_2']) or entities_2 == set(
        ['test_entity_1', 'test_entity_2']
    )
    assert entities_1 == set(['test_entity_3', 'test_entity_4']) or entities_2 == set(
        ['test_entity_3', 'test_entity_4']
    )


@pytest.mark.asyncio
async def test_build_communities_rejects_empty_group_ids(
    graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder_client
):
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    with pytest.raises(GroupIdValidationError):
        await graphiti.build_communities(group_ids=[])


@pytest.mark.asyncio
async def test_get_mentioned_nodes(graph_driver, mock_embedder):
    # Create episodic nodes
    episodic_node_1 = EpisodicNode(
        name='test_episodic_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
        source=EpisodeType.message,
        source_description='test_source_description',
        content='test_content',
        valid_at=datetime.now(),
    )
    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)

    # Create episodic to entity edges
    episodic_edge_1 = EpisodicEdge(
        source_node_uuid=episodic_node_1.uuid,
        target_node_uuid=entity_node_1.uuid,
        created_at=datetime.now(),
        group_id=group_id,
    )

    # Save the graph
    await graph_driver.episode_node_ops.save(graph_driver, episodic_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.episodic_edge_ops.save(graph_driver, episodic_edge_1)

    # Get mentioned nodes
    mentioned_nodes = await get_mentioned_nodes(graph_driver, [episodic_node_1])
    assert len(mentioned_nodes) == 1
    assert mentioned_nodes[0].name == entity_node_1.name


@pytest.mark.asyncio
async def test_get_communities_by_nodes(graph_driver, mock_embedder):
    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)

    # Create community nodes
    community_node_1 = CommunityNode(
        name='test_community_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await community_node_1.generate_name_embedding(mock_embedder)

    # Create community to entity edges
    community_edge_1 = CommunityEdge(
        source_node_uuid=community_node_1.uuid,
        target_node_uuid=entity_node_1.uuid,
        created_at=datetime.now(),
        group_id=group_id,
    )

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.community_node_ops.save(graph_driver, community_node_1)
    await graph_driver.community_edge_ops.save(graph_driver, community_edge_1)

    # Get communities by nodes
    communities = await get_communities_by_nodes(graph_driver, [entity_node_1])
    assert len(communities) == 1
    assert communities[0].name == community_node_1.name


@pytest.mark.asyncio
async def test_remove_episode_deletes_only_communities_left_empty(
    graph_driver, mock_llm_client, mock_embedder, mock_cross_encoder_client
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    mock_llm_client.generate_response = AsyncMock(return_value={'summaries': []})
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    now = datetime.now()
    removed_episode, kept_episode = (
        EpisodicNode(
            name=name,
            group_id=group_id,
            labels=[],
            created_at=now,
            source=EpisodeType.message,
            source_description='conversation message',
            content=name,
            valid_at=now,
        )
        for name in ('removed', 'kept')
    )
    alice, bob, charlie = (
        EntityNode(name=name, group_id=group_id, labels=[], created_at=now)
        for name in ('Alice', 'Bob', 'Charlie')
    )
    emptied, shared, unrelated = (
        CommunityNode(name=name, group_id=group_id, labels=[], created_at=now)
        for name in ('test_community_1', 'test_community_2', 'test_community_1')
    )
    for episode in (removed_episode, kept_episode):
        await graph_driver.episode_node_ops.save(graph_driver, episode)
    for entity in (alice, bob, charlie):
        await entity.generate_name_embedding(mock_embedder)
        await graph_driver.entity_node_ops.save(graph_driver, entity)
    for community in (emptied, shared, unrelated):
        await community.generate_name_embedding(mock_embedder)
        await graph_driver.community_node_ops.save(graph_driver, community)
    # Only the removed episode mentions Alice and Bob.
    for episode, entity in (
        (removed_episode, alice),
        (removed_episode, bob),
        (kept_episode, charlie),
    ):
        await graph_driver.episodic_edge_ops.save(
            graph_driver,
            EpisodicEdge(
                source_node_uuid=episode.uuid,
                target_node_uuid=entity.uuid,
                created_at=now,
                group_id=group_id,
            ),
        )
    # The unrelated community has no members, like one that build_communities is saving.
    for community, entity in ((emptied, alice), (shared, bob), (shared, charlie)):
        await graph_driver.community_edge_ops.save(
            graph_driver,
            CommunityEdge(
                source_node_uuid=community.uuid,
                target_node_uuid=entity.uuid,
                created_at=now,
                group_id=group_id,
            ),
        )

    await graphiti.remove_episode(removed_episode.uuid, group_id=group_id)

    communities = await graph_driver.community_node_ops.get_by_uuids(
        graph_driver, [emptied.uuid, shared.uuid, unrelated.uuid], group_id
    )
    assert {community.uuid for community in communities} == {shared.uuid, unrelated.uuid}


@pytest.mark.asyncio
async def test_edge_fulltext_search(
    graph_driver, mock_embedder, mock_llm_client, mock_cross_encoder_client
):
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)

    now = datetime.now()
    created_at = now
    expired_at = now + timedelta(days=6)
    valid_at = now + timedelta(days=2)
    invalid_at = now + timedelta(days=4)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        name='RELATES_TO',
        fact='test_entity_1 relates to test_entity_2',
        created_at=created_at,
        valid_at=valid_at,
        invalid_at=invalid_at,
        expired_at=expired_at,
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_1)

    # Search for entity edges
    search_filters = SearchFilters(
        node_labels=['Entity'],
        edge_types=['RELATES_TO'],
        created_at=[
            [DateFilter(date=created_at, comparison_operator=ComparisonOperator.equals)],
        ],
        expired_at=[
            [DateFilter(date=now, comparison_operator=ComparisonOperator.not_equals)],
        ],
        valid_at=[
            [
                DateFilter(
                    date=now + timedelta(days=1),
                    comparison_operator=ComparisonOperator.greater_than_equal,
                )
            ],
            [
                DateFilter(
                    date=now + timedelta(days=3),
                    comparison_operator=ComparisonOperator.less_than_equal,
                )
            ],
        ],
        invalid_at=[
            [
                DateFilter(
                    date=now + timedelta(days=3),
                    comparison_operator=ComparisonOperator.greater_than,
                )
            ],
            [
                DateFilter(
                    date=now + timedelta(days=5), comparison_operator=ComparisonOperator.less_than
                )
            ],
        ],
    )
    edges = await edge_fulltext_search(
        graph_driver, 'test_entity_1 relates to test_entity_2', search_filters, group_ids=[group_id]
    )
    assert len(edges) == 1
    assert edges[0].name == entity_edge_1.name


@pytest.mark.asyncio
async def test_edge_similarity_search(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as tests fail on Falkordb')

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)

    now = datetime.now()
    created_at = now
    expired_at = now + timedelta(days=6)
    valid_at = now + timedelta(days=2)
    invalid_at = now + timedelta(days=4)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        name='RELATES_TO',
        fact='test_entity_1 relates to test_entity_2',
        created_at=created_at,
        valid_at=valid_at,
        invalid_at=invalid_at,
        expired_at=expired_at,
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_1)

    edges = await edge_similarity_search(
        graph_driver,
        entity_edge_1.fact_embedding,
        SearchFilters(
            edge_source_node_uuids=[entity_node_1.uuid],
            edge_target_node_uuids=[entity_node_2.uuid],
        ),
        group_ids=[group_id],
    )
    assert len(edges) == 1
    assert edges[0].name == entity_edge_1.name


@pytest.mark.asyncio
async def test_edge_bfs_search(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as tests fail on Falkordb')

    # Create episodic nodes
    episodic_node_1 = EpisodicNode(
        name='test_episodic_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
        source=EpisodeType.message,
        source_description='test_source_description',
        content='test_content',
        valid_at=datetime.now(),
    )

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)
    entity_node_3 = EntityNode(
        name='test_entity_3',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_3.generate_name_embedding(mock_embedder)

    now = datetime.now()
    created_at = now
    expired_at = now + timedelta(days=6)
    valid_at = now + timedelta(days=2)
    invalid_at = now + timedelta(days=4)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        name='RELATES_TO',
        fact='test_entity_1 relates to test_entity_2',
        created_at=created_at,
        valid_at=valid_at,
        invalid_at=invalid_at,
        expired_at=expired_at,
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)
    entity_edge_2 = EntityEdge(
        source_node_uuid=entity_node_2.uuid,
        target_node_uuid=entity_node_3.uuid,
        name='RELATES_TO',
        fact='test_entity_2 relates to test_entity_3',
        created_at=created_at,
        valid_at=valid_at,
        invalid_at=invalid_at,
        expired_at=expired_at,
        group_id=group_id,
    )
    await entity_edge_2.generate_embedding(mock_embedder)

    # Create episodic to entity edges
    episodic_edge_1 = EpisodicEdge(
        source_node_uuid=episodic_node_1.uuid,
        target_node_uuid=entity_node_1.uuid,
        created_at=datetime.now(),
        group_id=group_id,
    )

    # Save the graph
    await graph_driver.episode_node_ops.save(graph_driver, episodic_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_3)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_1)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_2)
    await graph_driver.episodic_edge_ops.save(graph_driver, episodic_edge_1)

    # Search for entity edges
    search_filters = SearchFilters(
        node_labels=['Entity'],
        edge_types=['RELATES_TO'],
        created_at=[
            [DateFilter(date=created_at, comparison_operator=ComparisonOperator.equals)],
        ],
        expired_at=[
            [DateFilter(date=now, comparison_operator=ComparisonOperator.not_equals)],
        ],
        valid_at=[
            [
                DateFilter(
                    date=now + timedelta(days=1),
                    comparison_operator=ComparisonOperator.greater_than_equal,
                )
            ],
            [
                DateFilter(
                    date=now + timedelta(days=3),
                    comparison_operator=ComparisonOperator.less_than_equal,
                )
            ],
        ],
        invalid_at=[
            [
                DateFilter(
                    date=now + timedelta(days=3),
                    comparison_operator=ComparisonOperator.greater_than,
                )
            ],
            [
                DateFilter(
                    date=now + timedelta(days=5), comparison_operator=ComparisonOperator.less_than
                )
            ],
        ],
    )

    # Test bfs from episodic node

    edges = await edge_bfs_search(
        graph_driver,
        [episodic_node_1.uuid],
        1,
        search_filters,
        group_ids=[group_id],
    )
    assert len(edges) == 0

    edges = await edge_bfs_search(
        graph_driver,
        [episodic_node_1.uuid],
        2,
        search_filters,
        group_ids=[group_id],
    )
    edges_deduplicated = set({edge.uuid: edge.fact for edge in edges}.values())
    assert len(edges_deduplicated) == 1
    assert edges_deduplicated == {'test_entity_1 relates to test_entity_2'}

    edges = await edge_bfs_search(
        graph_driver,
        [episodic_node_1.uuid],
        3,
        search_filters,
        group_ids=[group_id],
    )
    edges_deduplicated = set({edge.uuid: edge.fact for edge in edges}.values())
    assert len(edges_deduplicated) == 2
    assert edges_deduplicated == {
        'test_entity_1 relates to test_entity_2',
        'test_entity_2 relates to test_entity_3',
    }

    # Test bfs from entity node

    edges = await edge_bfs_search(
        graph_driver,
        [entity_node_1.uuid],
        1,
        search_filters,
        group_ids=[group_id],
    )
    edges_deduplicated = set({edge.uuid: edge.fact for edge in edges}.values())
    assert len(edges_deduplicated) == 1
    assert edges_deduplicated == {'test_entity_1 relates to test_entity_2'}

    edges = await edge_bfs_search(
        graph_driver,
        [entity_node_1.uuid],
        2,
        search_filters,
        group_ids=[group_id],
    )
    edges_deduplicated = set({edge.uuid: edge.fact for edge in edges}.values())
    assert len(edges_deduplicated) == 2
    assert edges_deduplicated == {
        'test_entity_1 relates to test_entity_2',
        'test_entity_2 relates to test_entity_3',
    }


@pytest.mark.asyncio
async def test_node_fulltext_search(
    graph_driver, mock_embedder, mock_llm_client, mock_cross_encoder_client
):
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        summary='Summary about Alice',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        summary='Summary about Bob',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)

    # Search for entity edges
    search_filters = SearchFilters(node_labels=['Entity'])
    nodes = await node_fulltext_search(
        graph_driver,
        'Alice',
        search_filters,
        group_ids=[group_id],
    )
    assert len(nodes) == 1
    assert nodes[0].name == entity_node_1.name


@pytest.mark.asyncio
async def test_node_similarity_search(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as tests fail on Falkordb')

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_alice',
        summary='Summary about Alice',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_bob',
        summary='Summary about Bob',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)

    # Search for entity edges
    search_filters = SearchFilters(node_labels=['Entity'])
    nodes = await node_similarity_search(
        graph_driver,
        entity_node_1.name_embedding,
        search_filters,
        group_ids=[group_id],
        min_score=0.9,
    )
    assert len(nodes) == 1
    assert nodes[0].name == entity_node_1.name


@pytest.mark.asyncio
async def test_node_bfs_search_returns_each_node_once(graph_driver):
    driver = graph_driver
    if driver.provider == GraphProvider.FALKORDB:
        driver = driver.clone(database=group_id)

    now = datetime.now()
    nodes = [
        EntityNode(name=name, group_id=group_id, created_at=now)
        for name in ('first', 'second', 'third', 'hub', 'leaf')
    ]
    for node in nodes:
        node.name_embedding = [1.0] * 1024
        await driver.entity_node_ops.save(driver, node)

    first, second, third, hub, leaf = nodes
    for source, target in [(first, hub), (second, hub), (third, leaf)]:
        edge = EntityEdge(
            source_node_uuid=source.uuid,
            target_node_uuid=target.uuid,
            name='RELATES_TO',
            fact=f'{source.name} relates to {target.name}',
            group_id=group_id,
            created_at=now,
        )
        edge.fact_embedding = [1.0] * 1024
        await driver.entity_edge_ops.save(driver, edge)

    origins = [first.uuid, second.uuid, third.uuid]
    for limit in (2, 3):
        found = await node_bfs_search(
            driver, origins, SearchFilters(), 1, group_ids=[group_id], limit=limit
        )
        assert sorted(node.uuid for node in found) == sorted([hub.uuid, leaf.uuid])


@pytest.mark.asyncio
async def test_node_bfs_search(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as tests fail on Falkordb')

    # Create episodic nodes
    episodic_node_1 = EpisodicNode(
        name='test_episodic_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
        source=EpisodeType.message,
        source_description='test_source_description',
        content='test_content',
        valid_at=datetime.now(),
    )

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)
    entity_node_3 = EntityNode(
        name='test_entity_3',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_3.generate_name_embedding(mock_embedder)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        name='RELATES_TO',
        fact='test_entity_1 relates to test_entity_2',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)
    entity_edge_2 = EntityEdge(
        source_node_uuid=entity_node_2.uuid,
        target_node_uuid=entity_node_3.uuid,
        name='RELATES_TO',
        fact='test_entity_2 relates to test_entity_3',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_edge_2.generate_embedding(mock_embedder)

    # Create episodic to entity edges
    episodic_edge_1 = EpisodicEdge(
        source_node_uuid=episodic_node_1.uuid,
        target_node_uuid=entity_node_1.uuid,
        created_at=datetime.now(),
        group_id=group_id,
    )

    # Save the graph
    await graph_driver.episode_node_ops.save(graph_driver, episodic_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_3)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_1)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_2)
    await graph_driver.episodic_edge_ops.save(graph_driver, episodic_edge_1)

    # Search for entity nodes
    search_filters = SearchFilters(
        node_labels=['Entity'],
    )

    # Test bfs from episodic node

    nodes = await node_bfs_search(
        graph_driver,
        [episodic_node_1.uuid],
        search_filters,
        1,
        group_ids=[group_id],
    )
    nodes_deduplicated = set({node.uuid: node.name for node in nodes}.values())
    assert len(nodes_deduplicated) == 1
    assert nodes_deduplicated == {'test_entity_1'}

    nodes = await node_bfs_search(
        graph_driver,
        [episodic_node_1.uuid],
        search_filters,
        2,
        group_ids=[group_id],
    )
    nodes_deduplicated = set({node.uuid: node.name for node in nodes}.values())
    assert len(nodes_deduplicated) == 2
    assert nodes_deduplicated == {'test_entity_1', 'test_entity_2'}

    # Test bfs from entity node

    nodes = await node_bfs_search(
        graph_driver,
        [entity_node_1.uuid],
        search_filters,
        1,
        group_ids=[group_id],
    )
    nodes_deduplicated = set({node.uuid: node.name for node in nodes}.values())
    assert len(nodes_deduplicated) == 1
    assert nodes_deduplicated == {'test_entity_2'}


@pytest.mark.asyncio
async def test_episode_fulltext_search(
    graph_driver, mock_embedder, mock_llm_client, mock_cross_encoder_client
):
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    # Create episodic nodes
    episodic_node_1 = EpisodicNode(
        name='test_episodic_1',
        content='test_content',
        created_at=datetime.now(),
        valid_at=datetime.now(),
        group_id=group_id,
        source=EpisodeType.message,
        source_description='Description about Alice',
    )
    episodic_node_2 = EpisodicNode(
        name='test_episodic_2',
        content='test_content_2',
        created_at=datetime.now(),
        valid_at=datetime.now(),
        group_id=group_id,
        source=EpisodeType.message,
        source_description='Description about Bob',
    )

    # Save the graph
    await graph_driver.episode_node_ops.save(graph_driver, episodic_node_1)
    await graph_driver.episode_node_ops.save(graph_driver, episodic_node_2)

    # Search for episodic nodes
    nodes = await episode_fulltext_search(
        graph_driver,
        'Alice',
        group_ids=[group_id],
    )
    assert len(nodes) == 1
    assert nodes[0].name == episodic_node_1.name


@pytest.mark.asyncio
async def test_community_fulltext_search(
    graph_driver, mock_embedder, mock_llm_client, mock_cross_encoder_client
):
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    # Create community nodes
    community_node_1 = CommunityNode(
        name='Alice',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await community_node_1.generate_name_embedding(mock_embedder)
    community_node_2 = CommunityNode(
        name='Bob',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await community_node_2.generate_name_embedding(mock_embedder)

    # Save the graph
    await graph_driver.community_node_ops.save(graph_driver, community_node_1)
    await graph_driver.community_node_ops.save(graph_driver, community_node_2)

    # Search for community nodes
    nodes = await community_fulltext_search(
        graph_driver,
        'Alice',
        group_ids=[group_id],
    )
    assert len(nodes) == 1
    assert nodes[0].name == community_node_1.name


@pytest.mark.asyncio
async def test_community_similarity_search(
    graph_driver, mock_embedder, mock_llm_client, mock_cross_encoder_client
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as tests fail on Falkordb')

    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )
    await graphiti.build_indices_and_constraints()

    # Create community nodes
    community_node_1 = CommunityNode(
        name='Alice',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await community_node_1.generate_name_embedding(mock_embedder)
    community_node_2 = CommunityNode(
        name='Bob',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await community_node_2.generate_name_embedding(mock_embedder)

    # Save the graph
    await graph_driver.community_node_ops.save(graph_driver, community_node_1)
    await graph_driver.community_node_ops.save(graph_driver, community_node_2)

    # Search for community nodes
    nodes = await community_similarity_search(
        graph_driver,
        community_node_1.name_embedding,
        group_ids=[group_id],
        min_score=0.9,
    )
    assert len(nodes) == 1
    assert nodes[0].name == community_node_1.name


@pytest.mark.asyncio
@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_node_distance_reranker(graph_driver, mock_embedder):
    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)
    entity_node_3 = EntityNode(
        name='test_entity_3',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_3.generate_name_embedding(mock_embedder)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        name='RELATES_TO',
        fact='test_entity_1 relates to test_entity_2',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_3)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_1)

    # Test reranker
    reranked_uuids, reranked_scores = await node_distance_reranker(
        graph_driver,
        [entity_node_3.uuid, entity_node_2.uuid],
        entity_node_1.uuid,
    )
    uuid_to_name = {
        entity_node_1.uuid: entity_node_1.name,
        entity_node_2.uuid: entity_node_2.name,
        entity_node_3.uuid: entity_node_3.name,
    }
    names = [uuid_to_name[uuid] for uuid in reranked_uuids]
    assert names == [entity_node_2.name, entity_node_3.name]
    assert np.allclose(reranked_scores, [1.0, 0.0])


@pytest.mark.asyncio
async def test_episode_mentions_reranker(graph_driver, mock_embedder):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as tests fail on Falkordb')

    # Create episodic nodes
    episodic_node_1 = EpisodicNode(
        name='test_episodic_1',
        content='test_content',
        created_at=datetime.now(),
        valid_at=datetime.now(),
        group_id=group_id,
        source=EpisodeType.message,
        source_description='Description about Alice',
    )

    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)

    # Create entity edges
    episodic_edge_1 = EpisodicEdge(
        source_node_uuid=episodic_node_1.uuid,
        target_node_uuid=entity_node_1.uuid,
        created_at=datetime.now(),
        group_id=group_id,
    )

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.episode_node_ops.save(graph_driver, episodic_node_1)
    await graph_driver.episodic_edge_ops.save(graph_driver, episodic_edge_1)

    # Test reranker
    reranked_uuids, reranked_scores = await episode_mentions_reranker(
        graph_driver,
        [[entity_node_1.uuid, entity_node_2.uuid]],
    )
    uuid_to_name = {entity_node_1.uuid: entity_node_1.name, entity_node_2.uuid: entity_node_2.name}
    names = [uuid_to_name[uuid] for uuid in reranked_uuids]
    assert names == [entity_node_1.name, entity_node_2.name]
    assert np.allclose(reranked_scores, [1.0, 0.0])


@pytest.mark.asyncio
async def test_get_embeddings_for_edges(graph_driver, mock_embedder):
    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)
    entity_node_2 = EntityNode(
        name='test_entity_2',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_2.generate_name_embedding(mock_embedder)

    # Create entity edges
    entity_edge_1 = EntityEdge(
        source_node_uuid=entity_node_1.uuid,
        target_node_uuid=entity_node_2.uuid,
        name='RELATES_TO',
        fact='test_entity_1 relates to test_entity_2',
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_edge_1.generate_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_2)
    await graph_driver.entity_edge_ops.save(graph_driver, entity_edge_1)

    # Get embeddings for edges
    embeddings = await get_embeddings_for_edges(graph_driver, [entity_edge_1])
    assert len(embeddings) == 1
    assert entity_edge_1.uuid in embeddings
    assert np.allclose(embeddings[entity_edge_1.uuid], entity_edge_1.fact_embedding)


@pytest.mark.asyncio
async def test_get_embeddings_for_nodes(graph_driver, mock_embedder):
    # Create entity nodes
    entity_node_1 = EntityNode(
        name='test_entity_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await entity_node_1.generate_name_embedding(mock_embedder)

    # Save the graph
    await graph_driver.entity_node_ops.save(graph_driver, entity_node_1)

    # Get embeddings for edges
    embeddings = await get_embeddings_for_nodes(graph_driver, [entity_node_1])
    assert len(embeddings) == 1
    assert entity_node_1.uuid in embeddings
    assert np.allclose(embeddings[entity_node_1.uuid], entity_node_1.name_embedding)


@pytest.mark.asyncio
async def test_get_embeddings_for_communities(graph_driver, mock_embedder):
    # Create community nodes
    community_node_1 = CommunityNode(
        name='test_community_1',
        labels=[],
        created_at=datetime.now(),
        group_id=group_id,
    )
    await community_node_1.generate_name_embedding(mock_embedder)

    # Save the graph
    await graph_driver.community_node_ops.save(graph_driver, community_node_1)

    # Get embeddings for communities
    embeddings = await get_embeddings_for_communities(graph_driver, [community_node_1])
    assert len(embeddings) == 1
    assert community_node_1.uuid in embeddings
    assert np.allclose(embeddings[community_node_1.uuid], community_node_1.name_embedding)


@pytest.mark.asyncio
async def test_neptune_bfs_deduplicates_before_limit():
    driver = Mock(provider=GraphProvider.NEPTUNE)
    driver.execute_query = AsyncMock(return_value=([], None, None))
    await SearchOperations().node_bfs_search(
        driver, ['first', 'second'], SearchFilters(), 1, group_ids=[group_id], limit=2
    )
    query = driver.execute_query.await_args.args[0]
    assert query.index('WITH DISTINCT n') < query.index('LIMIT $limit')
