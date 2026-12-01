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
from unittest.mock import Mock
from uuid import uuid4

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    SagaNode,
)
from tests.helpers_test import GraphProvider, get_node_count, group_id, group_id_2


def make_node(kind: str, node_group_id: str):
    now = datetime.now()
    name = f'{kind}-{uuid4()}'
    if kind == 'entity':
        return EntityNode(
            name=name,
            group_id=node_group_id,
            labels=['Person'],
            created_at=now,
            name_embedding=[0.1] * 384,
        )
    if kind == 'episode':
        return EpisodicNode(
            name=name,
            group_id=node_group_id,
            created_at=now,
            source=EpisodeType.message,
            source_description='test',
            content='test',
            valid_at=now,
        )
    if kind == 'community':
        return CommunityNode(
            name=name,
            group_id=node_group_id,
            created_at=now,
            name_embedding=[0.1] * 384,
        )
    return SagaNode(name=name, group_id=node_group_id, created_at=now)


def make_graphiti(graph_driver):
    return Graphiti(
        graph_driver=graph_driver,
        llm_client=Mock(spec=LLMClient),
        embedder=Mock(spec=EmbedderClient),
        cross_encoder=Mock(spec=CrossEncoderClient),
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ('kind', 'namespace_name', 'operations_name'),
    [
        ('entity', 'entity', 'entity_node_ops'),
        ('episode', 'episode', 'episode_node_ops'),
        ('community', 'community', 'community_node_ops'),
        ('saga', 'saga', 'saga_node_ops'),
    ],
)
@pytest.mark.parametrize('delete_method', ['delete_by_uuids', 'delete_by_group_id'])
@pytest.mark.parametrize('use_tx', [False, True])
async def test_node_namespace_batch_deletes(
    graph_driver, kind, namespace_name, operations_name, delete_method, use_tx
):
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)
    graphiti = make_graphiti(graph_driver)
    target = make_node(kind, group_id)
    other = make_node(kind, group_id_2)
    operations = getattr(graph_driver, operations_name)
    namespace = getattr(graphiti.nodes, namespace_name)

    if kind == 'saga':
        for node in (target, other):
            await graph_driver.execute_query(
                """
                CREATE (:Saga {uuid: $uuid, name: $name, group_id: $group_id})
                """,
                uuid=node.uuid,
                name=node.name,
                group_id=node.group_id,
            )
    else:
        await operations.save(graph_driver, target)
        await operations.save(graph_driver, other)

    delete = getattr(namespace, delete_method)
    args = (group_id,) if delete_method == 'delete_by_group_id' else ([target.uuid],)
    if use_tx:
        async with graph_driver.transaction() as tx:
            await delete(*args, tx=tx)
    else:
        await delete(*args)

    assert await get_node_count(graph_driver, [target.uuid]) == 0
    assert await get_node_count(graph_driver, [other.uuid]) == 1


@pytest.mark.integration
async def test_remove_episode_deletes_exclusive_node(graph_driver):
    graphiti = make_graphiti(graph_driver)
    now = datetime.now()
    episode = EpisodicNode(
        name='episode-to-remove',
        group_id=group_id,
        created_at=now,
        source=EpisodeType.message,
        source_description='test',
        content='test',
        valid_at=now,
    )
    entity = EntityNode(
        name='entity-to-remove',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        name_embedding=[0.1] * 384,
    )
    await graph_driver.episode_node_ops.save(graph_driver, episode)
    await graph_driver.entity_node_ops.save(graph_driver, entity)
    await graph_driver.execute_query(
        """
        MATCH (episode:Episodic {uuid: $episode_uuid})
        MATCH (entity:Entity {uuid: $entity_uuid})
        CREATE (episode)-[:MENTIONS]->(entity)
        """,
        episode_uuid=episode.uuid,
        entity_uuid=entity.uuid,
    )

    await graphiti.remove_episode(episode.uuid)

    assert await get_node_count(graph_driver, [episode.uuid, entity.uuid]) == 0
