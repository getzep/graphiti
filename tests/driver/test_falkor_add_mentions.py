"""FalkorDB regression for the entity/mention write window."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.falkordb_driver import FalkorDriverSession
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.ingestion import ChangeSet
from graphiti_core.ingestion.phases import apply_change_set
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk
from tests.helpers_test import group_id


async def test_falkor_mentions_survive_concurrent_remove(graph_driver, mock_embedder):
    if graph_driver.provider != GraphProvider.FALKORDB:
        pytest.skip('FalkorDB-specific write ordering')
    driver = graph_driver.clone(database=group_id)
    now = datetime.now(UTC)
    old, new = [
        EpisodicNode(
            name=name,
            group_id=group_id,
            source=EpisodeType.text,
            source_description='test',
            content=name,
            valid_at=now,
        )
        for name in ('old', 'new')
    ]
    node = EntityNode(name='Payments', group_id=group_id, name_embedding=[0.1] * 384)

    def mention(episode):
        return EpisodicEdge(
            source_node_uuid=episode.uuid,
            target_node_uuid=node.uuid,
            group_id=group_id,
            created_at=now,
        )

    await add_nodes_and_edges_bulk(driver, [old], [mention(old)], [node], [], mock_embedder)
    reached, removed = asyncio.Event(), asyncio.Event()
    original = FalkorDriverSession._query

    async def held(session, cypher, params):
        result = await original(session, cypher, params)
        if 'MERGE (n:Entity' in cypher and not reached.is_set():
            reached.set()
            await asyncio.wait_for(removed.wait(), 30)
        return result

    async def remove():
        await asyncio.wait_for(reached.wait(), 30)
        try:
            await driver.entity_node_ops.delete_mentioned_only_by(
                driver, [node.uuid], old.uuid, group_id
            )
        finally:
            removed.set()

    with patch.object(FalkorDriverSession, '_query', held):
        await asyncio.gather(
            add_nodes_and_edges_bulk(driver, [new], [mention(new)], [node], [], mock_embedder),
            remove(),
        )
    rows, _, _ = await driver.execute_query(
        'MATCH (:Episodic {uuid: $episode})-[:MENTIONS]->(n:Entity {uuid: $node}) '
        'RETURN n.uuid AS uuid',
        episode=new.uuid,
        node=node.uuid,
    )
    assert len(rows) == 1


async def test_falkor_bulk_mentions_edge_cases(graph_driver, mock_embedder):
    if graph_driver.provider != GraphProvider.FALKORDB:
        pytest.skip('FalkorDB-specific write ordering')
    driver = graph_driver.clone(database=group_id)
    now = datetime.now(UTC)
    episodes = [
        EpisodicNode(
            name=name,
            group_id=group_id,
            source=EpisodeType.text,
            source_description='test',
            content=name,
            valid_at=now,
        )
        for name in ('first', 'second', 'missing')
    ]
    node = EntityNode(
        name='Shared', group_id=group_id, labels=['Person', 'Custom'], name_embedding=[0.1] * 384
    )
    orphan = EntityNode(name='Unmentioned', group_id=group_id, name_embedding=[0.1] * 384)
    outside = EntityNode(name='Outside', group_id=group_id, name_embedding=[0.1] * 384)
    mentions = [
        EpisodicEdge(
            source_node_uuid=ep.uuid, target_node_uuid=node.uuid, group_id=group_id, created_at=now
        )
        for ep in episodes
    ]
    await add_nodes_and_edges_bulk(
        driver, episodes[:1], mentions[:1], [node, outside], [], mock_embedder
    )
    outside_mention = EpisodicEdge(
        source_node_uuid=episodes[1].uuid,
        target_node_uuid=outside.uuid,
        group_id=group_id,
        created_at=now,
    )
    await add_nodes_and_edges_bulk(
        driver, episodes[1:2], [*mentions, outside_mention], [node, orphan], [], mock_embedder
    )
    rows, _, _ = await driver.execute_query(
        'MATCH (n:Entity {uuid: $uuid}) OPTIONAL MATCH (e:Episodic)-[m:MENTIONS]->(n) '
        'RETURN labels(n) AS labels, count(m) AS mentions',
        uuid=node.uuid,
    )
    assert {'Entity', 'Person', 'Custom'} <= set(rows[0]['labels'])
    assert rows[0]['mentions'] == 2
    rows, _, _ = await driver.execute_query(
        'MATCH (n:Entity {uuid: $uuid}) RETURN n.name AS name', uuid=orphan.uuid
    )
    assert rows[0]['name'] == 'Unmentioned'
    rows, _, _ = await driver.execute_query(
        'MATCH (:Episodic {uuid: $episode})-[:MENTIONS]->(n:Entity {uuid: $node}) '
        'RETURN n.uuid AS uuid',
        episode=episodes[1].uuid,
        node=outside.uuid,
    )
    assert len(rows) == 1


async def test_falkor_many_mentions_in_one_entity_query(graph_driver, mock_embedder):
    if graph_driver.provider != GraphProvider.FALKORDB:
        pytest.skip('FalkorDB-specific write ordering')
    driver = graph_driver.clone(database=group_id)
    now = datetime.now(UTC)
    node = EntityNode(name='Many', group_id=group_id, name_embedding=[0.1] * 384)
    ids = [str(uuid4()) for _ in range(5000)]
    await driver.execute_query(
        'UNWIND $ids AS id CREATE (:Episodic {uuid: id, group_id: $group_id})',
        ids=ids,
        group_id=group_id,
    )
    mentions = [
        EpisodicEdge(
            source_node_uuid=uuid, target_node_uuid=node.uuid, group_id=group_id, created_at=now
        )
        for uuid in ids
    ]
    calls = []
    original = FalkorDriverSession._query

    async def counted(session, cypher, params):
        if 'MERGE (n:Entity' in cypher:
            calls.append(len(params.get('mentions', [])))
        return await original(session, cypher, params)

    with patch.object(FalkorDriverSession, '_query', counted):
        await add_nodes_and_edges_bulk(driver, [], mentions, [node], [], mock_embedder)
    rows, _, _ = await driver.execute_query(
        'MATCH (:Episodic)-[e:MENTIONS]->(:Entity {uuid: $uuid}) RETURN count(e) AS count',
        uuid=node.uuid,
    )
    assert rows[0]['count'] == 5000
    assert calls == [5000]


async def test_concurrent_apply_does_not_recreate_deleted_stored_node(graph_driver, mock_embedder):
    if graph_driver.provider != GraphProvider.FALKORDB:
        pytest.skip('FalkorDB-specific write ordering')
    driver = graph_driver.clone(database=group_id)
    now = datetime.now(UTC)
    episode = EpisodicNode(
        name='new',
        group_id=group_id,
        source=EpisodeType.text,
        source_description='test',
        content='new',
        valid_at=now,
    )
    node = EntityNode(name='Deleted', group_id=group_id, name_embedding=[0.1] * 384)
    await add_nodes_and_edges_bulk(driver, [], [], [node], [], mock_embedder)
    await driver.execute_query('MATCH (n:Entity {uuid: $uuid}) DETACH DELETE n', uuid=node.uuid)
    mention = EpisodicEdge(
        source_node_uuid=episode.uuid, target_node_uuid=node.uuid, group_id=group_id, created_at=now
    )
    created = EntityNode(name='New', group_id=group_id, name_embedding=[0.1] * 384)
    edge = EntityEdge(
        source_node_uuid=node.uuid,
        target_node_uuid=created.uuid,
        group_id=group_id,
        name='RELATES',
        fact='test',
        episodes=[episode.uuid],
        created_at=now,
        fact_embedding=[0.1] * 384,
    )
    change = ChangeSet(
        group_id=group_id,
        unit_id='unit',
        seq=1,
        snapshot_seq=0,
        analysis_started_at=0,
        episodes=[episode],
        episodic_edges=[mention],
        create_nodes=[created],
        create_edges=[edge],
        node_uuids=[node.uuid, created.uuid],
    )
    clients = SimpleNamespace(driver=driver, embedder=mock_embedder)
    reader = SimpleNamespace(
        edges_by_uuids=AsyncMock(return_value=[]), episodes_by_uuids=AsyncMock(return_value=[])
    )
    await apply_change_set(clients, change, reader=reader, write_budget=lambda: 30)
    rows, _, _ = await driver.execute_query(
        'MATCH (n:Entity {uuid: $uuid}) RETURN n.uuid AS uuid', uuid=node.uuid
    )
    assert not rows
    rows, _, _ = await driver.execute_query(
        'MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() RETURN e.uuid AS uuid', uuid=edge.uuid
    )
    assert not rows
