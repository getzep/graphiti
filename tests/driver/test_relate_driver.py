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

"""Contract, unit, and embedded integration tests for RelateDriver."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from packaging.version import Version

relate = pytest.importorskip('relate')

from graphiti_core.driver.driver import GraphProvider  # noqa: E402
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
from graphiti_core.driver.relate import _session as vendored_session  # noqa: E402
from graphiti_core.driver.relate.translation import (  # noqa: E402
    RELATE_MAX_BFS_DEPTH,
    translate_relate_query,
)
from graphiti_core.driver.relate_driver import RelateDriver, RelateDriverSession  # noqa: E402
from graphiti_core.edges import (  # noqa: E402
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.embedder.client import EmbedderClient  # noqa: E402
from graphiti_core.errors import (  # noqa: E402
    EdgeNotFoundError,
    GroupIdValidationError,
    NodeNotFoundError,
)
from graphiti_core.models.nodes.node_db_queries import (  # noqa: E402
    get_entity_node_save_bulk_query,
    get_entity_node_update_bulk_query,
)
from graphiti_core.nodes import (  # noqa: E402
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    SagaNode,
)
from graphiti_core.search.search_filters import SearchFilters  # noqa: E402
from graphiti_core.search.search_utils import (  # noqa: E402
    edge_bfs_search as utils_edge_bfs_search,
)
from graphiti_core.search.search_utils import (  # noqa: E402
    edge_fulltext_search as utils_edge_fulltext_search,
)
from graphiti_core.search.search_utils import (  # noqa: E402
    node_bfs_search as utils_node_bfs_search,
)
from graphiti_core.search.search_utils import (  # noqa: E402
    node_fulltext_search as utils_node_fulltext_search,
)
from graphiti_core.utils.bulk_utils import add_nodes_and_edges_bulk  # noqa: E402

EXPECTED_SESSION_EXPORTS = {
    'Column',
    'CoreError',
    'LeaseOwnershipError',
    'Node',
    'Path',
    'QueryResult',
    'ReadOnlyStoreError',
    'Record',
    'Relationship',
    'RelateStore',
    'RelateTransaction',
    'ResultNormalizationError',
    'StoreClosedError',
    'StoreState',
    'Temporal',
    'TransactionOutcomeIndeterminateError',
    'TransactionState',
    'TransactionStateError',
    'UpdateStatistics',
    'Value',
    'Vector',
}


class _StubEmbedder(EmbedderClient):
    async def create(self, input_data):
        return [1.0, 0.0, 0.0]

    async def create_batch(self, input_data_list):
        return [[1.0, 0.0, 0.0] for _ in input_data_list]


@pytest.fixture
async def driver():
    instance = await RelateDriver.open(':memory:')
    try:
        yield instance
    finally:
        await instance.close()


# --- Vendored _session contract & sync tests --------------------------------


def test_vendored_session_exports_and_revision():
    assert vendored_session._SOURCE_REVISION == '5117e8d'
    assert set(vendored_session.__all__) == EXPECTED_SESSION_EXPORTS
    assert {name for name in vars(vendored_session) if not name.startswith('_')} == (
        EXPECTED_SESSION_EXPORTS
    )
    assert not hasattr(vendored_session, 'connect')
    assert not hasattr(vendored_session, 'Connection')
    assert not hasattr(vendored_session, 'Cursor')


# --- Provider & operations identity tests -----------------------------------


async def test_provider_identity_and_operations(driver: RelateDriver):
    assert GraphProvider.RELATE.value == 'relate'
    assert driver.provider == GraphProvider.RELATE
    assert driver.default_group_id == ''
    assert isinstance(driver.entity_node_ops, EntityNodeOperations)
    assert isinstance(driver.episode_node_ops, EpisodeNodeOperations)
    assert isinstance(driver.community_node_ops, CommunityNodeOperations)
    assert isinstance(driver.saga_node_ops, SagaNodeOperations)
    assert isinstance(driver.entity_edge_ops, EntityEdgeOperations)
    assert isinstance(driver.episodic_edge_ops, EpisodicEdgeOperations)
    assert isinstance(driver.community_edge_ops, CommunityEdgeOperations)
    assert isinstance(driver.has_episode_edge_ops, HasEpisodeEdgeOperations)
    assert isinstance(driver.next_episode_edge_ops, NextEpisodeEdgeOperations)
    assert isinstance(driver.search_ops, SearchOperations)
    assert isinstance(driver.graph_ops, GraphMaintenanceOperations)

    await driver.health_check()


async def test_entity_node_ops_uses_supplied_labels():
    driver = RelateDriver()
    execute_query = AsyncMock(return_value=([], None, None))

    with patch.object(driver, 'execute_query', execute_query):
        await driver.entity_node_ops.get_by_attribute_values(
            driver, 'g1', {'email': 'a@example.com'}, ['Person'], 10
        )

    assert execute_query.await_args is not None
    assert 'MATCH (n:Entity:Person)' in execute_query.await_args.args[0]


async def test_entity_node_ops_load_embeddings_uses_supplied_group_id():
    driver = RelateDriver()
    node = EntityNode(uuid='node-1', name='Alice', group_id='g1')
    execute_query = AsyncMock(return_value=([{'name_embedding': [1.0]}], None, None))

    with patch.object(driver, 'execute_query', execute_query):
        await driver.entity_node_ops.load_embeddings(driver, node, 'g2')

    assert execute_query.await_args is not None
    assert execute_query.await_args.kwargs['group_id'] == 'g2'


async def test_community_node_ops_load_embedding_uses_supplied_group_id():
    driver = RelateDriver()
    node = CommunityNode(uuid='community-1', name='Team', group_id='g1')
    execute_query = AsyncMock(return_value=([{'name_embedding': [1.0]}], None, None))

    with patch.object(driver, 'execute_query', execute_query):
        await driver.community_node_ops.load_name_embedding(driver, node, 'g2')

    assert execute_query.await_args is not None
    assert execute_query.await_args.kwargs['group_id'] == 'g2'


async def test_entity_edge_ops_load_embeddings_uses_supplied_group_id():
    driver = RelateDriver()
    edge = EntityEdge(
        uuid='edge-1',
        group_id='g1',
        source_node_uuid='node-1',
        target_node_uuid='node-2',
        name='KNOWS',
        fact='Alice knows Bob',
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    execute_query = AsyncMock(return_value=([{'fact_embedding': [1.0]}], None, None))

    with patch.object(driver, 'execute_query', execute_query):
        await driver.entity_edge_ops.load_embeddings(driver, edge, 'g2')

    assert execute_query.await_args is not None
    assert execute_query.await_args.kwargs['group_id'] == 'g2'


# --- Query translation unit tests -------------------------------------------


def test_translate_vector_procedures():
    entity_query = """
        MERGE (n:Entity {uuid: $entity_data.uuid})
        SET n:Entity
        SET n = $entity_data
        WITH n CALL db.create.setNodeVectorProperty(n, "name_embedding", $entity_data.name_embedding)
        RETURN n.uuid AS uuid
    """
    translated_entity = translate_relate_query(entity_query)
    assert 'setNodeVectorProperty' not in translated_entity
    assert 'SET n.name_embedding = $entity_data.name_embedding' in translated_entity

    bulk_entity = """
        UNWIND $nodes AS node
        MERGE (n:Entity {uuid: node.uuid})
        SET n:$(node.labels)
        SET n = node
        WITH n, node CALL db.create.setNodeVectorProperty(n, "name_embedding", node.name_embedding)
        RETURN n.uuid AS uuid
    """
    translated_bulk = translate_relate_query(bulk_entity)
    assert 'setNodeVectorProperty' not in translated_bulk
    assert 'SET n.name_embedding = node.name_embedding' in translated_bulk

    edge_query = """
        MERGE (source)-[e:RELATES_TO {uuid: $edge_data.uuid}]->(target)
        SET e = $edge_data
        WITH e CALL db.create.setRelationshipVectorProperty(e, "fact_embedding", $edge_data.fact_embedding)
        RETURN e.uuid AS uuid
    """
    translated_edge = translate_relate_query(edge_query)
    assert 'setRelationshipVectorProperty' not in translated_edge
    assert 'SET e.fact_embedding = $edge_data.fact_embedding' in translated_edge


def test_translate_fulltext_arity():
    nodes_query = (
        'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query, {limit: $limit})\n'
        'YIELD node AS n, score'
    )
    assert translate_relate_query(nodes_query) == (
        'CALL db.index.fulltext.queryNodes("node_name_and_summary", $query)\nYIELD node AS n, score'
    )

    rels_query = (
        'CALL db.index.fulltext.queryRelationships("edge_name_and_fact", $query, {limit: $limit})\n'
        'YIELD relationship AS rel, score'
    )
    assert translate_relate_query(rels_query) == (
        'CALL db.index.fulltext.queryRelationships("edge_name_and_fact", $query)\n'
        'YIELD relationship AS rel, score'
    )


def test_translate_call_in_transactions_delete():
    query = """
        MATCH (n:Entity {group_id: $group_id})
        CALL (n) {
            DETACH DELETE n
        } IN TRANSACTIONS OF $batch_size ROWS
    """
    translated = translate_relate_query(query)
    assert 'IN TRANSACTIONS' not in translated
    assert 'DETACH DELETE n' in translated


def test_translate_bfs_depth_cap():
    deep = 'MATCH (origin)-[:RELATES_TO|MENTIONS*1..501]->(n:Entity) RETURN n'
    translated = translate_relate_query(deep)
    assert f'*1..{RELATE_MAX_BFS_DEPTH}' in translated

    shallow = 'MATCH (origin)-[:RELATES_TO|MENTIONS*1..3]->(n:Entity) RETURN n'
    assert translate_relate_query(shallow) == shallow


# --- Embedded integration tests ---------------------------------------------


async def test_indices_build_and_delete(driver: RelateDriver):
    await driver.build_indices_and_constraints()

    records, _, _ = await driver.execute_query('SHOW INDEXES')
    user_indexes = {r['name'] for r in records if r.get('type') != 'LOOKUP'}
    assert 'entity_uuid' in user_indexes
    assert 'node_name_and_summary' in user_indexes
    assert 'edge_name_and_fact' in user_indexes
    assert 'episode_content' in user_indexes
    assert 'community_name' in user_indexes

    await driver.delete_all_indexes()
    after_records, _, _ = await driver.execute_query('SHOW INDEXES')
    remaining_user = {r['name'] for r in after_records if r.get('type') != 'LOOKUP'}
    assert remaining_user == set()

    # Rebuild with delete_existing=True succeeds cleanly.
    await driver.build_indices_and_constraints(delete_existing=True)
    rebuilt_records, _, _ = await driver.execute_query('SHOW INDEXES')
    assert any(r['name'] == 'entity_uuid' for r in rebuilt_records)


async def test_node_crud_and_attribute_lookup(driver: RelateDriver):
    await driver.build_indices_and_constraints()
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    entity = EntityNode(
        uuid='ent-1',
        name='Alice',
        group_id='grp-1',
        labels=['Entity', 'Person'],
        created_at=now,
        name_embedding=[1.0, 0.0, 0.0],
        summary='Alice summary',
        attributes={'role': 'engineer', 'level': 3},
    )
    await driver.entity_node_ops.save(driver, entity)

    fetched = await driver.entity_node_ops.get_by_uuid(driver, 'ent-1', 'grp-1')
    assert fetched.name == 'Alice'
    assert set(fetched.labels) == {'Entity', 'Person'}
    assert fetched.attributes == {'role': 'engineer', 'level': 3}
    await driver.entity_node_ops.load_embeddings(driver, fetched, 'grp-1')
    assert fetched.name_embedding == [1.0, 0.0, 0.0]

    by_attr = await driver.entity_node_ops.get_by_attribute_values(
        driver, 'grp-1', {'role': 'engineer'}, ['Person']
    )
    assert [n.uuid for n in by_attr] == ['ent-1']

    episode = EpisodicNode(
        uuid='ep-1',
        name='Episode 1',
        group_id='grp-1',
        created_at=now,
        source=EpisodeType.message,
        source_description='chat',
        content='Alice works with Bob',
        valid_at=now,
        entity_edges=['edge-1'],
    )
    await driver.episode_node_ops.save(driver, episode)
    got_ep = await driver.episode_node_ops.get_by_uuid(driver, 'ep-1', 'grp-1')
    assert got_ep.content == 'Alice works with Bob'
    assert got_ep.source == EpisodeType.message

    community = CommunityNode(
        uuid='comm-1',
        name='Engineering',
        group_id='grp-1',
        created_at=now,
        name_embedding=[0.0, 1.0, 0.0],
        summary='Engineering team',
    )
    await driver.community_node_ops.save(driver, community)
    got_comm = await driver.community_node_ops.get_by_uuid(driver, 'comm-1', 'grp-1')
    assert got_comm.name == 'Engineering'
    assert got_comm.name_embedding == [0.0, 1.0, 0.0]

    saga = SagaNode(
        uuid='saga-1',
        name='Main Saga',
        group_id='grp-1',
        created_at=now,
        summary='Saga summary',
        first_episode_uuid='ep-1',
        last_episode_uuid='ep-1',
        last_summarized_at=now,
        last_summarized_episode_valid_at=now,
    )
    await driver.saga_node_ops.save(driver, saga)
    got_saga = await driver.saga_node_ops.get_by_uuid(driver, 'saga-1', 'grp-1')
    assert got_saga.summary == 'Saga summary'
    assert got_saga.first_episode_uuid == 'ep-1'

    await driver.entity_node_ops.delete_by_uuids(driver, ['comm-1'], 'grp-1')
    await driver.episode_node_ops.delete_by_uuids(driver, ['comm-1'], 'grp-1')
    await driver.community_node_ops.delete_by_uuids(driver, ['comm-1'], 'grp-1')
    with pytest.raises(NodeNotFoundError):
        await driver.community_node_ops.get_by_uuid(driver, 'comm-1', 'grp-1')

    await driver.entity_node_ops.delete_by_group_id(driver, 'grp-1')
    await driver.episode_node_ops.delete_by_group_id(driver, 'grp-1')
    await driver.community_node_ops.delete_by_group_id(driver, 'grp-1')
    with pytest.raises(NodeNotFoundError):
        await driver.entity_node_ops.get_by_uuid(driver, 'ent-1', 'grp-1')


async def test_bulk_save_update_and_label_hygiene(driver: RelateDriver):
    now = datetime(2026, 1, 2, 8, 0, tzinfo=UTC)
    n1 = EntityNode(
        uuid='b-1',
        name='Alice',
        group_id='grp-bulk',
        labels=['Entity', 'Person'],
        created_at=now,
        name_embedding=[1.0, 0.0, 0.0],
        summary='v1',
    )
    n2 = EntityNode(
        uuid='b-2',
        name='Bob',
        group_id='grp-bulk',
        labels=['Entity', 'Person'],
        created_at=now,
        name_embedding=[0.0, 1.0, 0.0],
        summary='v1',
    )
    ep = EpisodicNode(
        uuid='ep-bulk',
        name='Bulk Ep',
        group_id='grp-bulk',
        created_at=now,
        source=EpisodeType.text,
        source_description='doc',
        content='Alice mentors Bob',
        valid_at=now,
    )
    ep_edge = EpisodicEdge(
        uuid='ee-bulk',
        group_id='grp-bulk',
        source_node_uuid='ep-bulk',
        target_node_uuid='b-1',
        created_at=now,
    )
    ent_edge = EntityEdge(
        uuid='re-bulk',
        group_id='grp-bulk',
        source_node_uuid='b-1',
        target_node_uuid='b-2',
        name='MENTORS',
        fact='Alice mentors Bob',
        created_at=now,
        reference_time=now,
        fact_embedding=[1.0, 0.0, 0.0],
        episodes=['ep-bulk'],
    )

    await add_nodes_and_edges_bulk(
        driver,
        episodic_nodes=[ep],
        episodic_edges=[ep_edge],
        entity_nodes=[n1, n2],
        entity_edges=[ent_edge],
        embedder=_StubEmbedder(),
    )

    rows, _, _ = await driver.execute_query(
        "MATCH (n:Entity {uuid: 'b-1'}) RETURN labels(n) AS labels, n.labels AS stray"
    )
    assert set(rows[0]['labels']) == {'Entity', 'Person'}
    assert rows[0]['stray'] is None

    # Bulk update modifies existing nodes without creating missing ones.
    payload = [
        {
            'uuid': 'b-1',
            'name': 'Alice Updated',
            'group_id': 'grp-bulk',
            'summary': 'v2',
            'created_at': now,
            'name_embedding': [1.0, 0.0, 0.0],
            'labels': ['Entity', 'Person'],
        },
        {
            'uuid': 'non-existent',
            'name': 'Ghost',
            'group_id': 'grp-bulk',
            'summary': 'never',
            'created_at': now,
            'name_embedding': [0.0, 0.0, 1.0],
            'labels': ['Entity'],
        },
    ]
    save_q = get_entity_node_save_bulk_query(GraphProvider.RELATE, payload)
    update_q = get_entity_node_update_bulk_query(GraphProvider.RELATE, payload)
    assert 'MERGE' in save_q
    assert 'MERGE' not in update_q

    await driver.execute_query(update_q, nodes=payload)
    updated = await driver.entity_node_ops.get_by_uuid(driver, 'b-1', 'grp-bulk')
    assert updated.name == 'Alice Updated'
    with pytest.raises(NodeNotFoundError):
        await driver.entity_node_ops.get_by_uuid(driver, 'non-existent', 'grp-bulk')


async def test_edge_crud_and_embeddings(driver: RelateDriver):
    now = datetime(2026, 1, 3, 12, 0, tzinfo=UTC)
    n1 = EntityNode(uuid='e-n1', name='A', group_id='g1', created_at=now)
    n2 = EntityNode(uuid='e-n2', name='B', group_id='g1', created_at=now)
    ep1 = EpisodicNode(
        uuid='e-ep1',
        name='Ep1',
        group_id='g1',
        created_at=now,
        source=EpisodeType.text,
        source_description='s',
        content='c1',
        valid_at=now,
    )
    ep2 = EpisodicNode(
        uuid='e-ep2',
        name='Ep2',
        group_id='g1',
        created_at=now + timedelta(minutes=1),
        source=EpisodeType.text,
        source_description='s',
        content='c2',
        valid_at=now + timedelta(minutes=1),
    )
    comm = CommunityNode(uuid='e-c1', name='C', group_id='g1', created_at=now)
    saga = SagaNode(uuid='e-s1', name='S', group_id='g1', created_at=now)

    await driver.entity_node_ops.save_bulk(driver, [n1, n2])
    await driver.episode_node_ops.save_bulk(driver, [ep1, ep2])
    await driver.community_node_ops.save(driver, comm)
    await driver.saga_node_ops.save(driver, saga)

    rel_edge = EntityEdge(
        uuid='rel-1',
        group_id='g1',
        source_node_uuid='e-n1',
        target_node_uuid='e-n2',
        name='KNOWS',
        fact='A knows B',
        created_at=now,
        reference_time=now,
        fact_embedding=[0.2, 0.8, 0.0],
        episodes=['e-ep1'],
    )
    await driver.entity_edge_ops.save(driver, rel_edge)
    got_rel = await driver.entity_edge_ops.get_by_uuid(driver, 'rel-1', 'g1')
    assert got_rel.fact == 'A knows B'
    assert got_rel.reference_time == now
    await driver.entity_edge_ops.load_embeddings(driver, got_rel, 'g1')
    assert got_rel.fact_embedding == pytest.approx([0.2, 0.8, 0.0])

    comm_edge = CommunityEdge(
        uuid='ce-1',
        group_id='g1',
        source_node_uuid='e-c1',
        target_node_uuid='e-n1',
        created_at=now,
    )
    await driver.community_edge_ops.save(driver, comm_edge)
    assert (await driver.community_edge_ops.get_by_uuid(driver, 'ce-1', 'g1')).uuid == 'ce-1'

    has_ep = HasEpisodeEdge(
        uuid='he-1',
        group_id='g1',
        source_node_uuid='e-s1',
        target_node_uuid='e-ep1',
        created_at=now,
    )
    await driver.has_episode_edge_ops.save(driver, has_ep)
    assert (await driver.has_episode_edge_ops.get_by_uuid(driver, 'he-1', 'g1')).uuid == 'he-1'

    next_ep = NextEpisodeEdge(
        uuid='ne-1',
        group_id='g1',
        source_node_uuid='e-ep1',
        target_node_uuid='e-ep2',
        created_at=now,
    )
    await driver.next_episode_edge_ops.save(driver, next_ep)
    assert (await driver.next_episode_edge_ops.get_by_uuid(driver, 'ne-1', 'g1')).uuid == 'ne-1'

    await driver.entity_edge_ops.delete(driver, rel_edge)
    with pytest.raises(EdgeNotFoundError):
        await driver.entity_edge_ops.get_by_uuid(driver, 'rel-1', 'g1')


async def test_node_bfs_search_returns_each_node_once(driver: RelateDriver):
    """Three origins reach `hub`, so the variable-length MATCH gives three rows for it."""
    now = datetime(2026, 1, 4, 12, 0, tzinfo=UTC)
    names = ['origin_1', 'origin_2', 'origin_3', 'origin_4', 'leaf', 'hub', 'other']
    nodes = {
        name: EntityNode(uuid=f'bfs-{name}', name=name, group_id='g-bfs', created_at=now)
        for name in names
    }
    await driver.entity_node_ops.save_bulk(driver, list(nodes.values()))
    for source, target in [
        ('origin_1', 'leaf'),
        ('origin_1', 'hub'),
        ('origin_2', 'hub'),
        ('origin_3', 'hub'),
        ('origin_4', 'other'),
    ]:
        await driver.entity_edge_ops.save(
            driver,
            EntityEdge(
                uuid=f'bfs-edge-{source}-{target}',
                source_node_uuid=nodes[source].uuid,
                target_node_uuid=nodes[target].uuid,
                name='RELATES_TO',
                fact=f'{source} relates to {target}',
                group_id='g-bfs',
                created_at=now,
                episodes=[],
            ),
        )

    origins = [nodes[name].uuid for name in ['origin_1', 'origin_2', 'origin_3', 'origin_4']]
    filters = SearchFilters()

    found = await driver.search_ops.node_bfs_search(
        driver, origins, filters, bfs_max_depth=1, group_ids=['g-bfs'], limit=3
    )
    found_via_utils = await utils_node_bfs_search(
        driver, origins, filters, 1, group_ids=['g-bfs'], limit=3
    )

    for result in (found, found_via_utils):
        names_found = [node.name for node in result]
        # With three rows for `hub`, the LIMIT would leave `other` out.
        assert len(names_found) == len(set(names_found))
        assert set(names_found) == {'leaf', 'hub', 'other'}


async def test_search_ops_and_bfs_depth_clamping(driver: RelateDriver):
    await driver.build_indices_and_constraints()
    now = datetime(2026, 1, 4, 12, 0, tzinfo=UTC)

    n1 = EntityNode(
        uuid='s-1',
        name='Alice',
        group_id='g-search',
        summary='Graph architect',
        created_at=now,
        name_embedding=[1.0, 0.0, 0.0],
    )
    n2 = EntityNode(
        uuid='s-2',
        name='Bob',
        group_id='g-search',
        summary='Rust engineer',
        created_at=now,
        name_embedding=[0.0, 1.0, 0.0],
    )
    ep = EpisodicNode(
        uuid='s-ep',
        name='EpSearch',
        group_id='g-search',
        created_at=now,
        source=EpisodeType.message,
        source_description='chat',
        content='Alice collaborated with Bob on Relate',
        valid_at=now,
    )
    comm = CommunityNode(
        uuid='s-comm',
        name='Database Team',
        group_id='g-search',
        created_at=now,
        name_embedding=[1.0, 0.0, 0.0],
        summary='Core DB builders',
    )
    await driver.entity_node_ops.save_bulk(driver, [n1, n2])
    await driver.episode_node_ops.save(driver, ep)
    await driver.community_node_ops.save(driver, comm)

    edge = EntityEdge(
        uuid='s-edge',
        group_id='g-search',
        source_node_uuid='s-1',
        target_node_uuid='s-2',
        name='COLLABORATES_WITH',
        fact='Alice collaborated with Bob',
        created_at=now,
        reference_time=now,
        fact_embedding=[1.0, 0.0, 0.0],
        episodes=['s-ep'],
    )
    ep_edge = EpisodicEdge(
        uuid='s-ep-edge',
        group_id='g-search',
        source_node_uuid='s-ep',
        target_node_uuid='s-1',
        created_at=now,
    )
    await driver.entity_edge_ops.save(driver, edge)
    await driver.episodic_edge_ops.save(driver, ep_edge)

    filters = SearchFilters()
    ft_nodes = await driver.search_ops.node_fulltext_search(
        driver, 'Alice', filters, group_ids=['g-search']
    )
    assert [n.uuid for n in ft_nodes] == ['s-1']

    ft_edges = await driver.search_ops.edge_fulltext_search(
        driver, 'collaborated', filters, group_ids=['g-search']
    )
    assert [e.uuid for e in ft_edges] == ['s-edge']

    ft_eps = await driver.search_ops.episode_fulltext_search(
        driver, 'Relate', group_ids=['g-search']
    )
    assert [e.uuid for e in ft_eps] == ['s-ep']

    ft_comms = await driver.search_ops.community_fulltext_search(
        driver, 'Database', group_ids=['g-search']
    )
    assert [c.uuid for c in ft_comms] == ['s-comm']

    sim_nodes = await driver.search_ops.node_similarity_search(
        driver, [1.0, 0.0, 0.0], filters, group_ids=['g-search'], min_score=0.5
    )
    assert [n.uuid for n in sim_nodes] == ['s-1']

    edge_filters = SearchFilters(
        edge_source_node_uuids=['s-1'],
        edge_target_node_uuids=['s-2'],
    )
    sim_edges = await driver.search_ops.edge_similarity_search(
        driver, [1.0, 0.0, 0.0], edge_filters, group_ids=['g-search'], min_score=0.5
    )
    assert [e.uuid for e in sim_edges] == ['s-edge']

    sim_comms = await driver.search_ops.community_similarity_search(
        driver, [1.0, 0.0, 0.0], group_ids=['g-search'], min_score=0.5
    )
    assert [c.uuid for c in sim_comms] == ['s-comm']

    # Deep BFS (> 500 hops) must clamp cleanly instead of raising TraversalDepthExceeded.
    bfs_nodes = await driver.search_ops.node_bfs_search(
        driver, ['s-1'], filters, bfs_max_depth=600, group_ids=['g-search']
    )
    assert [n.uuid for n in bfs_nodes] == ['s-2']

    bfs_edges = await driver.search_ops.edge_bfs_search(
        driver, ['s-1'], bfs_max_depth=600, search_filter=filters, group_ids=['g-search']
    )
    assert [e.uuid for e in bfs_edges] == ['s-edge']

    # Also verify generic search_utils paths with RelateDriver.
    assert [
        n.uuid
        for n in await utils_node_fulltext_search(driver, 'Alice', filters, group_ids=['g-search'])
    ] == ['s-1']
    assert [
        e.uuid
        for e in await utils_edge_fulltext_search(
            driver, 'collaborated', filters, group_ids=['g-search']
        )
    ] == ['s-edge']
    assert [
        n.uuid
        for n in await utils_node_bfs_search(driver, ['s-1'], filters, 600, group_ids=['g-search'])
    ] == ['s-2']
    assert [
        e.uuid
        for e in await utils_edge_bfs_search(driver, ['s-1'], 600, filters, group_ids=['g-search'])
    ] == ['s-edge']


@pytest.mark.parametrize(
    ('query', 'expected'),
    [
        ('GPT-4', {'GPT-4', 'GPT', '4'}),
        ('AT&T', {'AT&T', 'AT', 'T'}),
        ('foo:bar', {'foo:bar', 'foo', 'bar'}),
        ('OR', {'OR'}),
        ('AND', {'AND'}),
        ('NOT', {'NOT'}),
        ('NASA', {'NASA'}),
        ('["(CAFÉ* {Orchid?})"]', {'Café', 'Orchid'}),
        ('中文', {'中文'}),
        ('か\u3099', {'か\u3099'}),  # Decomposed が.
        ('snake_case', {'snake_case'}),
        ('_', {'_'}),
        ('___', {'___'}),
        # Relate 1.3.0 first recognizes enclosed Katakana in its analyzer.
        ('㋐', {'㋐'} if Version(version('relate-db')) >= Version('1.3.0') else set()),
    ],
)
async def test_fulltext_search_treats_query_as_plain_text(
    driver: RelateDriver,
    query: str,
    expected: set[str],
):
    await driver.build_indices_and_constraints()
    await driver.entity_node_ops.save_bulk(
        driver,
        [
            EntityNode(name=name, group_id='terms')
            for name in (
                'GPT-4',
                'GPT',
                '4',
                'AT&T',
                'AT',
                'T',
                'foo:bar',
                'foo',
                'bar',
                'OR',
                'AND',
                'NOT',
                'NASA',
                'A D',
                'Café',
                'Orchid',
                'Orchidarium',
                '中文',
                'か\u3099',
                'snake_case',
                'snake case',
                '_',
                '___',
                '㋐',
            )
        ],
    )

    results = await driver.search_ops.node_fulltext_search(driver, query, SearchFilters())

    assert {node.name for node in results} == expected


@pytest.mark.parametrize(
    ('query', 'matches_if_accepted'),
    [
        pytest.param('我想了解这些中文文献主要描述了哪些内容。' * 60, False, id='cjk'),
        pytest.param('fern ' + 'ア㋐' * 1024, True, id='katakana'),
    ],
)
@pytest.mark.parametrize('kind', ['node', 'edge', 'episode', 'community'])
async def test_fulltext_search_handles_large_unicode_query(
    driver: RelateDriver, kind: str, query: str, matches_if_accepted: bool
):
    await driver.build_indices_and_constraints()
    await driver.execute_query(
        """
        CREATE (:Entity {uuid: 'node', group_id: 'garden', name: 'fern',
                         summary: '', created_at: datetime()})
                 -[:RELATES_TO {uuid: 'edge', group_id: 'garden', fact: 'fern',
                                name: 'OBSERVES', episodes: [], created_at: datetime()}]->
               (:Entity {uuid: 'target', group_id: 'garden'}),
               (:Episodic {uuid: 'episode', group_id: 'garden', content: 'fern',
                           name: 'Notes', source: 'text', source_description: '', entity_edges: [],
                           created_at: datetime(), valid_at: datetime()}),
               (:Community {uuid: 'community', group_id: 'garden', name: 'fern',
                            summary: '', created_at: datetime()})
        """
    )

    ops = driver.search_ops
    filters = SearchFilters()
    search = {
        'node': partial(ops.node_fulltext_search, driver, search_filter=filters),
        'edge': partial(ops.edge_fulltext_search, driver, search_filter=filters),
        'episode': partial(ops.episode_fulltext_search, driver),
        'community': partial(ops.community_fulltext_search, driver),
    }[kind]

    # Both inputs fit Graphiti's whitespace limit, but Relate may reject them
    # depending on its analyzer. Relate 1.0.1 does not limit the clause count.
    uuids = [hit.uuid for hit in await search(query)]
    if matches_if_accepted and Version(version('relate-db')) == Version('1.0.1'):
        assert uuids == [kind]
    elif matches_if_accepted:
        assert uuids in ([], [kind])
    else:
        assert uuids == []
    # The very next query uses the same worker thread, connection and index.
    assert [hit.uuid for hit in await search('fern')] == [kind]


@pytest.mark.parametrize(
    'error',
    [
        pytest.param(
            relate.ProgrammingError('syntax error: parse error: more than 1024 clauses'),
            id='unrelated-programming-error',
        ),
        pytest.param(
            relate.ProgrammingError(
                "syntax error: Invalid fulltext query 'more than 1024 clauses': unsupported phrase"
            ),
            id='limit-text-in-query-not-reason',
        ),
        pytest.param(
            RuntimeError('syntax error: Invalid fulltext query: more than 1024 clauses'),
            id='unrelated-exception-type',
        ),
    ],
)
async def test_fulltext_search_reraises_unrelated_errors(driver: RelateDriver, error: Exception):
    with (
        patch.object(driver, 'execute_query', AsyncMock(side_effect=error)),
        pytest.raises(type(error)) as exc_info,
    ):
        await driver.search_ops.node_fulltext_search(driver, 'fern', SearchFilters())

    assert exc_info.value is error


@pytest.mark.parametrize(
    ('query', 'group_ids'),
    [('orchid', []), ('', None), (' \t\n ', None), (' \t"(?) [{*}] +-!&&||^~/:\\。 ', None)],
)
async def test_fulltext_search_does_not_query_an_index_when_no_hits_are_possible(
    driver: RelateDriver,
    query: str,
    group_ids: list[str] | None,
):
    # Deliberately leave the indexes unbuilt: there should be no procedure calls.
    ops = driver.search_ops
    filters = SearchFilters()
    assert await ops.node_fulltext_search(driver, query, filters, group_ids) == []
    assert await ops.edge_fulltext_search(driver, query, filters, group_ids) == []
    assert await ops.episode_fulltext_search(driver, query, group_ids) == []
    assert await ops.community_fulltext_search(driver, query, group_ids) == []


@pytest.mark.parametrize(
    ('query', 'group_ids', 'expected'),
    [
        ('orchid', None, {'a', 'outside', 'default'}),
        ('orchid cactus', None, {'a', 'b', 'outside', 'default'}),
        ('orchid AND (cactus)', ['garden-a', 'garden-b'], {'a', 'b'}),
        pytest.param(
            'orchid ' + ' '.join(f'10.0.0.{i}' for i in range(32)),
            ['garden-a'],
            {'a'},
            id='punctuation-heavy-query',
        ),
        ('orchid', [''], {'default'}),
    ],
)
async def test_fulltext_search_scopes_keyword_matches(
    driver: RelateDriver,
    query: str,
    group_ids: list[str] | None,
    expected: set[str],
):
    await driver.build_indices_and_constraints()
    await driver.entity_node_ops.save_bulk(
        driver,
        [
            EntityNode(uuid=uuid, name=name, group_id=group_id)
            for uuid, name, group_id in [
                ('a', 'Orchid', 'garden-a'),
                ('b', 'Cactus', 'garden-b'),
                ('outside', 'Orchid orchid cactus', 'garden-a-extra'),
                ('unmatched', 'Fern', 'garden-b'),
                ('default', 'Orchid', ''),
            ]
        ],
    )

    results = await driver.search_ops.node_fulltext_search(
        driver, query, SearchFilters(), group_ids=group_ids
    )

    assert {node.uuid for node in results} == expected


@pytest.mark.parametrize('kind', ['node', 'edge'])
async def test_fulltext_search_filters_before_applying_limit(driver: RelateDriver, kind: str):
    await driver.build_indices_and_constraints()
    # Shorter texts score higher for the same single occurrence of "orchid".
    # Put more than 50 distractors ahead of both in-scope hits to catch over-fetch caps.
    hits = [
        {'uuid': f'distractor-{i}', 'text': 'orchid', 'group_id': 'outside'} for i in range(51)
    ] + [
        {'uuid': 'second', 'text': 'orchid fern moss', 'group_id': 'garden2'},
        {'uuid': 'best', 'text': 'orchid fern', 'group_id': 'garden1'},
    ]
    await driver.execute_query(
        """
        UNWIND $hits AS hit
        CREATE (:Entity {uuid: hit.uuid, group_id: hit.group_id, name: hit.text,
                         summary: '', created_at: datetime()})
                 -[:RELATES_TO {uuid: hit.uuid, group_id: hit.group_id, fact: hit.text,
                                name: 'OBSERVES', episodes: [], created_at: datetime()}]->
               (:Entity {uuid: hit.uuid + '-target', group_id: hit.group_id})
        """,
        hits=hits,
    )

    ops = driver.search_ops
    search = ops.node_fulltext_search if kind == 'node' else ops.edge_fulltext_search
    filters = SearchFilters()
    for limit, expected in [(1, ['best']), (2, ['best', 'second'])]:
        results = await search(
            driver, 'orchid', filters, group_ids=['garden2', 'garden1'], limit=limit
        )
        assert [hit.uuid for hit in results] == expected

    # Verify the fixture really puts both in-scope hits behind all distractors.
    unfiltered = await search(driver, 'orchid', filters, limit=len(hits))
    assert len(unfiltered) == len(hits)
    assert [hit.uuid for hit in unfiltered[-2:]] == ['best', 'second']


async def test_fulltext_search_rejects_invalid_group_ids(driver: RelateDriver):
    with pytest.raises(GroupIdValidationError):
        await driver.search_ops.node_fulltext_search(
            driver, 'orchid', SearchFilters(), group_ids=['garden-a', 'bad"group']
        )


@pytest.mark.parametrize('kind', ['episode', 'edge'])
async def test_fulltext_search_filters_the_index_hit_not_another_record_with_its_uuid(
    driver: RelateDriver,
    kind: str,
):
    await driver.build_indices_and_constraints()
    await driver.execute_query(
        """
        UNWIND [{group_id: 'a', text: 'orchid'}, {group_id: 'b', text: 'fern'}] AS item
        CREATE (:Episodic {uuid: 'episode', group_id: item.group_id, content: item.text,
                           name: 'Notes', source: 'text', source_description: '', entity_edges: [],
                           created_at: datetime(), valid_at: datetime()}),
               (:Entity {uuid: 'source', group_id: item.group_id})
                 -[:RELATES_TO {uuid: 'edge', group_id: item.group_id, fact: item.text,
                                name: 'OBSERVES', episodes: [], created_at: datetime()}]->
               (:Entity {uuid: 'target', group_id: item.group_id})
        """
    )

    if kind == 'episode':
        assert await driver.search_ops.episode_fulltext_search(driver, 'orchid', ['b']) == []
    else:
        assert (
            await driver.search_ops.edge_fulltext_search(driver, 'orchid', SearchFilters(), ['b'])
            == []
        )


async def test_uuid_result_is_a_string(driver: RelateDriver):
    rows, _, _ = await driver.execute_query('RETURN uuid() AS id')

    value = rows[0]['id']
    assert isinstance(value, str)
    assert str(UUID(value)) == value


async def test_uuid_properties_and_nested_results_are_strings(driver: RelateDriver):
    await driver.execute_query(
        'CREATE (:Source {token: uuid()})-[:EDGE {token: uuid()}]->(:Target)'
    )
    rows, _, _ = await driver.execute_query(
        'MATCH (n:Source)-[r:EDGE]->(:Target) RETURN n, r, {tokens: [n.token, r.token]} AS nested'
    )

    (row,) = rows
    node_token = row['n']['properties']['token']
    edge_token = row['r']['properties']['token']
    for value in (node_token, edge_token):
        assert isinstance(value, str)
        assert str(UUID(value)) == value
    assert row['nested'] == {'tokens': [node_token, edge_token]}


async def test_transactions_sessions_and_file_persistence(tmp_path: Path):
    db_path = tmp_path / 'graphiti_relate_store'
    driver = await RelateDriver.open(db_path)
    try:
        # Commit via driver.transaction()
        async with driver.transaction() as tx:
            await tx.run("CREATE (:Entity {uuid: 'tx-ok', group_id: 'g1', name: 'Committed'})")

        # Rollback on exception via driver.transaction()
        with pytest.raises(RuntimeError, match='boom'):
            async with driver.transaction() as tx:
                await tx.run(
                    "CREATE (:Entity {uuid: 'tx-fail', group_id: 'g1', name: 'RolledBack'})"
                )
                raise RuntimeError('boom')

        # Commit and rollback via session.execute_write()
        async def write_ok(session: RelateDriverSession):
            await session.run(
                "CREATE (:Entity {uuid: 'sess-ok', group_id: 'g1', name: $name})",
                name='SessionOk',
            )

        async def write_fail(session: RelateDriverSession):
            await session.run(
                "CREATE (:Entity {uuid: 'sess-fail', group_id: 'g1', name: 'SessionFail'})"
            )
            raise ValueError('abort')

        async with driver.session() as session:
            assert isinstance(session, RelateDriverSession)
            await session.execute_write(write_ok)
            with pytest.raises(ValueError, match='abort'):
                await session.execute_write(write_fail)
    finally:
        await driver.close()

    # Reopen from disk and confirm only committed nodes survived.
    reopened = await RelateDriver.open(db_path)
    try:
        rows, _, _ = await reopened.execute_query(
            'MATCH (n:Entity) RETURN n.uuid AS uuid ORDER BY n.uuid'
        )
        assert [r['uuid'] for r in rows] == ['sess-ok', 'tx-ok']
    finally:
        await reopened.close()


async def test_error_logging_does_not_leak_parameters(driver: RelateDriver, caplog):
    secret = 'super-secret-token-value'
    with (
        caplog.at_level(logging.ERROR, logger='graphiti_core.driver.relate_driver'),
        pytest.raises(relate.RelateError),
    ):
        await driver.execute_query('THIS IS NOT VALID CYPHER', api_token=secret)

    assert 'ProgrammingError' in caplog.text
    assert 'parameter count: 1' in caplog.text
    assert secret not in caplog.text
    assert 'api_token' not in caplog.text


async def test_session_run_dispatches_to_active_tx_or_driver():
    mock_driver = AsyncMock(spec=RelateDriver)
    mock_driver.execute_query = AsyncMock(return_value=([], [], None))
    session = RelateDriverSession(mock_driver)

    await session.run('RETURN 1', a=1)
    mock_driver.execute_query.assert_awaited_once_with('RETURN 1', a=1)
