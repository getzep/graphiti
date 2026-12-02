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
# Live checks against a HydraDB node.
#
# The suite skips when nothing is listening. A local container is published on
# 7688 so it does not collide with Neo4j on 7687:
#
#     docker run -d --name hydradb -p 127.0.0.1:7688:7687 -p 127.0.0.1:8443:8443 \
#       -p 127.0.0.1:9090:9090 ... ghcr.io/hydra-db/hydradb:latest
#
# See the HydraDB README for the token file and ``GRAPH_ALLOW_PLAINTEXT`` flags.

import os
from uuid import uuid4

import pytest
from neo4j.exceptions import Neo4jError

from graphiti_core.driver.hydradb.cypher import HydraDBCapabilityError
from graphiti_core.driver.hydradb_driver import HydraDBDriver
from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.utils.datetime_utils import utc_now

pytestmark = pytest.mark.integration

GROUP = 'hydradb_int'


@pytest.fixture
async def hydradb_driver():
    driver = HydraDBDriver(
        uri=os.environ.get('HYDRADB_URI', 'bolt://127.0.0.1:7688'),
        password=os.environ.get('HYDRADB_TOKEN', 'local-development-token-32-bytes'),
        database=os.environ.get('HYDRADB_DATABASE', 'default'),
    )
    try:
        await driver.health_check()
    except Exception as exc:
        await driver.close()
        pytest.skip(f'HydraDB is not reachable: {exc}')
    try:
        yield driver
    finally:
        try:
            await driver.graph_ops.clear_data(driver, [GROUP])
        finally:
            await driver.close()


async def test_index_helpers_are_no_ops_and_ddl_is_rejected(hydradb_driver):
    await hydradb_driver.build_indices_and_constraints(delete_existing=True)
    await hydradb_driver.delete_all_indexes()

    # cypher-compat.md also lists IS NULL as rejected. graph-node 0.5.0 accepts
    # the predicate, so it is not in this list. The driver still does not emit it.
    rejected = (
        'CREATE INDEX entity_uuid IF NOT EXISTS FOR (n:Entity) ON (n.uuid)',
        'CREATE FULLTEXT INDEX node_name IF NOT EXISTS FOR (n:Entity) ON EACH [n.name]',
        'CALL db.index.fulltext.queryNodes("node_name_and_summary", "ada")',
        'MATCH (n:Entity) WHERE n.name CONTAINS "ada" RETURN n.uuid AS uuid',
        'MATCH (n:Entity) RETURN vector.similarity.cosine(n.name_embedding, [0.1]) AS score',
    )
    for query in rejected:
        with pytest.raises(Neo4jError):
            await hydradb_driver.execute_query(query)


async def test_nodes_edges_and_bfs_round_trip(hydradb_driver):
    ada = EntityNode(
        uuid=str(uuid4()),
        name='Ada',
        group_id=GROUP,
        summary='mathematician',
        labels=['Person'],
        attributes={'city': 'London'},
    )
    bo = EntityNode(
        uuid=str(uuid4()),
        name='Bo',
        group_id=GROUP,
        summary='collaborator',
        labels=['Person'],
    )
    cy = EntityNode(
        uuid=str(uuid4()),
        name='Cy',
        group_id=GROUP,
        summary='neighbor',
        labels=['Person'],
    )
    await hydradb_driver.entity_node_ops.save(hydradb_driver, ada)
    await hydradb_driver.entity_node_ops.save(hydradb_driver, bo)
    await hydradb_driver.entity_node_ops.save(hydradb_driver, cy)

    loaded = await hydradb_driver.entity_node_ops.get_by_uuid(hydradb_driver, ada.uuid)
    assert loaded.name == 'Ada'
    assert loaded.attributes.get('city') == 'London'
    assert 'Person' in loaded.labels
    assert 'Entity' in loaded.labels

    by_city = await hydradb_driver.entity_node_ops.get_by_attribute_values(
        hydradb_driver, GROUP, {'city': 'London'}, node_labels=['Person']
    )
    assert [node.uuid for node in by_city] == [ada.uuid]

    knows = EntityEdge(
        uuid=str(uuid4()),
        source_node_uuid=ada.uuid,
        target_node_uuid=bo.uuid,
        name='knows',
        fact='Ada knows Bo',
        group_id=GROUP,
        created_at=utc_now(),
        fact_embedding=[0.1, 0.2],
    )
    also = EntityEdge(
        uuid=str(uuid4()),
        source_node_uuid=ada.uuid,
        target_node_uuid=bo.uuid,
        name='advises',
        fact='Ada advises Bo',
        group_id=GROUP,
        created_at=utc_now(),
    )
    far = EntityEdge(
        uuid=str(uuid4()),
        source_node_uuid=bo.uuid,
        target_node_uuid=cy.uuid,
        name='knows',
        fact='Bo knows Cy',
        group_id=GROUP,
        created_at=utc_now(),
    )
    await hydradb_driver.entity_edge_ops.save(hydradb_driver, knows)
    await hydradb_driver.entity_edge_ops.save(hydradb_driver, also)
    await hydradb_driver.entity_edge_ops.save(hydradb_driver, far)

    between = await hydradb_driver.entity_edge_ops.get_between_nodes(
        hydradb_driver, ada.uuid, bo.uuid
    )
    assert {edge.uuid for edge in between} == {knows.uuid, also.uuid}

    knows.fact = 'Ada knows Bo well'
    await hydradb_driver.entity_edge_ops.save(hydradb_driver, knows)
    again = await hydradb_driver.entity_edge_ops.get_by_uuid(hydradb_driver, knows.uuid)
    assert again.fact == 'Ada knows Bo well'
    await hydradb_driver.entity_edge_ops.load_embeddings(hydradb_driver, again)
    assert again.fact_embedding == [0.1, 0.2]

    reached = await hydradb_driver.search_ops.node_bfs_search(
        hydradb_driver, [ada.uuid], SearchFilters(), max_depth=2, group_ids=[GROUP], limit=10
    )
    assert {node.uuid for node in reached} >= {bo.uuid, cy.uuid}

    edges = await hydradb_driver.search_ops.edge_bfs_search(
        hydradb_driver, [ada.uuid], 2, SearchFilters(), group_ids=[GROUP], limit=10
    )
    assert {edge.uuid for edge in edges} >= {knows.uuid, also.uuid, far.uuid}

    episode = EpisodicNode(
        uuid=str(uuid4()),
        name='note',
        group_id=GROUP,
        source=EpisodeType.text,
        source_description='test',
        content='Ada met Bo',
        valid_at=utc_now(),
    )
    await hydradb_driver.episode_node_ops.save(hydradb_driver, episode)
    mention = EpisodicEdge(
        uuid=str(uuid4()),
        source_node_uuid=episode.uuid,
        target_node_uuid=ada.uuid,
        group_id=GROUP,
        created_at=utc_now(),
    )
    await hydradb_driver.episodic_edge_ops.save(hydradb_driver, mention)
    ranked, scores = await hydradb_driver.search_ops.episode_mention_scores(
        hydradb_driver, [[ada.uuid, bo.uuid]]
    )
    assert ranked[0] == ada.uuid
    assert scores[0] >= 1

    with pytest.raises(HydraDBCapabilityError):
        await hydradb_driver.search_ops.node_fulltext_search(
            hydradb_driver, 'Ada', SearchFilters(), group_ids=[GROUP]
        )
    with pytest.raises(HydraDBCapabilityError):
        await hydradb_driver.search_ops.node_similarity_search(
            hydradb_driver, [0.1, 0.2], SearchFilters(), group_ids=[GROUP]
        )
