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

from datetime import datetime, timezone

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.hydradb.cypher import (
    FULLTEXT_UNSUPPORTED,
    INDEX_UNSUPPORTED,
    VECTOR_UNSUPPORTED,
    HydraDBCapabilityError,
    decode_embedding,
    encode_embedding,
    node_upsert_query,
    vertex_id,
)
from graphiti_core.driver.hydradb.operations.search_ops import HydraDBSearchOperations
from graphiti_core.driver.hydradb_driver import HydraDBDriver, HydraDBDriverSession
from graphiti_core.graph_queries import (
    get_fulltext_indices,
    get_nodes_query,
    get_range_indices,
    get_relationships_query,
    get_vector_cosine_func_query,
)
from graphiti_core.models.edges.edge_db_queries import (
    get_community_edge_save_query,
    get_entity_edge_return_query,
    get_entity_edge_save_query,
    get_episodic_edge_save_query,
    get_has_episode_edge_save_query,
    get_next_episode_edge_save_query,
)
from graphiti_core.models.nodes.node_db_queries import (
    get_community_node_save_query,
    get_entity_node_return_query,
    get_entity_node_save_query,
    get_episode_node_save_query,
    get_saga_node_save_query,
)
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters

_FORBIDDEN = (
    'RETURN *',
    ' IS NULL',
    ' IS NOT NULL',
    ' CONTAINS ',
    ' IN $',
    'db.index.fulltext',
    'vector.similarity',
    'CREATE INDEX',
    'CREATE FULLTEXT',
)


def _queries() -> list[str]:
    return [
        get_episode_node_save_query(GraphProvider.HYDRADB),
        get_entity_node_save_query(GraphProvider.HYDRADB, 'Entity:Person'),
        get_entity_node_return_query(GraphProvider.HYDRADB),
        get_community_node_save_query(GraphProvider.HYDRADB),
        get_saga_node_save_query(GraphProvider.HYDRADB),
        get_entity_edge_save_query(GraphProvider.HYDRADB),
        get_entity_edge_return_query(GraphProvider.HYDRADB),
        get_episodic_edge_save_query(GraphProvider.HYDRADB),
        get_community_edge_save_query(GraphProvider.HYDRADB),
        get_has_episode_edge_save_query(GraphProvider.HYDRADB),
        get_next_episode_edge_save_query(GraphProvider.HYDRADB),
        node_upsert_query('Entity', ('uuid', 'name')),
    ]


def test_provider_value():
    assert GraphProvider.HYDRADB.value == 'hydradb'


def test_vertex_id_is_stable_and_non_negative():
    assert vertex_id('11111111-1111-1111-1111-111111111111') == vertex_id(
        '11111111-1111-1111-1111-111111111111'
    )
    assert vertex_id('a') != vertex_id('b')
    assert 0 <= vertex_id('graphiti') < 2**63


def test_embedding_round_trip_is_a_string_not_a_vector():
    encoded = encode_embedding([0.25, -1.5, 3.0])
    assert isinstance(encoded, str)
    assert decode_embedding(encoded) == [0.25, -1.5, 3.0]
    assert decode_embedding('') is None
    assert 'vector' not in VECTOR_UNSUPPORTED.lower() or 'cosine' in VECTOR_UNSUPPORTED


def test_hydradb_queries_stay_inside_the_documented_subset():
    for query in _queries():
        for token in _FORBIDDEN:
            assert token not in query, query
        if '-[' in query:
            assert ']->' in query or '<-[' in query
            assert ']-(' not in query


def test_entity_return_does_not_call_labels_or_properties():
    query = get_entity_node_return_query(GraphProvider.HYDRADB)
    assert 'labels(' not in query
    assert 'properties(' not in query
    assert 'label_names AS label_names' in query
    assert 'attributes_json AS attributes_json' in query


def test_edge_return_binds_endpoints_because_start_node_is_unsupported():
    query = get_entity_edge_return_query(GraphProvider.HYDRADB)
    assert 'startNode' not in query
    assert 'endNode' not in query
    assert 'source.uuid AS source_node_uuid' in query
    assert 'target.uuid AS target_node_uuid' in query
    assert 'reference_time AS reference_time' in query


def test_node_save_is_an_unwind_merge_with_one_label():
    query = get_entity_node_save_query(GraphProvider.HYDRADB, 'Entity:Person')
    assert 'UNWIND $rows AS row' in query
    assert 'MERGE (n {id: row.id})' in query
    assert 'SET n:Entity' in query
    assert 'SET n:Person' not in query


def test_schema_helpers_do_not_emit_index_ddl():
    assert get_range_indices(GraphProvider.HYDRADB) == []
    assert get_fulltext_indices(GraphProvider.HYDRADB) == []
    assert 'CREATE INDEX' in INDEX_UNSUPPORTED
    with pytest.raises(NotImplementedError, match='fulltext'):
        get_nodes_query('node_name_and_summary', '$query', 10, GraphProvider.HYDRADB)
    with pytest.raises(NotImplementedError, match='fulltext'):
        get_relationships_query('edge_name_and_fact', 10, GraphProvider.HYDRADB)
    with pytest.raises(NotImplementedError, match='cosine'):
        get_vector_cosine_func_query('e.fact_embedding', '$search_vector', GraphProvider.HYDRADB)


def test_search_refuses_fulltext_and_vectors_without_querying():
    ops = HydraDBSearchOperations()

    class Exploding:
        async def execute_query(self, *_args, **_kwargs):
            raise AssertionError('HydraDB search should not send this query')

    executor = Exploding()
    filters = SearchFilters()

    async def _refuse():
        with pytest.raises(HydraDBCapabilityError, match='fulltext'):
            await ops.node_fulltext_search(executor, 'ada', filters)  # type: ignore[arg-type]
        with pytest.raises(HydraDBCapabilityError, match='fulltext'):
            await ops.edge_fulltext_search(executor, 'ada', filters)  # type: ignore[arg-type]
        with pytest.raises(HydraDBCapabilityError, match='fulltext'):
            await ops.episode_fulltext_search(executor, 'ada', filters)  # type: ignore[arg-type]
        with pytest.raises(HydraDBCapabilityError, match='fulltext'):
            await ops.community_fulltext_search(executor, 'ada')  # type: ignore[arg-type]
        with pytest.raises(HydraDBCapabilityError, match='vector'):
            await ops.node_similarity_search(executor, [0.1], filters)  # type: ignore[arg-type]
        with pytest.raises(HydraDBCapabilityError, match='vector'):
            await ops.edge_similarity_search(executor, [0.1], None, None, filters)  # type: ignore[arg-type]
        with pytest.raises(HydraDBCapabilityError, match='vector'):
            await ops.community_similarity_search(executor, [0.1])  # type: ignore[arg-type]
        with pytest.raises(HydraDBCapabilityError, match='fulltext'):
            ops.build_fulltext_query('ada loves graphs')

    import asyncio

    asyncio.run(_refuse())
    assert 'CONTAINS' in FULLTEXT_UNSUPPORTED


def test_null_predicate_is_rejected_in_edge_filters():
    ops = HydraDBSearchOperations()
    filters = SearchFilters(
        valid_at=[
            [
                DateFilter(
                    date=datetime.now(timezone.utc), comparison_operator=ComparisonOperator.is_null
                )
            ]
        ]
    )
    with pytest.raises(HydraDBCapabilityError, match='IS NULL'):
        ops.build_edge_search_filters(filters)


def test_bfs_hop_is_directed_and_single_type():
    from graphiti_core.driver.hydradb.operations.search_ops import _relates_to_hops

    # The coroutine builds the query when executed against a recording executor.
    class Recording:
        def __init__(self):
            self.queries: list[str] = []

        async def execute_query(self, query: str, **_kwargs):
            self.queries.append(query)
            return ([], None, None)

    import asyncio

    recorder = Recording()

    async def _run():
        await _relates_to_hops(recorder, ['origin-1'])  # type: ignore[arg-type]

    asyncio.run(_run())
    assert len(recorder.queries) == 1
    query = recorder.queries[0]
    assert '-[e:RELATES_TO]->' in query
    assert ']-(' not in query
    assert '|' not in query
    assert ' IN ' not in query
    assert 'origin.uuid = $origin_0' in query


class _FakeCursor:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def consume(self):
        return None

    def keys(self):
        return []


class _FakeSession:
    def __init__(self, client: '_FakeClient', database: str | None):
        self._client = client
        self._database = database

    async def run(self, query, params=None):
        self._client.calls.append((query, params or {}, self._database))
        return _FakeCursor()

    async def close(self):
        return None


class _FakeClient:
    def __init__(self):
        self.calls: list[tuple[str, dict, str | None]] = []

    def session(self, database: str | None = None):
        return _FakeSession(self, database)

    async def close(self):
        return None


async def test_session_auto_commits_and_drops_routing_hint():
    driver = HydraDBDriver(uri='bolt://127.0.0.1:1', password='token', database='default')
    original = driver.client
    fake = _FakeClient()
    driver.client = fake  # type: ignore[assignment]
    try:
        session = driver.session()
        assert isinstance(session, HydraDBDriverSession)

        async def _write(tx, value):
            await tx.run(
                'MATCH (n:Entity) WHERE n.uuid = $uuid RETURN n.uuid AS uuid',
                uuid=value,
                routing_='r',
            )

        assert await session.execute_write(_write, 'abc') is None
        query, params, database = fake.calls[-1]
        assert params == {'uuid': 'abc'}
        assert database == 'default'
        assert 'BEGIN' not in query

        await driver.execute_query('MATCH (n:Entity) RETURN n.uuid AS uuid', routing_='r', uuid='z')
        _query, params, database = fake.calls[-1]
        assert params == {'uuid': 'z'}
        assert 'routing_' not in params
    finally:
        await original.close()
        await driver.close()
