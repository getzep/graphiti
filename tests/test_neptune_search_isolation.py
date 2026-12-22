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

import datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neptune.operations.community_node_ops import (
    NeptuneCommunityNodeOperations,
)
from graphiti_core.driver.neptune_driver import NeptuneDriver
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.nodes import CommunityNode
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import (
    community_fulltext_search,
    edge_fulltext_search,
    episode_fulltext_search,
    node_fulltext_search,
)


class StubNeptuneDriver:
    provider = GraphProvider.NEPTUNE
    search_ops = SearchOperations()

    def __init__(self):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.save_to_aoss = MagicMock(return_value=1)
        self.community_node_ops = NeptuneCommunityNodeOperations(self)

    def run_aoss_query(self, index_name: str, query: str, limit: int = 10):
        return {
            'hits': {
                'total': {'value': 1},
                'hits': [{'_source': {'uuid': 'result-uuid'}, '_score': 1.0}],
            }
        }

    async def execute_query(self, cypher_query: str, **params: Any):
        self.calls.append((cypher_query, params))
        return [], None, None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('search_kind', 'group_filter'),
    [
        ('node', 'n.group_id IN $group_ids'),
        ('episode', 'e.group_id IN $group_ids'),
        ('community', 'comm.group_id IN $group_ids'),
    ],
)
async def test_fulltext_search_filters_group_ids(search_kind: str, group_filter: str):
    driver = StubNeptuneDriver()
    group_ids = ['group-a']

    if search_kind == 'node':
        await node_fulltext_search(driver, 'query', SearchFilters(), group_ids=group_ids)  # type: ignore[arg-type]
    elif search_kind == 'episode':
        await episode_fulltext_search(driver, 'query', group_ids=group_ids)  # type: ignore[arg-type]
    else:
        await community_fulltext_search(driver, 'query', group_ids=group_ids)  # type: ignore[arg-type]

    query, params = driver.calls[0]
    assert group_filter in query
    assert params['group_ids'] == group_ids
    if search_kind == 'episode':
        assert 'e.uuid=i.id' in query
        assert 'e.uuid=i.uuid' not in query


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('search_kind', 'group_filter'),
    [
        ('node', 'n.group_id IN $group_ids'),
        ('episode', 'e.group_id IN $group_ids'),
        ('community', 'comm.group_id IN $group_ids'),
    ],
)
async def test_search_operations_fulltext_filters_group_ids(search_kind: str, group_filter: str):
    driver = StubNeptuneDriver()
    search_ops = SearchOperations()
    group_ids = ['group-a']

    if search_kind == 'node':
        await search_ops.node_fulltext_search(
            driver,  # type: ignore[arg-type]
            'query',
            SearchFilters(),
            group_ids=group_ids,  # type: ignore[arg-type]
        )
    elif search_kind == 'episode':
        await search_ops.episode_fulltext_search(
            driver,  # type: ignore[arg-type]
            'query',
            group_ids=group_ids,  # type: ignore[arg-type]
        )
    else:
        await search_ops.community_fulltext_search(
            driver,
            'query',
            group_ids=group_ids,  # type: ignore[arg-type]
        )

    query, params = driver.calls[0]
    assert group_filter in query
    assert params['group_ids'] == group_ids
    if search_kind == 'episode':
        assert 'e.uuid=i.id' in query
        assert 'e.uuid=i.uuid' not in query


@pytest.mark.asyncio
@pytest.mark.parametrize('group_ids', [None, ['group-a']])
async def test_neptune_edge_fulltext_search_filters_and_matches_uuid(group_ids):
    driver = StubNeptuneDriver()
    search_filter = SearchFilters(edge_types=['WORKS_AT'], edge_uuids=['edge-uuid'])

    await edge_fulltext_search(
        driver,
        'query',
        search_filter,
        group_ids=group_ids,
    )  # type: ignore[arg-type]
    cypher, params = driver.calls[0]
    assert 'UNWIND $ids as i' in cypher
    assert 'WHERE e.uuid = i.id' in cypher
    assert 'WITH e, i.score AS score, n, m' in cypher

    assert cypher.count('WHERE') == 1
    assert 'e.name in $edge_types' in cypher
    assert 'e.uuid in $edge_uuids' in cypher
    assert params['ids'][0]['id'] == 'result-uuid'
    assert params['edge_types'] == ['WORKS_AT']
    assert params['edge_uuids'] == ['edge-uuid']
    if group_ids is None:
        assert '$group_ids' not in cypher
        assert 'group_ids' not in params
    else:
        assert 'e.group_id IN $group_ids' in cypher
        assert params['group_ids'] == group_ids


def test_neptune_parameter_sanitizer_keeps_malicious_edge_types_bound():
    driver = NeptuneDriver.__new__(NeptuneDriver)
    query = 'MATCH (e) WHERE e.name IN $edge_types RETURN e'
    edge_types = ['WORKS_AT"}) MATCH (n) DETACH DELETE n //']
    params = {'edge_types': edge_types.copy()}

    sanitized_query = driver._sanitize_parameters(query, params)

    assert sanitized_query == query
    assert params['edge_types'] == edge_types


def test_neptune_parameter_sanitizer_keeps_edge_type_values_bound():
    driver = NeptuneDriver.__new__(NeptuneDriver)
    query = 'MATCH (e) WHERE e.name IN $edge_types RETURN e'
    params = {'edge_types': ['WORKS_AT']}

    sanitized_query = driver._sanitize_parameters(query, params)

    assert sanitized_query == query
    assert params['edge_types'] == ['WORKS_AT']


def test_neptune_parameter_sanitizer_keeps_iso_datetime_strings_bound():
    driver = NeptuneDriver.__new__(NeptuneDriver)
    query = 'MATCH (n) WHERE n.created_at IN $created_at RETURN n'
    params = {'created_at': ['2026-01-01T00:00:00+00:00']}

    sanitized_query = driver._sanitize_parameters(query, params)

    assert sanitized_query == query
    assert params['created_at'] == ['2026-01-01T00:00:00+00:00']


def test_neptune_parameter_sanitizer_keeps_iso_datetime_group_ids_bound():
    driver = NeptuneDriver.__new__(NeptuneDriver)
    query = 'MATCH (n) WHERE n.group_id IN $group_ids RETURN n'
    params = {'group_ids': ['2024-01-01T00:00:00']}

    sanitized_query = driver._sanitize_parameters(query, params)

    assert sanitized_query == query
    assert params['group_ids'] == ['2024-01-01T00:00:00']


def test_neptune_parameter_sanitizer_inlines_datetime_list_once():
    driver = NeptuneDriver.__new__(NeptuneDriver)
    values = [
        datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        datetime.datetime(2026, 1, 2, tzinfo=datetime.UTC),
    ]
    query = 'MATCH (n) WHERE n.created_at IN $created_at RETURN n'
    params = {'created_at': values.copy()}

    sanitized_query = driver._sanitize_parameters(query, params)

    assert sanitized_query == (
        'MATCH (n) WHERE n.created_at IN '
        '[datetime("2026-01-01T00:00:00+00:00"), datetime("2026-01-02T00:00:00+00:00")] RETURN n'
    )
    assert 'datetime($created_at)' not in sanitized_query
    assert params['created_at'] == [value.isoformat() for value in values]


def test_neptune_parameter_sanitizer_matches_full_parameter_names():
    driver = NeptuneDriver.__new__(NeptuneDriver)
    query = 'MATCH (n) WHERE n.uuid = $id AND n.uuid IN $ids RETURN n'
    params = {'id': 'node-uuid', 'ids': ['2026-01-01T00:00:00+00:00']}

    sanitized_query = driver._sanitize_parameters(query, params)

    assert sanitized_query == query
    assert params['id'] == 'node-uuid'
    assert params['ids'] == ['2026-01-01T00:00:00+00:00']


@pytest.mark.asyncio
async def test_community_node_save_uses_community_name_index():
    driver = StubNeptuneDriver()
    community = CommunityNode(uuid='community-uuid', name='community', group_id='group-a')

    await driver.community_node_ops.save(driver, community)  # type: ignore[arg-type]

    driver.save_to_aoss.assert_called_once_with(
        'community_name', [{'name': 'community', 'uuid': 'community-uuid', 'group_id': 'group-a'}]
    )
    assert len(driver.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('group_ids', [None, ['group-a']])
async def test_community_similarity_decodes_neptune_embeddings(group_ids: list[str] | None):
    class SimilarityDriver(StubNeptuneDriver):
        async def execute_query(self, cypher_query: str, **params: Any):
            self.calls.append((cypher_query, params))
            if 'ids' not in params:
                return [{'id': 'node-1', 'embedding': '1.0,0.0'}], None, None
            record = {
                'uuid': 'community-1',
                'name': 'Graph',
                'group_id': 'group-a',
                'created_at': datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC),
                'summary': '',
                'name_embedding': [1.0, 0.0],
            }
            return [record], None, None

    driver = SimilarityDriver()
    results = await driver.search_ops.community_similarity_search(
        driver,
        [1.0, 0.0],
        group_ids=group_ids,  # type: ignore[arg-type]
    )
    lookup, params = driver.calls[0]
    if group_ids is not None:
        assert 'MATCH (c:Community) WHERE c.group_id IN $group_ids' in ' '.join(lookup.split())
        assert params['group_ids'] == group_ids
    else:
        assert '$group_ids' not in lookup
    projection, _ = driver.calls[1]
    assert 'split(comm.name_embedding' in projection
    assert 'toFloat(' in projection
    assert results[0].name_embedding == [1.0, 0.0]
