from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.falkordb.fulltext import build_falkor_fulltext_query
from graphiti_core.errors import GroupIdValidationError, NodeLabelValidationError
from graphiti_core.search.search import search
from graphiti_core.search.search_config import SearchConfig
from graphiti_core.search.search_filters import (
    SearchFilters,
    edge_search_filter_query_constructor,
    node_search_filter_query_constructor,
)
from graphiti_core.search.search_utils import fulltext_query


def test_search_filters_reject_unsafe_node_labels():
    with pytest.raises(ValidationError, match='node_labels must start with a letter or underscore'):
        SearchFilters(node_labels=['Entity`) WITH n MATCH (x) DETACH DELETE x //'])


def test_node_search_filter_constructor_keeps_valid_label_expression():
    filters = SearchFilters(node_labels=['Person', 'Organization'])

    filter_queries, filter_params = node_search_filter_query_constructor(filters)

    assert filter_queries == ['n:Person|Organization']
    assert filter_params == {}


def test_node_search_filter_constructor_rejects_unsafe_labels_bypassing_pydantic():
    filters = SearchFilters.model_construct(node_labels=['Entity`) DETACH DELETE x //'])

    with pytest.raises(
        NodeLabelValidationError, match='node_labels must start with a letter or underscore'
    ):
        node_search_filter_query_constructor(filters)


def test_edge_search_filter_constructor_rejects_unsafe_labels_bypassing_pydantic():
    filters = SearchFilters.model_construct(node_labels=['Entity`) DETACH DELETE x //'])

    with pytest.raises(
        NodeLabelValidationError, match='node_labels must start with a letter or underscore'
    ):
        edge_search_filter_query_constructor(filters)


def test_fulltext_query_with_neo4j_driver_rejects_invalid_group_ids():
    driver = SimpleNamespace(provider=GraphProvider.NEO4J)

    with pytest.raises(GroupIdValidationError, match='must contain only alphanumeric'):
        fulltext_query('test', ['bad"group'], driver)


def test_falkordb_fulltext_query_rejects_invalid_group_ids():
    with pytest.raises(GroupIdValidationError, match='must contain only alphanumeric'):
        build_falkor_fulltext_query('test', ['bad"group'])


def test_falkordb_fulltext_query_strips_backticks():
    """Backtick characters should be sanitized to prevent RediSearch syntax errors."""
    result = build_falkor_fulltext_query('`add_episode`', ['group1'])
    # Backticks should be removed; remaining tokens joined with OR
    assert '`' not in result
    assert result != ''


def test_falkordb_fulltext_query_returns_empty_on_stopwords_only():
    """When all tokens are stopwords, return empty string instead of malformed query."""
    result = build_falkor_fulltext_query('the and is', ['group1'])
    assert result == ''


def test_falkordb_fulltext_query_returns_empty_on_punctuation_only():
    """When input is all special characters, return empty string."""
    result = build_falkor_fulltext_query('!!!...???', ['group1'])
    assert result == ''


@pytest.mark.asyncio
async def test_shared_search_rejects_invalid_group_ids():
    clients = SimpleNamespace(
        driver=SimpleNamespace(),
        embedder=SimpleNamespace(),
        cross_encoder=SimpleNamespace(),
    )

    with pytest.raises(GroupIdValidationError, match='must contain only alphanumeric'):
        await search(
            clients,
            query='test',
            group_ids=['bad"group'],
            config=SearchConfig(),
            search_filter=SearchFilters(),
        )


def test_node_search_filter_constructor_skips_empty_node_labels():
    """An empty node_labels list must not emit a filter clause.

    Before the fix, ``SearchFilters(node_labels=[])`` passed the
    ``is not None`` guard and produced ``n:`` (no labels after the colon),
    which is a Cypher syntax error.
    """
    filters = SearchFilters(node_labels=[])

    filter_queries, filter_params = node_search_filter_query_constructor(filters)

    assert filter_queries == []
    assert filter_params == {}


def test_edge_search_filter_constructor_skips_empty_node_labels():
    """An empty node_labels list must not emit a label filter on edge endpoints."""
    filters = SearchFilters(node_labels=[])

    filter_queries, filter_params = edge_search_filter_query_constructor(filters)

    assert filter_queries == []
    assert filter_params == {}


def test_falkordb_fulltext_query_escapes_underscore_group_id():
    built = build_falkor_fulltext_query('hello', ['_'])
    assert '@group_id:"\\_"' in built
    assert '@group_id:"_"' not in built


def test_fulltext_query_with_neo4j_driver_groups_or_clause_for_multiple_group_ids():
    driver = SimpleNamespace(provider=GraphProvider.NEO4J)

    result = fulltext_query('alice', ['group_a', 'group_b'], driver)

    assert result == '(group_id:"group_a" OR group_id:"group_b") AND (alice)'


def test_fulltext_query_with_neo4j_driver_single_and_no_group_ids():
    driver = SimpleNamespace(provider=GraphProvider.NEO4J)

    assert fulltext_query('alice', ['group_a'], driver) == '(group_id:"group_a") AND (alice)'
    assert fulltext_query('alice', None, driver) == '(alice)'
    assert fulltext_query('alice', [], driver) == '(alice)'
