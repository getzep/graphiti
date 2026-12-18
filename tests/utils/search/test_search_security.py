import importlib.util
import sys
import types
from pathlib import Path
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


def _load_build_relate_fulltext_query(monkeypatch: pytest.MonkeyPatch):
    # Load search_ops.py directly so unit tests run even when the optional native
    # `relate` extension imported by `graphiti_core.driver.relate.__init__` is absent.
    relate_pkg_dir = Path(__file__).resolve().parents[3] / 'graphiti_core' / 'driver' / 'relate'
    if 'graphiti_core.driver.relate' not in sys.modules:
        stub_pkg = types.ModuleType('graphiti_core.driver.relate')
        stub_pkg.__path__ = [str(relate_pkg_dir)]
        monkeypatch.setitem(sys.modules, 'graphiti_core.driver.relate', stub_pkg)
    module_path = relate_pkg_dir / 'operations' / 'search_ops.py'
    spec = importlib.util.spec_from_file_location('_relate_search_ops_test', module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._build_relate_fulltext_query


def test_build_relate_fulltext_query_groups_or_clause_for_multiple_group_ids(monkeypatch):
    build_relate_fulltext_query = _load_build_relate_fulltext_query(monkeypatch)
    result = build_relate_fulltext_query('alice', ['group_a', 'group_b'])

    assert result == '(group_id:"group_a" OR group_id:"group_b") AND (alice)'


def test_build_relate_fulltext_query_single_and_no_group_ids(monkeypatch):
    build_relate_fulltext_query = _load_build_relate_fulltext_query(monkeypatch)
    assert build_relate_fulltext_query('alice', ['group_a']) == '(group_id:"group_a") AND (alice)'
    assert build_relate_fulltext_query('alice', None) == '(alice)'
    assert build_relate_fulltext_query('alice', []) == '(alice)'
    with pytest.raises(GroupIdValidationError, match='must contain only alphanumeric'):
        build_relate_fulltext_query('alice', ['bad"group'])
