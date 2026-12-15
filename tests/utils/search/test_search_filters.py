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

# Label filters must be portable Cypher. `n:A|B` is Neo4j 5 label-expression
# syntax; FalkorDB rejects it with `Invalid input '|'` as soon as two or more
# labels are passed, so the constructors emit a disjunction of single-label
# predicates instead.

import pytest

from graphiti_core.search.search_filters import (
    SearchFilters,
    edge_search_filter_query_constructor,
    node_search_filter_query_constructor,
)


@pytest.mark.parametrize(
    ('labels', 'expected'),
    [
        (['Aircraft'], '(n:Aircraft)'),
        (['Occurrence', 'Operator'], '(n:Occurrence OR n:Operator)'),
        (['Aircraft', 'Occurrence', 'Operator'], '(n:Aircraft OR n:Occurrence OR n:Operator)'),
    ],
)
def test_node_filter_uses_label_disjunction(labels, expected):
    queries, params = node_search_filter_query_constructor(SearchFilters(node_labels=labels))

    assert queries == [expected]
    assert params == {}
    assert '|' not in queries[0]


@pytest.mark.parametrize(
    ('labels', 'expected'),
    [
        (['Aircraft'], '(n:Aircraft) AND (m:Aircraft)'),
        (
            ['Occurrence', 'Operator'],
            '(n:Occurrence OR n:Operator) AND (m:Occurrence OR m:Operator)',
        ),
    ],
)
def test_edge_filter_uses_label_disjunction_on_both_endpoints(labels, expected):
    queries, params = edge_search_filter_query_constructor(SearchFilters(node_labels=labels))

    assert queries == [expected]
    assert params == {}


@pytest.mark.parametrize('labels', [None, []])
def test_node_filter_without_labels_adds_no_clause(labels):
    # An empty list used to render `n:` (or `()` with the OR form), which no
    # backend parses: FalkorDB reports `Invalid input RParen`.
    queries, params = node_search_filter_query_constructor(SearchFilters(node_labels=labels))

    assert queries == []
    assert params == {}


@pytest.mark.parametrize('labels', [None, []])
def test_edge_filter_without_labels_adds_no_clause(labels):
    queries, params = edge_search_filter_query_constructor(SearchFilters(node_labels=labels))

    assert queries == []
    assert params == {}
