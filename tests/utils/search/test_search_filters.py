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

from datetime import UTC, datetime

import pytest

from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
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


TEMPORAL_FIELDS = ('valid_at', 'invalid_at', 'created_at', 'expired_at')


@pytest.mark.parametrize('field', TEMPORAL_FIELDS)
@pytest.mark.parametrize('empty_value', [[], [[]], [[], []]])
def test_edge_search_filter_empty_temporal_groups_produce_no_predicate(
    field: str,
    empty_value: list[list[DateFilter]],
):
    filters = SearchFilters(**{field: empty_value})

    filter_queries, filter_params = edge_search_filter_query_constructor(filters)

    assert filter_queries == []
    assert filter_params == {}


def test_edge_search_filter_all_empty_temporal_fields_with_other_filters():
    filters = SearchFilters(
        edge_types=['WORKS_AT'],
        valid_at=[],
        invalid_at=[[]],
        created_at=[[], []],
        expired_at=[],
    )

    filter_queries, filter_params = edge_search_filter_query_constructor(filters)

    assert filter_queries == ['e.name in $edge_types']
    assert filter_params == {'edge_types': ['WORKS_AT']}


@pytest.mark.parametrize('field', TEMPORAL_FIELDS)
@pytest.mark.parametrize('layout', ['leading_empty', 'trailing_empty', 'surrounding_empty'])
def test_edge_search_filter_mixed_empty_and_nonempty_temporal_groups(
    field: str,
    layout: str,
):
    dt = datetime(2025, 1, 15, 12, 0, tzinfo=UTC)
    date_filter = DateFilter(date=dt, comparison_operator=ComparisonOperator.greater_than)

    if layout == 'leading_empty':
        groups: list[list[DateFilter]] = [[], [date_filter]]
    elif layout == 'trailing_empty':
        groups = [[date_filter], []]
    else:
        groups = [[], [date_filter], []]

    filters = SearchFilters(**{field: groups})

    filter_queries, filter_params = edge_search_filter_query_constructor(filters)

    assert filter_queries == [f'((e.{field} > ${field}_0_0))']
    assert filter_params == {f'{field}_0_0': dt}


@pytest.mark.parametrize('field', TEMPORAL_FIELDS)
def test_edge_search_filter_empty_group_between_nonempty_or_groups(
    field: str,
):
    dt = datetime(2025, 6, 1, 0, 0, tzinfo=UTC)
    filters = SearchFilters(
        **{
            field: [
                [DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)],
                [],
                [DateFilter(date=dt, comparison_operator=ComparisonOperator.less_than)],
            ]
        }
    )

    filter_queries, filter_params = edge_search_filter_query_constructor(filters)

    assert filter_queries == [f'((e.{field} IS NULL) OR (e.{field} < ${field}_1_0))']
    assert filter_params == {f'{field}_1_0': dt}


def test_edge_search_filter_preserves_nonempty_temporal_predicates_and_params():
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    end = datetime(2025, 12, 31, 23, 59, tzinfo=UTC)
    filters = SearchFilters(
        valid_at=[
            [
                DateFilter(date=start, comparison_operator=ComparisonOperator.greater_than_equal),
                DateFilter(date=end, comparison_operator=ComparisonOperator.less_than_equal),
            ],
            [DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)],
        ],
        invalid_at=[
            [DateFilter(date=None, comparison_operator=ComparisonOperator.is_not_null)],
        ],
    )

    filter_queries, filter_params = edge_search_filter_query_constructor(filters)

    assert filter_queries == [
        '((e.valid_at >= $valid_at_0_0) AND (e.valid_at <= $valid_at_0_1) OR (e.valid_at IS NULL))',
        '((e.invalid_at IS NOT NULL))',
    ]
    assert filter_params == {
        'valid_at_0_0': start,
        'valid_at_0_1': end,
    }


@pytest.mark.parametrize('field', TEMPORAL_FIELDS)
def test_edge_search_filter_multiple_or_groups_do_not_collide_params(
    field: str,
):
    dt1 = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    dt2 = datetime(2025, 6, 1, 0, 0, tzinfo=UTC)
    filters = SearchFilters(
        **{
            field: [
                [DateFilter(date=dt1, comparison_operator=ComparisonOperator.less_than)],
                [],
                [DateFilter(date=dt2, comparison_operator=ComparisonOperator.greater_than)],
            ]
        }
    )

    filter_queries, filter_params = edge_search_filter_query_constructor(filters)

    assert filter_queries == [f'((e.{field} < ${field}_0_0) OR (e.{field} > ${field}_1_0))']
    assert filter_params == {
        f'{field}_0_0': dt1,
        f'{field}_1_0': dt2,
    }
