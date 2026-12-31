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
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from graphiti_core.helpers import validate_node_labels


class ComparisonOperator(Enum):
    equals = '='
    not_equals = '<>'
    greater_than = '>'
    less_than = '<'
    greater_than_equal = '>='
    less_than_equal = '<='
    is_null = 'IS NULL'
    is_not_null = 'IS NOT NULL'


class DateFilter(BaseModel):
    date: datetime | None = Field(default=None, description='A datetime to filter on')
    comparison_operator: ComparisonOperator = Field(
        description='Comparison operator for date filter'
    )


class SearchFilters(BaseModel):
    node_labels: list[str] | None = Field(
        default=None, description='List of node labels to filter on'
    )
    edge_types: list[str] | None = Field(
        default=None, description='List of edge types to filter on'
    )
    valid_at: list[list[DateFilter]] | None = Field(default=None)
    invalid_at: list[list[DateFilter]] | None = Field(default=None)
    created_at: list[list[DateFilter]] | None = Field(default=None)
    expired_at: list[list[DateFilter]] | None = Field(default=None)
    edge_uuids: list[str] | None = Field(default=None)
    edge_source_node_uuids: list[str] | None = Field(
        default=None, description='Restrict edge results to these source node UUIDs'
    )
    edge_target_node_uuids: list[str] | None = Field(
        default=None, description='Restrict edge results to these target node UUIDs'
    )

    @field_validator('node_labels')
    @classmethod
    def validate_node_label_filters(cls, value: list[str] | None) -> list[str] | None:
        validate_node_labels(value)
        return value


def _label_disjunction(variable: str, labels: list[str]) -> str:
    """Match a node carrying any of ``labels``: ``(n:A OR n:B)``.

    The label expression ``n:A|B`` is Neo4j 5 syntax; FalkorDB rejects it with
    ``Invalid input '|'`` once there are two or more labels. A disjunction of
    single-label predicates is valid on every supported backend.
    """
    return '(' + ' OR '.join(f'{variable}:{label}' for label in labels) + ')'


def property_filter_query_constructor(
    filters: SearchFilters,
    alias: str,
) -> tuple[list[str], dict[str, Any]]:
    """Compile SearchFilters.property_filters into predicates on `alias`.

    Values are bound as parameters, never interpolated. Parameter names are
    positional (prop_filter_0, ...) rather than derived from the property name,
    so filtering the same property twice — a range, for example — keeps both
    values instead of the second silently overwriting the first.
    """
    filter_queries: list[str] = []
    filter_params: dict[str, Any] = {}

    if not filters.property_filters:
        return filter_queries, filter_params

    for i, property_filter in enumerate(filters.property_filters):
        param_name = f'prop_filter_{i}'
        filter_queries.append(
            date_filter_query_constructor(
                f'{alias}.{property_filter.property_name}',
                f'${param_name}',
                property_filter.comparison_operator,
            )
        )
        # IS NULL / IS NOT NULL take no right-hand operand, so binding one
        # would be an unused parameter at best and a syntax error at worst.
        if property_filter.comparison_operator not in (
            ComparisonOperator.is_null,
            ComparisonOperator.is_not_null,
        ):
            filter_params[param_name] = property_filter.property_value

    return filter_queries, filter_params


def node_search_filter_query_constructor(
    filters: SearchFilters,
) -> tuple[list[str], dict[str, Any]]:
    filter_queries: list[str] = []
    filter_params: dict[str, Any] = {}

    if filters.node_labels:
        # Defense-in-depth for model_construct()/other validation bypasses.
        validate_node_labels(filters.node_labels)
        filter_queries.append(_label_disjunction('n', filters.node_labels))

    property_queries, property_params = property_filter_query_constructor(filters, 'n')
    filter_queries.extend(property_queries)
    filter_params.update(property_params)

    return filter_queries, filter_params


def date_filter_query_constructor(
    value_name: str, param_name: str, operator: ComparisonOperator
) -> str:
    query = '(' + value_name + ' '

    if operator == ComparisonOperator.is_null or operator == ComparisonOperator.is_not_null:
        query += operator.value + ')'
    else:
        query += operator.value + ' ' + param_name + ')'

    return query


def _date_filter_clause(
    field_name: str,
    or_lists: list[list[DateFilter]],
    filter_params: dict[str, Any],
) -> str:
    or_filters: list[str] = []
    for i, or_list in enumerate(or_lists):
        and_filters = []
        for j, date_filter in enumerate(or_list):
            if date_filter.comparison_operator not in [
                ComparisonOperator.is_null,
                ComparisonOperator.is_not_null,
            ]:
                filter_params[f'{field_name}_{i}_{j}'] = date_filter.date

            and_filters.append(
                date_filter_query_constructor(
                    f'e.{field_name}',
                    f'${field_name}_{i}_{j}',
                    date_filter.comparison_operator,
                )
            )
        or_filters.append(' AND '.join(and_filters))

    if not or_lists:
        return '('

    return '(' + ' OR '.join(or_filters) + ')'


def edge_search_filter_query_constructor(
    filters: SearchFilters,
) -> tuple[list[str], dict[str, Any]]:
    filter_queries: list[str] = []
    filter_params: dict[str, Any] = {}

    if filters.edge_types is not None:
        edge_types = filters.edge_types
        filter_queries.append('e.name in $edge_types')
        filter_params['edge_types'] = edge_types

    if filters.edge_uuids is not None:
        filter_queries.append('e.uuid in $edge_uuids')
        filter_params['edge_uuids'] = filters.edge_uuids

    # Edge endpoint filters: every edge query binds n as the source and m as
    # the target endpoint. Backends that can push these down pre-rank an
    # endpoint-scoped candidate set instead of scanning the graph.
    if filters.edge_source_node_uuids is not None:
        filter_queries.append('n.uuid IN $edge_source_node_uuids')
        filter_params['edge_source_node_uuids'] = filters.edge_source_node_uuids

    if filters.edge_target_node_uuids is not None:
        filter_queries.append('m.uuid IN $edge_target_node_uuids')
        filter_params['edge_target_node_uuids'] = filters.edge_target_node_uuids

    if filters.node_labels:
        # Defense-in-depth for model_construct()/other validation bypasses.
        validate_node_labels(filters.node_labels)
        filter_queries.append(
            _label_disjunction('n', filters.node_labels)
            + ' AND '
            + _label_disjunction('m', filters.node_labels)
        )

    if filters.valid_at is not None:
        filter_queries.append(_date_filter_clause('valid_at', filters.valid_at, filter_params))

    if filters.invalid_at is not None:
        filter_queries.append(_date_filter_clause('invalid_at', filters.invalid_at, filter_params))

    if filters.created_at is not None:
        filter_queries.append(_date_filter_clause('created_at', filters.created_at, filter_params))

    if filters.expired_at is not None:
        filter_queries.append(_date_filter_clause('expired_at', filters.expired_at, filter_params))

    property_queries, property_params = property_filter_query_constructor(filters, 'e')
    filter_queries.extend(property_queries)
    filter_params.update(property_params)

    return filter_queries, filter_params
