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

import math

import numpy as np

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.helpers import lucene_sanitize, validate_group_ids

RELEVANT_SCHEMA_LIMIT = 10
DEFAULT_MIN_SCORE = 0.6
MAX_QUERY_LENGTH = 128


def calculate_cosine_similarity(vector1: list[float], vector2: list[float]) -> float:
    """
    Calculates the cosine similarity between two vectors using NumPy.
    """
    if (
        not vector1
        or not vector2
        or len(vector1) != len(vector2)
        or not np.all(np.isfinite(vector1))
        or not np.all(np.isfinite(vector2))
    ):
        return 0.0

    dot_product = np.dot(vector1, vector2)
    norm_vector1 = np.linalg.norm(vector1)
    norm_vector2 = np.linalg.norm(vector2)

    if norm_vector1 == 0 or norm_vector2 == 0:
        return 0.0  # Handle cases where one or both vectors are zero vectors

    score = float(dot_product / (norm_vector1 * norm_vector2))
    return score if math.isfinite(score) else 0.0


def fulltext_query(query: str, group_ids: list[str] | None, driver: GraphDriver):
    validate_group_ids(group_ids)

    if driver.provider == GraphProvider.FALKORDB:
        return driver.build_fulltext_query(query, group_ids, MAX_QUERY_LENGTH)
    group_ids_filter_list = [f'group_id:"{g}"' for g in group_ids] if group_ids is not None else []
    # Parenthesize the OR'd group clauses: Lucene's classic parser binds AND to its
    # neighbours, so `A OR B AND (q)` would only require the last group.
    group_ids_filter = (
        '(' + ' OR '.join(group_ids_filter_list) + ') AND ' if group_ids_filter_list else ''
    )

    lucene_query = lucene_sanitize(query)
    # If the lucene query is too long return no query
    if len(lucene_query.split(' ')) + len(group_ids or '') >= MAX_QUERY_LENGTH:
        return ''

    full_query = group_ids_filter + '(' + lucene_query + ')'

    return full_query
