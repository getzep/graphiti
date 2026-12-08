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

import asyncio
import json
import re
from collections.abc import Coroutine
from datetime import datetime
from typing import Any

import numpy as np
from neo4j import time as neo4j_time
from numpy.typing import NDArray
from pydantic import BaseModel, TypeAdapter, ValidationError

from graphiti_core.errors import GroupIdValidationError, NodeLabelValidationError

SAFE_CYPHER_IDENTIFIER_PATTERN = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

# Default cap on the number of coroutines that can run concurrently inside
# `semaphore_gather`. Callers should pass `max_coroutines` to override it.
DEFAULT_SEMAPHORE_LIMIT = 20


def graph_safe_attribute_values(attributes: dict[str, Any]) -> dict[str, Any]:
    """Serialize nested attribute values for graph properties.

    Nested values that are read from the graph are returned as JSON strings. Attribute extraction
    decodes these values against the entity type.
    """
    return {
        key: (
            json.dumps(value, default=str)
            if isinstance(value, dict)
            or (isinstance(value, list) and any(isinstance(item, (dict, list)) for item in value))
            else value
        )
        for key, value in attributes.items()
    }


def decode_nested_attribute_values(
    attributes: dict[str, Any], model: type[BaseModel]
) -> dict[str, Any]:
    """Decode JSON-string attribute values that the model types as nested values."""
    decoded = dict(attributes)
    for name, field in model.model_fields.items():
        value = decoded.get(name)
        if not isinstance(value, str):
            continue
        adapter = TypeAdapter(field.annotation)
        try:
            adapter.validate_python(value)
            continue
        except ValidationError:
            pass
        try:
            parsed = json.loads(value)
            adapter.validate_python(parsed)
        except (ValueError, ValidationError):
            continue
        decoded[name] = parsed
    return decoded


def parse_db_date(input_date: neo4j_time.DateTime | str | None) -> datetime | None:
    if isinstance(input_date, neo4j_time.DateTime):
        return input_date.to_native()

    if isinstance(input_date, str):
        return datetime.fromisoformat(input_date)

    return input_date


def default_edge_type_map(
    edge_types: dict[str, type[BaseModel]] | None,
) -> dict[tuple[str, str], list[str]]:
    if edge_types is not None:
        return {('Entity', 'Entity'): list(edge_types.keys())}
    return {('Entity', 'Entity'): []}


def lucene_sanitize(query: str) -> str:
    # Escape special characters from a query before passing into Lucene
    # + - && || ! ( ) { } [ ] ^ " ~ * ? : \ /
    escape_map = str.maketrans(
        {
            '+': r'\+',
            '-': r'\-',
            '&': r'\&',
            '|': r'\|',
            '!': r'\!',
            '(': r'\(',
            ')': r'\)',
            '{': r'\{',
            '}': r'\}',
            '[': r'\[',
            ']': r'\]',
            '^': r'\^',
            '"': r'\"',
            '~': r'\~',
            '*': r'\*',
            '?': r'\?',
            ':': r'\:',
            '\\': r'\\',
            '/': r'\/',
            'O': r'\O',
            'R': r'\R',
            'N': r'\N',
            'T': r'\T',
            'A': r'\A',
            'D': r'\D',
        }
    )

    sanitized = query.translate(escape_map)
    return sanitized


def normalize_l2(embedding: list[float]) -> NDArray:
    embedding_array = np.array(embedding)
    norm = np.linalg.norm(embedding_array, 2, axis=0, keepdims=True)
    return np.where(norm == 0, embedding_array, embedding_array / norm)


# Use this instead of asyncio.gather() to bound coroutines
async def semaphore_gather(
    *coroutines: Coroutine,
    max_coroutines: int | None = None,
) -> list[Any]:
    semaphore = asyncio.Semaphore(max_coroutines or DEFAULT_SEMAPHORE_LIMIT)

    async def _wrap_coroutine(coroutine):
        async with semaphore:
            return await coroutine

    return await asyncio.gather(*(_wrap_coroutine(coroutine) for coroutine in coroutines))


def validate_group_id(group_id: str | None) -> bool:
    """
    Validate that a group_id contains only ASCII alphanumeric characters, dashes, and underscores.

    Args:
        group_id: The group_id to validate

    Returns:
        True if valid, False otherwise

    Raises:
        GroupIdValidationError: If group_id contains invalid characters
    """

    # Allow empty string (default case)
    if not group_id:
        return True

    # Check if string contains only ASCII alphanumeric characters, dashes, or underscores
    # Pattern matches: letters (a-z, A-Z), digits (0-9), hyphens (-), and underscores (_)
    if not re.match(r'^[a-zA-Z0-9_-]+$', group_id):
        raise GroupIdValidationError(group_id)

    return True


def validate_group_ids(group_ids: list[str] | None) -> bool:
    """Validate a list of group ids used by search paths."""

    if group_ids is None:
        return True

    for group_id in group_ids:
        validate_group_id(group_id)

    return True


def require_group_id(group_id: str | None) -> str:
    """Validate and return a required group id."""
    if group_id is None or group_id == '':
        raise GroupIdValidationError(group_id)
    validate_group_id(group_id)
    return group_id


def require_group_ids(group_ids: list[str] | None) -> list[str]:
    """Validate and return a non-empty list of required group ids."""
    if not group_ids:
        raise GroupIdValidationError(None)
    for group_id in group_ids:
        require_group_id(group_id)
    return group_ids


def validate_node_labels(node_labels: list[str] | None) -> bool:
    """Validate that node labels are safe to interpolate into Cypher label expressions."""

    if not node_labels:
        return True

    invalid_labels = [
        label for label in node_labels if not SAFE_CYPHER_IDENTIFIER_PATTERN.match(label)
    ]
    if invalid_labels:
        raise NodeLabelValidationError(invalid_labels)

    return True


def validate_excluded_entity_types(
    excluded_entity_types: list[str] | None, entity_types: dict[str, type[BaseModel]] | None = None
) -> bool:
    """
    Validate that excluded entity types are valid type names.

    Args:
        excluded_entity_types: List of entity type names to exclude
        entity_types: Dictionary of available custom entity types

    Returns:
        True if valid

    Raises:
        ValueError: If any excluded type names are invalid
    """
    if not excluded_entity_types:
        return True

    # Build set of available type names
    available_types = {'Entity'}  # Default type is always available
    if entity_types:
        available_types.update(entity_types.keys())

    # Check for invalid type names
    invalid_types = set(excluded_entity_types) - available_types
    if invalid_types:
        raise ValueError(
            f'Invalid excluded entity types: {sorted(invalid_types)}. Available types: {sorted(available_types)}'
        )

    return True
