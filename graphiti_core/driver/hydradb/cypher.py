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

# HydraDB OpenCypher subset helpers.
#
# HydraDB parses a deliberate OpenCypher subset (see hydra-db/hydradb
# cypher-compat.md and USING-HYDRADB.md). The driver stays inside that subset.
# Capabilities the server rejects are raised as HydraDBCapabilityError rather
# than emulated with a different search algorithm.
#
# Limits that shape every query:
#
# - A node id is a non-negative integer and is the upsert key. Graphiti uuids
#   are strings, so vertex_id derives a stable integer. The uuid is also stored.
# - One statement per request. MERGE cannot be followed by SET except in the
#   `UNWIND $rows AS row MERGE (n {id: row.id}) SET n:Label, ...` batch, and
#   that batch sets exactly one label.
# - UNWIND ... MATCH ... SET is rejected, so updates of existing nodes are one
#   MATCH ... SET per node.
# - CREATE of a relationship duplicates on every run. The driver looks the
#   relationship up by uuid and SETs it when it is already there.
# - UNWIND ... CREATE deduplicates on (source, target, type) and would collapse
#   parallel RELATES_TO facts, so entity edges are not written that way.
# - RETURN projects properties and aggregates only. labels(), properties(),
#   startNode(), endNode(), and RETURN * are not used.
# - WHERE is boolean combinations of = <> < > <= >= and STARTS WITH.
#   IN, CONTAINS, ENDS WITH, and IS NULL are rejected.
# - Property values are integers, floats, booleans, and strings. Lists, maps,
#   and datetimes are encoded as strings. Embeddings are JSON strings so
#   load_embeddings can round-trip them. That storage is not a vector index.
# - There is no CREATE INDEX and no db.index.fulltext procedure.
# - Bolt BEGIN / COMMIT / ROLLBACK are rejected. Each statement auto-commits.
#   Variable-length patterns revisit nodes through cycles, so breadth-first
#   search walks one directed hop at a time.

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from graphiti_core.errors import GraphitiError
from graphiti_core.helpers import SAFE_CYPHER_IDENTIFIER_PATTERN

# Admission control rejects batches above 1024 items.
BATCH_LIMIT = 1000

FULLTEXT_UNSUPPORTED = (
    'HydraDB has no fulltext index and rejects CONTAINS, ENDS WITH, and '
    'db.index.fulltext.queryNodes. Fulltext search is not available. '
    'STARTS WITH is prefix-only and is not used as a stand-in for token search.'
)

VECTOR_UNSUPPORTED = (
    'HydraDB has no vector property type, vector index, or cosine function '
    '(vector.similarity.cosine is not accepted). Embeddings are stored as JSON '
    'strings so load_embeddings can round-trip them. Similarity search is not executed.'
)

INDEX_UNSUPPORTED = (
    'HydraDB does not accept CREATE INDEX, CREATE FULLTEXT INDEX, or CALL db.indexes(). '
    'Identity lookup is the integer vertex id, and the planner uses label and property '
    'predicates. build_indices_and_constraints and delete_all_indexes do not send DDL.'
)

NULL_PREDICATE_UNSUPPORTED = (
    'HydraDB rejects IS NULL and IS NOT NULL. Compare the property to a value, '
    'or leave the predicate out.'
)

TRANSACTIONS_UNSUPPORTED = (
    'HydraDB rejects Bolt BEGIN, COMMIT, and ROLLBACK. Each statement auto-commits.'
)


class HydraDBCapabilityError(GraphitiError):
    """Raised when a Graphiti operation needs Cypher HydraDB does not implement."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


def identifier(name: str) -> str:
    """Return ``name`` when it is safe to interpolate as a label, type, or property."""
    if not SAFE_CYPHER_IDENTIFIER_PATTERN.fullmatch(name):
        raise ValueError(f'invalid HydraDB identifier: {name}')
    return name


def vertex_id(uuid: str) -> int:
    """Stable non-negative HydraDB vertex id for a Graphiti uuid.

    The id is the low 63 bits of SHA-256 of the uuid text, so it fits in a
    signed 64-bit integer and does not depend on the uuid version. Two uuids
    that collide under this truncation would alias one vertex. That is called
    out as a limitation; it is not detected at write time.
    """
    digest = hashlib.sha256(uuid.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') & 0x7FFFFFFFFFFFFFFF


def encode_datetime(value: datetime | str | None) -> str:
    """Encode a datetime as a fixed-width UTC string that sorts lexicographically."""
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.strftime('%Y-%m-%dT%H:%M:%S.%f') + '+00:00'


def encode_embedding(values: Sequence[float] | None) -> str:
    """Store an embedding as a JSON string. This is not a vector index."""
    if not values:
        return ''
    return json.dumps([float(item) for item in values])


def decode_embedding(value: Any) -> list[float] | None:
    if value is None or value == '':
        return None
    if isinstance(value, list):
        return [float(item) for item in value]
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [float(item) for item in parsed]
    return None


def encode_string_list(values: Sequence[str] | None) -> str:
    return json.dumps([str(item) for item in (values or [])])


def decode_string_list(value: Any) -> list[str]:
    if value is None or value == '':
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return []


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return encode_datetime(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)


def encode_attributes(attributes: Mapping[str, Any] | None) -> str:
    encoded: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        identifier(str(key))
        encoded[str(key)] = _jsonable(value)
    return json.dumps(encoded)


def decode_attributes(value: Any) -> dict[str, Any]:
    if value is None or value == '':
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    return {}


def chunks(items: Sequence[Any], size: int = BATCH_LIMIT) -> list[list[Any]]:
    if size < 1:
        raise ValueError('chunk size must be positive')
    return [list(items[index : index + size]) for index in range(0, len(items), size)]


def equality_any(expression: str, values: Sequence[Any], prefix: str) -> tuple[str, dict[str, Any]]:
    """``expression = $prefix_0 OR ...`` — HydraDB rejects ``IN`` and list parameters."""
    if not values:
        return 'false', {}
    parts: list[str] = []
    params: dict[str, Any] = {}
    for index, value in enumerate(values):
        key = f'{prefix}_{index}'
        parts.append(f'{expression} = ${key}')
        params[key] = value
    if len(parts) == 1:
        return parts[0], params
    return '(' + ' OR '.join(parts) + ')', params


def node_upsert_query(label: str, fields: Sequence[str]) -> str:
    """Edgeless-node batch. Exactly one label, properties after it, parameter list of maps."""
    identifier(label)
    assignments = ',\n    '.join(f'n.{identifier(field)} = row.{field}' for field in fields)
    return f'UNWIND $rows AS row\nMERGE (n {{id: row.id}})\nSET n:{label},\n    {assignments}'


def node_update_query(label: str, fields: Sequence[str]) -> str:
    """Update one existing node. ``UNWIND MATCH SET`` is rejected, so this is a single node."""
    identifier(label)
    assignments = ',\n    '.join(f'n.{identifier(field)} = ${field}' for field in fields)
    return f'MATCH (n:{label} {{id: $id}})\nSET {assignments}'


def node_extra_label_query(label: str) -> str:
    """Attach one more label to vertices that already have their primary label."""
    identifier(label)
    return f'UNWIND $rows AS row\nMERGE (n {{id: row.id}})\nSET n:{label}'


def node_extra_label_update_query(label: str) -> str:
    """Attach a label without creating a missing vertex."""
    identifier(label)
    return f'MATCH (n {{id: $id}})\nSET n:{label}'


def node_delete_batch_query() -> str:
    return 'UNWIND $rows AS row MATCH (n {id: row.id}) DETACH DELETE n'


def node_delete_by_groups_query(label: str) -> str:
    """Caller supplies ``WHERE`` built with ``equality_any`` — ``IN`` is rejected."""
    identifier(label)
    return f'MATCH (n:{label})\nWHERE {{where}}\nDETACH DELETE n'


def node_read_query(
    label: str,
    fields: Sequence[str],
    *,
    order_by_uuid: bool = False,
    limit: bool = False,
) -> str:
    identifier(label)
    projection = ',\n    '.join(f'n.{identifier(field)} AS {field}' for field in fields)
    query = f'MATCH (n:{label})\nWHERE {{where}}\nRETURN\n    {projection}'
    if order_by_uuid:
        # ORDER BY accepts a projected alias. ``ORDER BY n.uuid`` is not in the subset.
        query += '\nORDER BY uuid DESC'
    if limit:
        query += '\nLIMIT $limit'
    return query


def relationship_create_query(
    rel_type: str,
    fields: Sequence[str],
    *,
    source_label: str | None = None,
    target_label: str | None = None,
) -> str:
    """One-hop directed ``CREATE`` with endpoint ids in the pattern.

    A preceding ``MATCH`` makes the statement a read-then-write, which the
    mutation engine rejects. Re-running a plain ``CREATE`` duplicates the
    relationship, so callers look the uuid up first and ``SET`` when it exists.
    """
    identifier(rel_type)
    source = f'source:{identifier(source_label)}' if source_label else 'source'
    target = f'target:{identifier(target_label)}' if target_label else 'target'
    assignments = ', '.join(f'{identifier(field)}: ${field}' for field in fields)
    return (
        f'CREATE ({source} {{id: $source_id}})'
        f'-[:{rel_type} {{{assignments}}}]->'
        f'({target} {{id: $target_id}})'
    )


def relationship_set_query(rel_type: str, fields: Sequence[str]) -> str:
    identifier(rel_type)
    if not fields:
        raise ValueError('relationship SET needs at least one property')
    assignments = ', '.join(f'e.{identifier(field)} = ${field}' for field in fields)
    return f'MATCH (source)-[e:{rel_type}]->(target)\nWHERE e.uuid = $uuid\nSET {assignments}'


def relationship_remove_query(rel_type: str, fields: Sequence[str]) -> str:
    identifier(rel_type)
    removals = ', '.join(f'e.{identifier(field)}' for field in fields)
    return f'MATCH (source)-[e:{rel_type}]->(target)\nWHERE e.uuid = $uuid\nREMOVE {removals}'


def relationship_delete_query(rel_type: str) -> str:
    identifier(rel_type)
    return f'MATCH ()-[e:{rel_type}]->()\nWHERE {{where}}\nDELETE e'


def relationship_read_query(rel_type: str, fields: Sequence[str], *, limit: bool = False) -> str:
    """Directed read. ``source`` and ``target`` are bound because ``startNode`` is not projected."""
    identifier(rel_type)
    edge_projection = ',\n    '.join(f'e.{identifier(field)} AS {field}' for field in fields)
    query = (
        f'MATCH (source)-[e:{rel_type}]->(target)\n'
        'WHERE {where}\n'
        'RETURN\n'
        '    source.uuid AS source_node_uuid,\n'
        '    target.uuid AS target_node_uuid,\n'
        f'    {edge_projection}'
    )
    if limit:
        query += '\nORDER BY uuid DESC\nLIMIT $limit'
    elif 'uuid' in fields:
        query += '\nORDER BY uuid DESC'
    return query


def fill_where(query: str, where: str) -> str:
    return query.replace('{where}', where)


ENTITY_NODE_FIELDS: tuple[str, ...] = (
    'uuid',
    'name',
    'group_id',
    'summary',
    'created_at',
    'name_embedding',
    'label_names',
    'attributes_json',
)

EPISODE_NODE_FIELDS: tuple[str, ...] = (
    'uuid',
    'name',
    'group_id',
    'source_description',
    'source',
    'content',
    'entity_edges',
    'created_at',
    'valid_at',
    'episode_metadata',
)

COMMUNITY_NODE_FIELDS: tuple[str, ...] = (
    'uuid',
    'name',
    'group_id',
    'summary',
    'created_at',
    'name_embedding',
)

SAGA_NODE_FIELDS: tuple[str, ...] = (
    'uuid',
    'name',
    'group_id',
    'created_at',
    'summary',
    'first_episode_uuid',
    'last_episode_uuid',
    'last_summarized_at',
    'last_summarized_episode_valid_at',
)

# Read back without the embedding blob. Callers load embeddings explicitly.
ENTITY_NODE_READ_FIELDS: tuple[str, ...] = (
    'uuid',
    'name',
    'group_id',
    'created_at',
    'summary',
    'label_names',
    'attributes_json',
)

EPISODE_NODE_READ_FIELDS: tuple[str, ...] = EPISODE_NODE_FIELDS

ENTITY_EDGE_FIELDS: tuple[str, ...] = (
    'uuid',
    'name',
    'group_id',
    'fact',
    'fact_embedding',
    'episodes',
    'created_at',
    'expired_at',
    'valid_at',
    'invalid_at',
    'reference_time',
    'attributes_json',
)

ENTITY_EDGE_READ_FIELDS: tuple[str, ...] = (
    'uuid',
    'name',
    'group_id',
    'fact',
    'episodes',
    'created_at',
    'expired_at',
    'valid_at',
    'invalid_at',
    'reference_time',
    'attributes_json',
)

SIMPLE_EDGE_FIELDS: tuple[str, ...] = ('uuid', 'group_id', 'created_at')

# Dates that may be cleared on update. A missing property is not ``IS NULL``
# (that predicate is rejected); ``REMOVE`` drops it.
OPTIONAL_EDGE_DATES: tuple[str, ...] = (
    'expired_at',
    'valid_at',
    'invalid_at',
    'reference_time',
)
