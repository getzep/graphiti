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
# Execute HydraDB statements and translate Graphiti records.
#
# Queries are one statement each. Node batches use the edgeless ``UNWIND MERGE SET``
# shape. Relationship writes check for an existing ``uuid`` before ``CREATE``,
# because a bare ``CREATE`` duplicates the edge and the batch ``CREATE`` collapses
# parallel edges of the same type.

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from graphiti_core.driver.hydradb.cypher import (
    BATCH_LIMIT,
    OPTIONAL_EDGE_DATES,
    chunks,
    decode_attributes,
    decode_embedding,
    decode_string_list,
    encode_attributes,
    encode_datetime,
    encode_embedding,
    encode_string_list,
    equality_any,
    fill_where,
    identifier,
    node_delete_batch_query,
    node_delete_by_groups_query,
    node_extra_label_query,
    node_extra_label_update_query,
    node_read_query,
    node_update_query,
    node_upsert_query,
    relationship_create_query,
    relationship_delete_query,
    relationship_read_query,
    relationship_remove_query,
    relationship_set_query,
    vertex_id,
)
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.helpers import parse_db_date
from graphiti_core.nodes import (
    CommunityNode,
    EntityNode,
    EpisodeType,
    EpisodicNode,
    SagaNode,
)
from graphiti_core.utils.datetime_utils import utc_now

logger = logging.getLogger(__name__)

_ENTITY_RECORD_KEYS = frozenset(
    {
        'uuid',
        'name',
        'group_id',
        'summary',
        'created_at',
        'name_embedding',
        'labels',
    }
)


async def execute(
    executor: QueryExecutor,
    query: str,
    tx: Transaction | None = None,
    **params: Any,
) -> list[Any]:
    """Run one statement. ``routing_`` is a Neo4j hint and is not a Cypher parameter."""
    params.pop('routing_', None)
    params.pop('database_', None)
    if tx is not None:
        result = await tx.run(query, **params)
    else:
        result = await executor.execute_query(query, **params)
    if not result:
        return []
    records = result[0]
    return list(records or [])


def _value(record: Any, key: str, default: Any = None) -> Any:
    try:
        value = record[key]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def _created_at(value: Any) -> datetime:
    parsed = parse_db_date(value) if not isinstance(value, datetime) else value
    if parsed is None:
        raise ValueError('HydraDB record is missing created_at')
    return parsed


def _optional_datetime(value: Any) -> datetime | None:
    if value is None or value == '':
        return None
    if isinstance(value, datetime):
        return value
    return parse_db_date(value)


async def _apply_extra_labels(
    executor: QueryExecutor,
    tx: Transaction | None,
    labels_by_id: Mapping[str, list[int]],
    *,
    create: bool,
) -> None:
    for label, ids in labels_by_id.items():
        if create:
            query = node_extra_label_query(label)
            rows = [{'id': vertex} for vertex in ids]
            for chunk in chunks(rows, BATCH_LIMIT):
                await execute(executor, query, tx, rows=chunk)
        else:
            query = node_extra_label_update_query(label)
            for vertex in ids:
                await execute(executor, query, tx, id=vertex)


async def _set_scalar_attributes(
    executor: QueryExecutor,
    tx: Transaction | None,
    label: str,
    vertex: int,
    attributes: Mapping[str, Any],
) -> None:
    """Copy scalar attributes onto real properties so equality filters can see them.

    Lists and maps stay in ``attributes_json`` only. HydraDB properties are scalars.
    """
    params: dict[str, Any] = {'id': vertex}
    names: list[str] = []
    for key, value in attributes.items():
        identifier(str(key))
        # bool is an int subclass and is a legal HydraDB scalar.
        if isinstance(value, (str, int, float)):
            params[str(key)] = value
            names.append(str(key))
        elif isinstance(value, datetime):
            params[str(key)] = encode_datetime(value)
            names.append(str(key))
    if not names:
        return
    assignments = ', '.join(f'n.{name} = ${name}' for name in names)
    query = f'MATCH (n:{identifier(label)} {{id: $id}})\nSET {assignments}'
    await execute(executor, query, tx, **params)


async def upsert_node_rows(
    executor: QueryExecutor,
    tx: Transaction | None,
    label: str,
    rows: list[dict[str, Any]],
    extra_labels: Mapping[str, list[int]] | None = None,
    *,
    create: bool,
) -> None:
    if not rows:
        return
    fields = [key for key in rows[0] if key != 'id']
    if create:
        query = node_upsert_query(label, fields)
        for chunk in chunks(rows, BATCH_LIMIT):
            await execute(executor, query, tx, rows=chunk)
    else:
        query = node_update_query(label, fields)
        for row in rows:
            params = {field: row.get(field, '') for field in fields}
            params['id'] = row['id']
            await execute(executor, query, tx, **params)
    if extra_labels:
        await _apply_extra_labels(executor, tx, extra_labels, create=create)


def _entity_row(record: Mapping[str, Any]) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    uuid = str(record['uuid'])
    labels = [str(label) for label in (record.get('labels') or ['Entity']) if label]
    if 'Entity' not in labels:
        labels = ['Entity', *labels]
    for label in labels:
        identifier(label)
    attributes = {
        str(key): value for key, value in record.items() if key not in _ENTITY_RECORD_KEYS
    }
    created = record.get('created_at') or utc_now()
    row = {
        'id': vertex_id(uuid),
        'uuid': uuid,
        'name': record.get('name') or '',
        'group_id': record.get('group_id') or '',
        'summary': record.get('summary') or '',
        'created_at': encode_datetime(created),
        'name_embedding': encode_embedding(record.get('name_embedding')),
        'label_names': encode_string_list(labels),
        'attributes_json': encode_attributes(attributes),
    }
    return row, labels, attributes


async def write_entity_records(
    executor: QueryExecutor,
    records: Sequence[Mapping[str, Any]],
    tx: Transaction | None = None,
    *,
    create: bool,
) -> None:
    rows: list[dict[str, Any]] = []
    extra: dict[str, list[int]] = {}
    attributes_for: list[tuple[int, dict[str, Any]]] = []
    for record in records:
        row, labels, attributes = _entity_row(record)
        rows.append(row)
        for label in labels:
            if label != 'Entity':
                extra.setdefault(label, []).append(row['id'])
        if attributes:
            attributes_for.append((row['id'], attributes))
    await upsert_node_rows(executor, tx, 'Entity', rows, extra, create=create)
    for vertex, attributes in attributes_for:
        await _set_scalar_attributes(executor, tx, 'Entity', vertex, attributes)


def entity_record_from_node(node: EntityNode) -> dict[str, Any]:
    record: dict[str, Any] = {
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'summary': node.summary,
        'created_at': node.created_at,
        'name_embedding': node.name_embedding,
        'labels': list(dict.fromkeys([*node.labels, 'Entity'])),
    }
    for key, value in (node.attributes or {}).items():
        if key not in record:
            record[key] = value
    return record


def entity_from_record(record: Any) -> EntityNode:
    labels = decode_string_list(_value(record, 'label_names', '[]'))
    if 'Entity' not in labels:
        labels.append('Entity')
    embedding = decode_embedding(_value(record, 'name_embedding'))
    return EntityNode(
        uuid=str(_value(record, 'uuid')),
        name=str(_value(record, 'name') or ''),
        group_id=str(_value(record, 'group_id') or ''),
        labels=labels,
        created_at=_created_at(_value(record, 'created_at')),
        summary=str(_value(record, 'summary') or ''),
        attributes=decode_attributes(_value(record, 'attributes_json')),
        name_embedding=embedding,
    )


async def read_nodes_by_uuids(
    executor: QueryExecutor,
    label: str,
    uuids: Sequence[str],
    fields: Sequence[str],
) -> list[Any]:
    if not uuids:
        return []
    found: list[Any] = []
    query = node_read_query(label, fields)
    for chunk in chunks(list(uuids), 64):
        where, params = equality_any('n.uuid', chunk, 'uuid')
        found.extend(await execute(executor, fill_where(query, where), **params))
    return found


async def read_nodes_by_groups(
    executor: QueryExecutor,
    label: str,
    group_ids: Sequence[str],
    fields: Sequence[str],
    *,
    limit: int | None = None,
    uuid_cursor: str | None = None,
) -> list[Any]:
    if not group_ids:
        return []
    where, params = equality_any('n.group_id', list(group_ids), 'group')
    if uuid_cursor:
        where = f'{where} AND n.uuid < $cursor'
        params['cursor'] = uuid_cursor
    query = node_read_query(label, fields, order_by_uuid=True, limit=limit is not None)
    if limit is not None:
        params['limit'] = limit
    return await execute(executor, fill_where(query, where), **params)


async def delete_vertices(
    executor: QueryExecutor,
    tx: Transaction | None,
    uuids: Sequence[str],
) -> None:
    if not uuids:
        return
    rows = [{'id': vertex_id(uuid)} for uuid in uuids]
    query = node_delete_batch_query()
    for chunk in chunks(rows, BATCH_LIMIT):
        await execute(executor, query, tx, rows=chunk)


async def delete_label_by_groups(
    executor: QueryExecutor,
    tx: Transaction | None,
    label: str,
    group_ids: Sequence[str],
) -> None:
    if not group_ids:
        return
    where, params = equality_any('n.group_id', list(group_ids), 'group')
    query = fill_where(node_delete_by_groups_query(label), where)
    await execute(executor, query, tx, **params)


async def delete_all_of_label(
    executor: QueryExecutor,
    tx: Transaction | None,
    label: str,
) -> None:
    # A label anchor is required. ``MATCH (n) DETACH DELETE n`` is rejected.
    await execute(executor, f'MATCH (n:{identifier(label)}) DETACH DELETE n', tx)


def _episode_row(record: Mapping[str, Any]) -> dict[str, Any]:
    uuid = str(record['uuid'])
    source = record.get('source')
    source_value = getattr(source, 'value', None)
    source_text = source_value if isinstance(source_value, str) else str(source or '')
    metadata = record.get('episode_metadata')
    return {
        'id': vertex_id(uuid),
        'uuid': uuid,
        'name': record.get('name') or '',
        'group_id': record.get('group_id') or '',
        'source_description': record.get('source_description') or '',
        'source': source_text,
        'content': record.get('content') or '',
        'entity_edges': encode_string_list(record.get('entity_edges') or []),
        'created_at': encode_datetime(record.get('created_at') or utc_now()),
        'valid_at': encode_datetime(record.get('valid_at') or utc_now()),
        'episode_metadata': encode_attributes(metadata) if isinstance(metadata, Mapping) else '',
    }


async def write_episode_records(
    executor: QueryExecutor,
    records: Sequence[Mapping[str, Any]],
    tx: Transaction | None = None,
    *,
    create: bool,
) -> None:
    rows = [_episode_row(record) for record in records]
    await upsert_node_rows(executor, tx, 'Episodic', rows, create=create)


def episode_from_record(record: Any) -> EpisodicNode:
    metadata_raw = _value(record, 'episode_metadata')
    metadata = decode_attributes(metadata_raw) if metadata_raw else None
    return EpisodicNode(
        uuid=str(_value(record, 'uuid')),
        name=str(_value(record, 'name') or ''),
        group_id=str(_value(record, 'group_id') or ''),
        source=EpisodeType.from_str(str(_value(record, 'source') or 'text')),
        source_description=str(_value(record, 'source_description') or ''),
        content=str(_value(record, 'content') or ''),
        created_at=_created_at(_value(record, 'created_at')),
        valid_at=_created_at(_value(record, 'valid_at')),
        entity_edges=decode_string_list(_value(record, 'entity_edges', '[]')),
        episode_metadata=metadata or None,
    )


def _community_row(node: CommunityNode) -> dict[str, Any]:
    return {
        'id': vertex_id(node.uuid),
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'summary': node.summary,
        'created_at': encode_datetime(node.created_at),
        'name_embedding': encode_embedding(node.name_embedding),
    }


async def write_community_nodes(
    executor: QueryExecutor,
    nodes: Sequence[CommunityNode],
    tx: Transaction | None = None,
    *,
    create: bool,
) -> None:
    await upsert_node_rows(
        executor, tx, 'Community', [_community_row(node) for node in nodes], create=create
    )


def community_from_record(record: Any) -> CommunityNode:
    return CommunityNode(
        uuid=str(_value(record, 'uuid')),
        name=str(_value(record, 'name') or ''),
        group_id=str(_value(record, 'group_id') or ''),
        summary=str(_value(record, 'summary') or ''),
        created_at=_created_at(_value(record, 'created_at')),
        name_embedding=decode_embedding(_value(record, 'name_embedding')),
    )


def _saga_row(node: SagaNode) -> dict[str, Any]:
    return {
        'id': vertex_id(node.uuid),
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'created_at': encode_datetime(node.created_at),
        'summary': node.summary or '',
        'first_episode_uuid': node.first_episode_uuid or '',
        'last_episode_uuid': node.last_episode_uuid or '',
        'last_summarized_at': encode_datetime(node.last_summarized_at),
        'last_summarized_episode_valid_at': encode_datetime(node.last_summarized_episode_valid_at),
    }


async def write_saga_nodes(
    executor: QueryExecutor,
    nodes: Sequence[SagaNode],
    tx: Transaction | None = None,
    *,
    create: bool,
) -> None:
    await upsert_node_rows(executor, tx, 'Saga', [_saga_row(node) for node in nodes], create=create)


def saga_from_record(record: Any) -> SagaNode:
    return SagaNode(
        uuid=str(_value(record, 'uuid')),
        name=str(_value(record, 'name') or ''),
        group_id=str(_value(record, 'group_id') or ''),
        created_at=_created_at(_value(record, 'created_at')),
        summary=str(_value(record, 'summary') or ''),
        first_episode_uuid=_value(record, 'first_episode_uuid') or None,
        last_episode_uuid=_value(record, 'last_episode_uuid') or None,
        last_summarized_at=_optional_datetime(_value(record, 'last_summarized_at')),
        last_summarized_episode_valid_at=_optional_datetime(
            _value(record, 'last_summarized_episode_valid_at')
        ),
    )


def _edge_params(
    record: Mapping[str, Any],
    fields: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    """Scalar parameters for a relationship write, plus optional dates that are absent."""
    params: dict[str, Any] = {
        'source_id': vertex_id(str(record['source_node_uuid'])),
        'target_id': vertex_id(str(record['target_node_uuid'])),
        'uuid': str(record['uuid']),
    }
    absent: list[str] = []
    for field in fields:
        if field == 'uuid':
            continue
        if field in OPTIONAL_EDGE_DATES:
            raw = record.get(field)
            if raw is None or raw == '':
                absent.append(field)
                continue
            params[field] = encode_datetime(raw)
            continue
        if field == 'episodes':
            params[field] = encode_string_list(record.get('episodes') or [])
            continue
        if field == 'fact_embedding':
            params[field] = encode_embedding(record.get('fact_embedding'))
            continue
        if field == 'attributes_json':
            attributes = {
                str(key): value
                for key, value in record.items()
                if key not in _EDGE_RECORD_KEYS and key not in ('source_uuid', 'target_uuid')
            }
            params[field] = encode_attributes(attributes)
            continue
        if field == 'created_at':
            params[field] = encode_datetime(record.get('created_at') or utc_now())
            continue
        value = record.get(field)
        params[field] = '' if value is None else value
    return params, absent


_EDGE_RECORD_KEYS = frozenset(
    {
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
        'source_node_uuid',
        'target_node_uuid',
        'source_uuid',
        'target_uuid',
    }
)


def entity_edge_record(edge: EntityEdge) -> dict[str, Any]:
    record: dict[str, Any] = {
        'uuid': edge.uuid,
        'source_node_uuid': edge.source_node_uuid,
        'target_node_uuid': edge.target_node_uuid,
        'name': edge.name,
        'fact': edge.fact,
        'group_id': edge.group_id,
        'episodes': edge.episodes,
        'created_at': edge.created_at,
        'expired_at': edge.expired_at,
        'valid_at': edge.valid_at,
        'invalid_at': edge.invalid_at,
        'reference_time': edge.reference_time,
        'fact_embedding': edge.fact_embedding,
    }
    for key, value in (edge.attributes or {}).items():
        if key not in record:
            record[key] = value
    return record


def simple_edge_record(edge: EpisodicEdge | CommunityEdge | HasEpisodeEdge | NextEpisodeEdge):
    return {
        'uuid': edge.uuid,
        'source_node_uuid': edge.source_node_uuid,
        'target_node_uuid': edge.target_node_uuid,
        'group_id': edge.group_id,
        'created_at': edge.created_at,
    }


async def relationship_exists(
    executor: QueryExecutor,
    tx: Transaction | None,
    rel_type: str,
    uuid: str,
) -> bool:
    query = (
        f'MATCH ()-[e:{identifier(rel_type)}]->()\n'
        'WHERE e.uuid = $uuid\n'
        'RETURN e.uuid AS uuid\n'
        'LIMIT 1'
    )
    records = await execute(executor, query, tx, uuid=uuid)
    return len(records) > 0


async def write_relationship(
    executor: QueryExecutor,
    tx: Transaction | None,
    rel_type: str,
    record: Mapping[str, Any],
    fields: Sequence[str],
    *,
    create: bool,
    source_label: str | None = None,
    target_label: str | None = None,
) -> None:
    params, absent = _edge_params(record, fields)
    present = [field for field in fields if field == 'uuid' or field in params]
    # uuid is matched, not necessarily SET. Keep it in the property map for CREATE.
    exists = await relationship_exists(executor, tx, rel_type, str(record['uuid']))
    if exists:
        set_fields = [field for field in present if field != 'uuid']
        if set_fields:
            set_params = {field: params[field] for field in set_fields}
            set_params['uuid'] = params['uuid']
            await execute(
                executor,
                relationship_set_query(rel_type, set_fields),
                tx,
                **set_params,
            )
        if absent:
            await execute(
                executor,
                relationship_remove_query(rel_type, absent),
                tx,
                uuid=params['uuid'],
            )
        return
    if not create:
        return
    create_fields = [field for field in present if field not in absent]
    create_params = {
        'source_id': params['source_id'],
        'target_id': params['target_id'],
    }
    create_params.update({field: params[field] for field in create_fields})
    await execute(
        executor,
        relationship_create_query(
            rel_type,
            create_fields,
            source_label=source_label,
            target_label=target_label,
        ),
        tx,
        **create_params,
    )


async def delete_relationships(
    executor: QueryExecutor,
    tx: Transaction | None,
    rel_type: str,
    uuids: Sequence[str],
) -> None:
    if not uuids:
        return
    query = relationship_delete_query(rel_type)
    for chunk in chunks(list(uuids), 64):
        where, params = equality_any('e.uuid', chunk, 'uuid')
        await execute(executor, fill_where(query, where), tx, **params)


async def read_relationships(
    executor: QueryExecutor,
    rel_type: str,
    fields: Sequence[str],
    where: str,
    params: Mapping[str, Any],
    *,
    limit: int | None = None,
) -> list[Any]:
    query = relationship_read_query(rel_type, fields, limit=limit is not None)
    bound = dict(params)
    if limit is not None:
        bound['limit'] = limit
    return await execute(executor, fill_where(query, where), **bound)


def entity_edge_from_record(record: Any) -> EntityEdge:
    return EntityEdge(
        uuid=str(_value(record, 'uuid')),
        source_node_uuid=str(_value(record, 'source_node_uuid')),
        target_node_uuid=str(_value(record, 'target_node_uuid')),
        name=str(_value(record, 'name') or ''),
        fact=str(_value(record, 'fact') or ''),
        group_id=str(_value(record, 'group_id') or ''),
        episodes=decode_string_list(_value(record, 'episodes', '[]')),
        created_at=_created_at(_value(record, 'created_at')),
        expired_at=_optional_datetime(_value(record, 'expired_at')),
        valid_at=_optional_datetime(_value(record, 'valid_at')),
        invalid_at=_optional_datetime(_value(record, 'invalid_at')),
        reference_time=_optional_datetime(_value(record, 'reference_time')),
        attributes=decode_attributes(_value(record, 'attributes_json')),
        fact_embedding=decode_embedding(_value(record, 'fact_embedding')),
    )


def episodic_edge_from_record(record: Any) -> EpisodicEdge:
    return EpisodicEdge(
        uuid=str(_value(record, 'uuid')),
        group_id=str(_value(record, 'group_id') or ''),
        source_node_uuid=str(_value(record, 'source_node_uuid')),
        target_node_uuid=str(_value(record, 'target_node_uuid')),
        created_at=_created_at(_value(record, 'created_at')),
    )


def community_edge_from_record(record: Any) -> CommunityEdge:
    return CommunityEdge(
        uuid=str(_value(record, 'uuid')),
        group_id=str(_value(record, 'group_id') or ''),
        source_node_uuid=str(_value(record, 'source_node_uuid')),
        target_node_uuid=str(_value(record, 'target_node_uuid')),
        created_at=_created_at(_value(record, 'created_at')),
    )


def has_episode_edge_from_record(record: Any) -> HasEpisodeEdge:
    return HasEpisodeEdge(
        uuid=str(_value(record, 'uuid')),
        group_id=str(_value(record, 'group_id') or ''),
        source_node_uuid=str(_value(record, 'source_node_uuid')),
        target_node_uuid=str(_value(record, 'target_node_uuid')),
        created_at=_created_at(_value(record, 'created_at')),
    )


def next_episode_edge_from_record(record: Any) -> NextEpisodeEdge:
    return NextEpisodeEdge(
        uuid=str(_value(record, 'uuid')),
        group_id=str(_value(record, 'group_id') or ''),
        source_node_uuid=str(_value(record, 'source_node_uuid')),
        target_node_uuid=str(_value(record, 'target_node_uuid')),
        created_at=_created_at(_value(record, 'created_at')),
    )


def require_node(records: list[Any], uuid: str, parser):
    if not records:
        raise NodeNotFoundError(uuid)
    return parser(records[0])


def require_edge(records: list[Any], uuid: str, parser):
    if not records:
        raise EdgeNotFoundError(uuid)
    return parser(records[0])
