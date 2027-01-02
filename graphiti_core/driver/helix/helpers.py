"""
Copyright 2026, Zep Software, Inc.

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

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from helixdb import (  # pyright: ignore[reportMissingImports]
    IndexSpec,
    Predicate,
    VectorDistanceMetric,
    define_params,
    g,
    read_batch,
    write_batch,
)

from graphiti_core.edges import EntityEdge
from graphiti_core.helpers import parse_db_date
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodeType, EpisodicNode, SagaNode
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters
from graphiti_core.utils.datetime_utils import ensure_utc

ENTITY_LABEL = 'Entity'
EPISODE_LABEL = 'Episodic'
COMMUNITY_LABEL = 'Community'
SAGA_LABEL = 'Saga'

REL_ENTITY = 'RELATES_TO'
REL_EPISODIC = 'MENTIONS'
REL_COMMUNITY = 'HAS_MEMBER'
REL_HAS_EPISODE = 'HAS_EPISODE'
REL_NEXT_EPISODE = 'NEXT_EPISODE'


def get_helix_client(executor: Any) -> Any:
    """Return the underlying helixdb AsyncClient from a HelixDriver or session."""
    if hasattr(executor, 'client'):
        return executor.client
    if hasattr(executor, '_driver') and hasattr(executor._driver, 'client'):
        return executor._driver.client
    raise TypeError(f'Expected HelixDriver or HelixDriverSession, got {type(executor)!r}')


def get_helix_driver(executor: Any) -> Any:
    """Return the HelixDriver from a driver or session."""
    if hasattr(executor, '_driver'):
        return executor._driver
    return executor


def serialize_dt(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    utc_dt = ensure_utc(dt)
    return utc_dt.isoformat() if utc_dt is not None else None


def deserialize_dt(val: Any) -> datetime | None:
    if val is None or val == '':
        return None
    if isinstance(val, datetime):
        return ensure_utc(val)
    return parse_db_date(str(val))


def serialize_json(val: Any) -> str:
    return json.dumps(val)


def deserialize_json(val: Any, default: Any) -> Any:
    if val is None or val == '':
        return default
    if isinstance(val, str):
        return json.loads(val)
    return val


def to_float_list(val: Any) -> list[float] | None:
    if val is None:
        return None
    if isinstance(val, list):
        return [float(x) for x in val]
    return [float(x) for x in list(val)]


async def run_batch(
    client: Any,
    batch: Any,
    params_schema: Any = None,
    params: dict[str, Any] | None = None,
    *,
    query_name: str = 'graphiti_query',
) -> dict[str, Any]:
    schema = params_schema if params_schema is not None else define_params({})
    req = batch.to_query_request(schema, params or {}, query_name=query_name)
    res = await client.query(req)
    return dict(res) if isinstance(res, Mapping) else {}


async def wait_for_index_receipt(client: Any, receipt: Any, timeout_s: float = 10.0) -> None:
    if not isinstance(receipt, Mapping):
        return
    op_id = receipt.get('operation_id')
    if not op_id:
        return
    deadline = asyncio.get_running_loop().time() + timeout_s
    schema = define_params({})
    while asyncio.get_running_loop().time() < deadline:
        rb = read_batch().var_as('s', g().get_index_operation(op_id)).returning(['s'])
        res = await client.query(rb.to_query_request(schema, {}, query_name='poll_index'))
        status_obj = res.get('s', {}) if isinstance(res, Mapping) else {}
        status = status_obj.get('status') or status_obj.get('kind')
        if status == 'succeeded':
            return
        if status in ('failed', 'aborted'):
            raise RuntimeError(f'HelixDB index operation {op_id} failed: {status_obj}')
        await asyncio.sleep(0.02)


async def ensure_index(driver: Any, spec: IndexSpec, key: str) -> None:
    if key in driver._ensured_indexes:
        return
    wb = write_batch().var_as('idx', g().create_index_if_not_exists(spec)).returning(['idx'])
    res = await run_batch(driver.client, wb, query_name=f'ensure_idx_{key}')
    await wait_for_index_receipt(driver.client, res.get('idx'))
    driver._ensured_indexes.add(key)


async def ensure_vector_index(
    driver: Any,
    label: str,
    prop: str,
    dim: int,
    *,
    is_edge: bool = False,
) -> None:
    if dim <= 0:
        return
    key = f'vec:{int(is_edge)}:{label}:{prop}:{dim}'
    if is_edge:
        spec = IndexSpec.edge_vector(
            label, prop, dim, VectorDistanceMetric.Cosine, tenant_property='group_id'
        )
    else:
        spec = IndexSpec.node_vector(
            label, prop, dim, VectorDistanceMetric.Cosine, tenant_property='group_id'
        )
    await ensure_index(driver, spec, key)


async def ensure_text_index(
    driver: Any,
    label: str,
    prop: str,
    *,
    is_edge: bool = False,
) -> None:
    key = f'txt:{int(is_edge)}:{label}:{prop}'
    if is_edge:
        spec = IndexSpec.edge_text(label, prop, tenant_property='group_id')
    else:
        spec = IndexSpec.node_text(label, prop, tenant_property='group_id')
    await ensure_index(driver, spec, key)


def entity_node_to_props(node: EntityNode) -> dict[str, Any]:
    props: dict[str, Any] = {
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'labels_json': serialize_json(list(node.labels)),
        'created_at': serialize_dt(node.created_at) or '',
        'summary': node.summary or '',
        'attributes_json': serialize_json(node.attributes or {}),
    }
    if node.name_embedding is not None:
        props['name_embedding'] = [float(x) for x in node.name_embedding]
    return props


def props_to_entity_node(props: Mapping[str, Any], *, with_embeddings: bool = False) -> EntityNode:
    labels = deserialize_json(props.get('labels_json'), ['Entity'])
    attributes = deserialize_json(props.get('attributes_json'), {})
    emb = to_float_list(props.get('name_embedding')) if with_embeddings else None
    return EntityNode(
        uuid=str(props['uuid']),
        name=str(props['name']),
        group_id=str(props['group_id']),
        labels=list(labels),
        created_at=deserialize_dt(props.get('created_at')) or datetime.now().astimezone(),
        summary=str(props.get('summary') or ''),
        attributes=dict(attributes),
        name_embedding=emb,
    )


def episode_node_to_props(node: EpisodicNode) -> dict[str, Any]:
    return {
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'labels_json': serialize_json(list(node.labels)),
        'created_at': serialize_dt(node.created_at) or '',
        'source': node.source.value if isinstance(node.source, EpisodeType) else str(node.source),
        'source_description': node.source_description or '',
        'content': node.content or '',
        'valid_at': serialize_dt(node.valid_at) or '',
        'entity_edges_json': serialize_json(list(node.entity_edges or [])),
    }


def props_to_episode_node(props: Mapping[str, Any]) -> EpisodicNode:
    labels = deserialize_json(props.get('labels_json'), ['Episodic'])
    entity_edges = deserialize_json(props.get('entity_edges_json'), [])
    return EpisodicNode(
        uuid=str(props['uuid']),
        name=str(props['name']),
        group_id=str(props['group_id']),
        labels=list(labels),
        created_at=deserialize_dt(props.get('created_at')) or datetime.now().astimezone(),
        source=EpisodeType.from_str(str(props.get('source') or 'text')),
        source_description=str(props.get('source_description') or ''),
        content=str(props.get('content') or ''),
        valid_at=deserialize_dt(props.get('valid_at')) or datetime.now().astimezone(),
        entity_edges=list(entity_edges),
    )


def community_node_to_props(node: CommunityNode) -> dict[str, Any]:
    props: dict[str, Any] = {
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'labels_json': serialize_json(list(node.labels)),
        'created_at': serialize_dt(node.created_at) or '',
        'summary': node.summary or '',
    }
    if node.name_embedding is not None:
        props['name_embedding'] = [float(x) for x in node.name_embedding]
    return props


def props_to_community_node(
    props: Mapping[str, Any], *, with_embeddings: bool = False
) -> CommunityNode:
    labels = deserialize_json(props.get('labels_json'), ['Community'])
    emb = to_float_list(props.get('name_embedding')) if with_embeddings else None
    return CommunityNode(
        uuid=str(props['uuid']),
        name=str(props['name']),
        group_id=str(props['group_id']),
        labels=list(labels),
        created_at=deserialize_dt(props.get('created_at')) or datetime.now().astimezone(),
        summary=str(props.get('summary') or ''),
        name_embedding=emb,
    )


def saga_node_to_props(node: SagaNode) -> dict[str, Any]:
    props: dict[str, Any] = {
        'uuid': node.uuid,
        'name': node.name,
        'group_id': node.group_id,
        'labels_json': serialize_json(list(node.labels)),
        'created_at': serialize_dt(node.created_at) or '',
        'first_episode_uuid': node.first_episode_uuid or '',
        'last_episode_uuid': node.last_episode_uuid or '',
        'summary': node.summary or '',
        'last_summarized_at': serialize_dt(node.last_summarized_at) or '',
        'last_summarized_episode_valid_at': (
            serialize_dt(node.last_summarized_episode_valid_at) or ''
        ),
    }
    return props


def props_to_saga_node(props: Mapping[str, Any]) -> SagaNode:
    labels = deserialize_json(props.get('labels_json'), ['Saga'])
    return SagaNode(
        uuid=str(props['uuid']),
        name=str(props['name']),
        group_id=str(props['group_id']),
        labels=list(labels),
        created_at=deserialize_dt(props.get('created_at')) or datetime.now().astimezone(),
        first_episode_uuid=props.get('first_episode_uuid') or None,
        last_episode_uuid=props.get('last_episode_uuid') or None,
        summary=str(props.get('summary') or ''),
        last_summarized_at=deserialize_dt(props.get('last_summarized_at')),
        last_summarized_episode_valid_at=deserialize_dt(
            props.get('last_summarized_episode_valid_at')
        ),
    )


def entity_edge_to_props(edge: EntityEdge) -> dict[str, Any]:
    props: dict[str, Any] = {
        'uuid': edge.uuid,
        'group_id': edge.group_id,
        'source_node_uuid': edge.source_node_uuid,
        'target_node_uuid': edge.target_node_uuid,
        'created_at': serialize_dt(edge.created_at) or '',
        'name': edge.name,
        'fact': edge.fact,
        'episodes_json': serialize_json(list(edge.episodes or [])),
        'expired_at': serialize_dt(edge.expired_at) or '',
        'valid_at': serialize_dt(edge.valid_at) or '',
        'invalid_at': serialize_dt(edge.invalid_at) or '',
        'attributes_json': serialize_json(edge.attributes or {}),
    }
    if edge.fact_embedding is not None:
        props['fact_embedding'] = [float(x) for x in edge.fact_embedding]
    return props


def props_to_entity_edge(props: Mapping[str, Any], *, with_embeddings: bool = False) -> EntityEdge:
    episodes = deserialize_json(props.get('episodes_json'), [])
    attributes = deserialize_json(props.get('attributes_json'), {})
    emb = to_float_list(props.get('fact_embedding')) if with_embeddings else None
    return EntityEdge(
        uuid=str(props['uuid']),
        group_id=str(props['group_id']),
        source_node_uuid=str(props['source_node_uuid']),
        target_node_uuid=str(props['target_node_uuid']),
        created_at=deserialize_dt(props.get('created_at')) or datetime.now().astimezone(),
        name=str(props['name']),
        fact=str(props['fact']),
        fact_embedding=emb,
        episodes=list(episodes),
        expired_at=deserialize_dt(props.get('expired_at')),
        valid_at=deserialize_dt(props.get('valid_at')),
        invalid_at=deserialize_dt(props.get('invalid_at')),
        attributes=dict(attributes),
    )


def _eval_date_filter_group(value: datetime | None, filters: list[DateFilter]) -> bool:
    for df in filters:
        if df.comparison_operator == ComparisonOperator.is_null:
            if value is not None:
                return False
            continue
        if df.comparison_operator == ComparisonOperator.is_not_null:
            if value is None:
                return False
            continue
        if value is None or df.date is None:
            return False
        target = ensure_utc(df.date)
        val_utc = ensure_utc(value)
        if target is None or val_utc is None:
            return False
        if df.comparison_operator == ComparisonOperator.equals and val_utc != target:
            return False
        if df.comparison_operator == ComparisonOperator.not_equals and val_utc == target:
            return False
        if df.comparison_operator == ComparisonOperator.greater_than and not (val_utc > target):
            return False
        if df.comparison_operator == ComparisonOperator.less_than and not (val_utc < target):
            return False
        if df.comparison_operator == ComparisonOperator.greater_than_equal and not (
            val_utc >= target
        ):
            return False
        if df.comparison_operator == ComparisonOperator.less_than_equal and not (
            val_utc <= target
        ):
            return False
    return True


def _eval_date_filters(value: datetime | None, groups: list[list[DateFilter]] | None) -> bool:
    if not groups:
        return True
    return any(_eval_date_filter_group(value, grp) for grp in groups)


def matches_node_filters(node: EntityNode, search_filter: SearchFilters) -> bool:
    return not search_filter.node_labels or any(
        lbl in node.labels for lbl in search_filter.node_labels
    )


def matches_edge_filters(edge: EntityEdge, search_filter: SearchFilters) -> bool:
    if search_filter.edge_types and edge.name not in search_filter.edge_types:
        return False
    if search_filter.edge_uuids and edge.uuid not in search_filter.edge_uuids:
        return False
    if not _eval_date_filters(edge.valid_at, search_filter.valid_at):
        return False
    if not _eval_date_filters(edge.invalid_at, search_filter.invalid_at):
        return False
    if not _eval_date_filters(edge.created_at, search_filter.created_at):
        return False
    return _eval_date_filters(edge.expired_at, search_filter.expired_at)


def paginate_by_cursor(
    items: list[Any],
    limit: int | None,
    uuid_cursor: str | None,
) -> list[Any]:
    ordered = sorted(items, key=lambda item: item.uuid, reverse=True)
    if uuid_cursor is not None:
        ordered = [item for item in ordered if item.uuid < uuid_cursor]
    if limit is not None:
        ordered = ordered[:limit]
    return ordered


def group_filter_traversal(
    label: str,
    group_ids: Sequence[str] | None = None,
    *,
    is_edge: bool = False,
) -> Any:
    base = g().e_with_label(label) if is_edge else g().n_with_label(label)
    if group_ids is not None and len(group_ids) == 1:
        return base.where(Predicate.eq('group_id', group_ids[0]))
    return base


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))
