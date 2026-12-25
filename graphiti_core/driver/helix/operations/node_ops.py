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

import logging
from datetime import datetime
from typing import Any, Generic, TypeVar

from helixdb import Predicate, g, read_batch, write_batch  # pyright: ignore[reportMissingImports]

from graphiti_core.driver.helix.helpers import (
    COMMUNITY_LABEL,
    ENTITY_LABEL,
    EPISODE_LABEL,
    REL_EPISODIC,
    REL_HAS_EPISODE,
    SAGA_LABEL,
    community_node_to_props,
    deserialize_dt,
    ensure_vector_index,
    entity_node_to_props,
    episode_node_to_props,
    get_helix_client,
    get_helix_driver,
    paginate_by_cursor,
    props_to_community_node,
    props_to_entity_node,
    props_to_episode_node,
    props_to_saga_node,
    run_batch,
    saga_node_to_props,
    to_float_list,
)
from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
from graphiti_core.driver.operations.entity_node_ops import (
    EntityNodeOperations,
    validate_attribute_lookup,
)
from graphiti_core.driver.operations.episode_node_ops import EpisodeNodeOperations
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import (
    NODE_DEDUP_CANDIDATE_LIMIT,
    CommunityNode,
    EntityNode,
    EpisodicNode,
    SagaNode,
)

logger = logging.getLogger(__name__)

NodeT = TypeVar('NodeT', EntityNode, EpisodicNode, CommunityNode, SagaNode)


class _HelixNodeOperationsBase(Generic[NodeT]):
    label: str

    def _to_props(self, node: NodeT) -> dict[str, Any]:
        raise NotImplementedError

    def _from_props(self, props: dict[str, Any], *, with_embeddings: bool = False) -> NodeT:
        raise NotImplementedError

    async def _maybe_ensure_vector_index(self, executor: QueryExecutor, node: NodeT) -> None:
        return None

    async def _upsert_nodes(self, executor: QueryExecutor, nodes: list[NodeT]) -> None:
        if not nodes:
            return
        client = get_helix_client(executor)
        for node in nodes:
            await self._maybe_ensure_vector_index(executor, node)

        # Check which nodes already exist so we update in-place (preserving edges)
        existing_by_key: set[tuple[str, str]] = set()
        rb = read_batch()
        for idx, node in enumerate(nodes):
            rb = rb.var_as(
                f'n_{idx}',
                g()
                .n_with_label(self.label)
                .where(Predicate.eq('uuid', node.uuid))
                .where(Predicate.eq('group_id', node.group_id))
                .value_map(['uuid', 'group_id']),
            )
        rb = rb.returning([f'n_{idx}' for idx in range(len(nodes))])
        found = await run_batch(client, rb, query_name=f'check_{self.label}')
        for idx, node in enumerate(nodes):
            if found.get(f'n_{idx}'):
                existing_by_key.add((node.uuid, node.group_id))

        wb = write_batch()
        ret_vars: list[str] = []
        for idx, node in enumerate(nodes):
            props = self._to_props(node)
            var_name = f'w_{idx}'
            ret_vars.append(var_name)
            if (node.uuid, node.group_id) in existing_by_key:
                trav = (
                    g()
                    .n_with_label(self.label)
                    .where(Predicate.eq('uuid', node.uuid))
                    .where(Predicate.eq('group_id', node.group_id))
                )
                for k, v in props.items():
                    trav = trav.set_property(k, v)
                wb = wb.var_as(var_name, trav.value_map(['uuid']))
            else:
                wb = wb.var_as(var_name, g().add_n(self.label, props).value_map(['uuid']))
        await run_batch(client, wb.returning(ret_vars), query_name=f'save_{self.label}')

    async def save(
        self,
        executor: QueryExecutor,
        node: NodeT,
        tx: Transaction | None = None,
    ) -> None:
        await self._upsert_nodes(executor, [node])

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[NodeT],
        tx: Transaction | None = None,
    ) -> None:
        await self._upsert_nodes(executor, nodes)

    async def delete(
        self,
        executor: QueryExecutor,
        node: NodeT,
        tx: Transaction | None = None,
    ) -> None:
        await self.delete_by_uuids(executor, [node.uuid], node.group_id, tx=tx)

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        if not uuids:
            return
        client = get_helix_client(executor)
        for start in range(0, len(uuids), batch_size):
            chunk = uuids[start : start + batch_size]
            wb = write_batch()
            vars_out: list[str] = []
            for idx, uid in enumerate(chunk):
                v = f'd_{idx}'
                vars_out.append(v)
                wb = wb.var_as(
                    v,
                    g()
                    .n_with_label(self.label)
                    .where(Predicate.eq('uuid', uid))
                    .where(Predicate.eq('group_id', group_id))
                    .drop(),
                )
            await run_batch(client, wb.returning(vars_out), query_name=f'del_{self.label}')

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        client = get_helix_client(executor)
        wb = write_batch().var_as(
            'd',
            g().n_with_label(self.label).where(Predicate.eq('group_id', group_id)).drop(),
        )
        await run_batch(client, wb.returning(['d']), query_name=f'del_group_{self.label}')

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
        group_id: str,
    ) -> NodeT:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'n',
                g()
                .n_with_label(self.label)
                .where(Predicate.eq('uuid', uuid))
                .where(Predicate.eq('group_id', group_id))
                .value_map(),
            )
            .returning(['n'])
        )
        res = await run_batch(client, rb, query_name=f'get_{self.label}')
        rows = res.get('n') or []
        if not rows:
            raise NodeNotFoundError(uuid)
        return self._from_props(rows[0], with_embeddings=False)

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[NodeT]:
        if not uuids:
            return []
        client = get_helix_client(executor)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, uid in enumerate(uuids):
            v = f'n_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .n_with_label(self.label)
                .where(Predicate.eq('uuid', uid))
                .where(Predicate.eq('group_id', group_id))
                .value_map(),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name=f'gets_{self.label}')
        nodes: list[NodeT] = []
        for v in vars_out:
            for row in res.get(v) or []:
                nodes.append(self._from_props(row, with_embeddings=False))
        return nodes

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[NodeT]:
        if not group_ids:
            return []
        client = get_helix_client(executor)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, gid in enumerate(dict.fromkeys(group_ids)):
            v = f'g_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g().n_with_label(self.label).where(Predicate.eq('group_id', gid)).value_map(),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name=f'group_{self.label}')
        items: list[NodeT] = []
        for v in vars_out:
            for row in res.get(v) or []:
                items.append(self._from_props(row, with_embeddings=with_embeddings))
        return paginate_by_cursor(items, limit, uuid_cursor)


class HelixEntityNodeOperations(_HelixNodeOperationsBase[EntityNode], EntityNodeOperations):
    label = ENTITY_LABEL

    def _to_props(self, node: EntityNode) -> dict[str, Any]:
        return entity_node_to_props(node)

    def _from_props(self, props: dict[str, Any], *, with_embeddings: bool = False) -> EntityNode:
        return props_to_entity_node(props, with_embeddings=with_embeddings)

    async def _maybe_ensure_vector_index(self, executor: QueryExecutor, node: EntityNode) -> None:
        if node.name_embedding:
            driver = get_helix_driver(executor)
            await ensure_vector_index(
                driver, ENTITY_LABEL, 'name_embedding', len(node.name_embedding)
            )

    async def get_by_names(
        self,
        executor: QueryExecutor,  # type: ignore[override]
        names: list[str],
        group_ids: list[str],
    ) -> list[EntityNode]:
        if not names or not group_ids:
            return []
        name_set = {n for n in names if n}
        gid_list = sorted({g_id for g_id in group_ids if g_id})
        if not name_set or not gid_list:
            return []
        nodes = await self.get_by_group_ids(executor, gid_list)
        return [n for n in nodes if n.name in name_set]

    async def get_by_attribute_values(
        self,
        executor: QueryExecutor,  # type: ignore[override]
        group_id: str,
        attributes: dict[str, Any],
        labels: list[str] | None = None,
        limit: int = NODE_DEDUP_CANDIDATE_LIMIT,
    ) -> list[EntityNode]:
        if not attributes:
            return []
        validate_attribute_lookup(attributes, labels)
        required_labels = [lbl for lbl in (labels or []) if lbl != ENTITY_LABEL]
        candidates = await self.get_by_group_ids(executor, [group_id])
        matched: list[EntityNode] = []
        for node in candidates:
            if required_labels and not all(lbl in node.labels for lbl in required_labels):
                continue
            if all(node.attributes.get(k) == v for k, v in attributes.items()):
                matched.append(node)
                if len(matched) >= limit:
                    break
        return matched

    async def get_episode_mention_count(
        self,
        executor: QueryExecutor,
        node_uuid: str,
        group_id: str,
    ) -> int:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'eps',
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', node_uuid))
                .where(Predicate.eq('group_id', group_id))
                .in_(REL_EPISODIC)
                .where(Predicate.eq('group_id', group_id))
                .value_map(['uuid']),
            )
            .returning(['eps'])
        )
        res = await run_batch(client, rb, query_name='entity_mention_count')
        return len(res.get('eps') or [])

    async def load_embeddings(
        self,
        executor: QueryExecutor,
        node: EntityNode,
        group_id: str,
    ) -> None:
        await self.load_embeddings_bulk(executor, [node], group_id)

    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
        group_id: str,
    ) -> None:
        if not nodes:
            return
        client = get_helix_client(executor)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, node in enumerate(nodes):
            v = f'e_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', node.uuid))
                .where(Predicate.eq('group_id', group_id))
                .value_map(['uuid', 'name_embedding']),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name='load_entity_embs')
        emb_by_uuid: dict[str, list[float] | None] = {}
        for v in vars_out:
            for row in res.get(v) or []:
                emb_by_uuid[str(row['uuid'])] = to_float_list(row.get('name_embedding'))
        for node in nodes:
            if node.uuid in emb_by_uuid:
                node.name_embedding = emb_by_uuid[node.uuid]


class HelixEpisodeNodeOperations(_HelixNodeOperationsBase[EpisodicNode], EpisodeNodeOperations):
    label = EPISODE_LABEL

    def _to_props(self, node: EpisodicNode) -> dict[str, Any]:
        return episode_node_to_props(node)

    def _from_props(self, props: dict[str, Any], *, with_embeddings: bool = False) -> EpisodicNode:
        return props_to_episode_node(props)

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EpisodicNode]:
        return await _HelixNodeOperationsBase.get_by_group_ids(
            self, executor, group_ids, limit=limit, uuid_cursor=uuid_cursor, with_embeddings=False
        )

    async def get_by_entity_node_uuid(
        self,
        executor: QueryExecutor,
        entity_node_uuid: str,
        group_id: str,
    ) -> list[EpisodicNode]:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'eps',
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', entity_node_uuid))
                .where(Predicate.eq('group_id', group_id))
                .in_(REL_EPISODIC)
                .where(Predicate.eq('group_id', group_id))
                .value_map(),
            )
            .returning(['eps'])
        )
        res = await run_batch(client, rb, query_name='episodes_by_entity')
        return [props_to_episode_node(row) for row in (res.get('eps') or [])]

    async def retrieve_episodes(
        self,
        executor: QueryExecutor,
        reference_time: datetime,
        last_n: int = 3,
        source: str | None = None,
        saga: str | None = None,
        *,
        group_ids: list[str],
    ) -> list[EpisodicNode]:
        if not group_ids:
            return []
        client = get_helix_client(executor)
        if saga is not None:
            rb = read_batch()
            vars_out: list[str] = []
            for idx, gid in enumerate(dict.fromkeys(group_ids)):
                v = f's_{idx}'
                vars_out.append(v)
                rb = rb.var_as(
                    v,
                    g()
                    .n_with_label(SAGA_LABEL)
                    .where(Predicate.eq('name', saga))
                    .where(Predicate.eq('group_id', gid))
                    .out(REL_HAS_EPISODE)
                    .where(Predicate.eq('group_id', gid))
                    .value_map(),
                )
            res = await run_batch(client, rb.returning(vars_out), query_name='retrieve_saga_eps')
            candidates: list[EpisodicNode] = []
            for v in vars_out:
                for row in res.get(v) or []:
                    candidates.append(props_to_episode_node(row))
        else:
            candidates = await self.get_by_group_ids(executor, group_ids)

        ref_utc = deserialize_dt(reference_time)
        filtered: list[EpisodicNode] = []
        for ep in candidates:
            if source is not None and ep.source.value != source:
                continue
            if ref_utc is not None and ep.valid_at is not None and ep.valid_at > ref_utc:
                continue
            filtered.append(ep)

        filtered.sort(key=lambda e: e.valid_at or e.created_at, reverse=True)
        selected = filtered[:last_n]
        selected.reverse()
        return selected


class HelixCommunityNodeOperations(
    _HelixNodeOperationsBase[CommunityNode], CommunityNodeOperations
):
    label = COMMUNITY_LABEL

    def _to_props(self, node: CommunityNode) -> dict[str, Any]:
        return community_node_to_props(node)

    def _from_props(
        self, props: dict[str, Any], *, with_embeddings: bool = False
    ) -> CommunityNode:
        return props_to_community_node(props, with_embeddings=with_embeddings)

    async def _maybe_ensure_vector_index(
        self, executor: QueryExecutor, node: CommunityNode
    ) -> None:
        if node.name_embedding:
            driver = get_helix_driver(executor)
            await ensure_vector_index(
                driver, COMMUNITY_LABEL, 'name_embedding', len(node.name_embedding)
            )

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[CommunityNode]:
        return await _HelixNodeOperationsBase.get_by_group_ids(
            self, executor, group_ids, limit=limit, uuid_cursor=uuid_cursor, with_embeddings=False
        )

    async def load_name_embedding(
        self,
        executor: QueryExecutor,
        node: CommunityNode,
        group_id: str,
    ) -> None:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'c',
                g()
                .n_with_label(COMMUNITY_LABEL)
                .where(Predicate.eq('uuid', node.uuid))
                .where(Predicate.eq('group_id', group_id))
                .value_map(['name_embedding']),
            )
            .returning(['c'])
        )
        res = await run_batch(client, rb, query_name='load_comm_emb')
        rows = res.get('c') or []
        if rows:
            node.name_embedding = to_float_list(rows[0].get('name_embedding'))


class HelixSagaNodeOperations(_HelixNodeOperationsBase[SagaNode], SagaNodeOperations):
    label = SAGA_LABEL

    def _to_props(self, node: SagaNode) -> dict[str, Any]:
        return saga_node_to_props(node)

    def _from_props(self, props: dict[str, Any], *, with_embeddings: bool = False) -> SagaNode:
        return props_to_saga_node(props)

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[SagaNode]:
        return await super().get_by_group_ids(
            executor, group_ids, limit=limit, uuid_cursor=uuid_cursor, with_embeddings=False
        )

    async def get_by_name(
        self,
        executor: QueryExecutor,
        name: str,
        group_id: str,
    ) -> SagaNode | None:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                's',
                g()
                .n_with_label(SAGA_LABEL)
                .where(Predicate.eq('name', name))
                .where(Predicate.eq('group_id', group_id))
                .value_map(),
            )
            .returning(['s'])
        )
        res = await run_batch(client, rb, query_name='saga_by_name')
        rows = res.get('s') or []
        if not rows:
            return None
        return props_to_saga_node(rows[0])

    async def get_previous_episode_uuid(
        self,
        executor: QueryExecutor,
        saga_uuid: str,
        current_episode_uuid: str,
        group_id: str,
    ) -> str | None:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'eps',
                g()
                .n_with_label(SAGA_LABEL)
                .where(Predicate.eq('uuid', saga_uuid))
                .where(Predicate.eq('group_id', group_id))
                .out(REL_HAS_EPISODE)
                .where(Predicate.eq('group_id', group_id))
                .value_map(['uuid', 'valid_at', 'created_at']),
            )
            .returning(['eps'])
        )
        res = await run_batch(client, rb, query_name='saga_prev_ep')
        episodes = [
            row
            for row in (res.get('eps') or [])
            if str(row.get('uuid')) != current_episode_uuid
        ]
        if not episodes:
            return None
        episodes.sort(
            key=lambda r: (
                deserialize_dt(r.get('valid_at')) or datetime.min.replace(tzinfo=None),
                deserialize_dt(r.get('created_at')) or datetime.min.replace(tzinfo=None),
            ),
            reverse=True,
        )
        return str(episodes[0]['uuid'])

    async def get_episodes_for_summary(
        self,
        executor: QueryExecutor,
        saga_uuid: str,
        group_id: str,
        since: datetime | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'eps',
                g()
                .n_with_label(SAGA_LABEL)
                .where(Predicate.eq('uuid', saga_uuid))
                .where(Predicate.eq('group_id', group_id))
                .out(REL_HAS_EPISODE)
                .where(Predicate.eq('group_id', group_id))
                .value_map(['content', 'valid_at', 'created_at']),
            )
            .returning(['eps'])
        )
        res = await run_batch(client, rb, query_name='saga_summary_eps')
        since_utc = deserialize_dt(since)
        items: list[dict[str, Any]] = []
        for row in res.get('eps') or []:
            created_at = deserialize_dt(row.get('created_at'))
            if created_at is None:
                continue
            if since_utc is not None and created_at <= since_utc:
                continue
            items.append(
                {
                    'content': row.get('content'),
                    'valid_at': deserialize_dt(row.get('valid_at')),
                    'created_at': created_at,
                }
            )
        items.sort(key=lambda r: (r['created_at'], r['valid_at'] or r['created_at']))
        return items[:limit]
