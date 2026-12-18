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
    REL_COMMUNITY,
    REL_ENTITY,
    REL_EPISODIC,
    REL_HAS_EPISODE,
    REL_NEXT_EPISODE,
    SAGA_LABEL,
    deserialize_dt,
    ensure_vector_index,
    entity_edge_to_props,
    get_helix_client,
    get_helix_driver,
    paginate_by_cursor,
    props_to_entity_edge,
    run_batch,
    serialize_dt,
    to_float_list,
)
from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.operations.has_episode_edge_ops import HasEpisodeEdgeOperations
from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import (
    CommunityEdge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.errors import EdgeNotFoundError

logger = logging.getLogger(__name__)

SimpleEdgeT = TypeVar(
    'SimpleEdgeT', EpisodicEdge, CommunityEdge, HasEpisodeEdge, NextEpisodeEdge
)
AnyEdgeT = TypeVar(
    'AnyEdgeT', EntityEdge, EpisodicEdge, CommunityEdge, HasEpisodeEdge, NextEpisodeEdge
)


class _HelixEdgeOperationsBase(Generic[AnyEdgeT]):
    rel_type: str
    source_label: str
    target_label: str

    def _to_props(self, edge: AnyEdgeT) -> dict[str, Any]:
        raise NotImplementedError

    def _from_props(
        self, props: dict[str, Any], *, with_embeddings: bool = False
    ) -> AnyEdgeT:
        raise NotImplementedError

    async def _maybe_ensure_vector_index(
        self, executor: QueryExecutor, edge: AnyEdgeT
    ) -> None:
        return None

    async def _upsert_edges(self, executor: QueryExecutor, edges: list[AnyEdgeT]) -> None:
        if not edges:
            return
        client = get_helix_client(executor)
        for edge in edges:
            await self._maybe_ensure_vector_index(executor, edge)

        # Look up existing edges and endpoint node $ids
        rb = read_batch()
        ret_check: list[str] = []
        for idx, edge in enumerate(edges):
            ev = f'e_{idx}'
            sv = f's_{idx}'
            tv = f't_{idx}'
            ret_check.extend([ev, sv, tv])
            rb = rb.var_as(
                ev,
                g()
                .e_with_label(self.rel_type)
                .where(Predicate.eq('uuid', edge.uuid))
                .where(Predicate.eq('group_id', edge.group_id))
                .edge_properties(),
            )
            rb = rb.var_as(
                sv,
                g()
                .n_with_label(self.source_label)
                .where(Predicate.eq('uuid', edge.source_node_uuid))
                .where(Predicate.eq('group_id', edge.group_id))
                .value_map(['$id', 'uuid']),
            )
            rb = rb.var_as(
                tv,
                g()
                .n_with_label(self.target_label)
                .where(Predicate.eq('uuid', edge.target_node_uuid))
                .where(Predicate.eq('group_id', edge.group_id))
                .value_map(['$id', 'uuid']),
            )
        found = await run_batch(client, rb.returning(ret_check), query_name=f'check_{self.rel_type}')

        wb = write_batch()
        ret_write: list[str] = []
        for idx, edge in enumerate(edges):
            props = self._to_props(edge)
            existing = found.get(f'e_{idx}') or []
            src_rows = found.get(f's_{idx}') or []
            dst_rows = found.get(f't_{idx}') or []
            if not src_rows or not dst_rows:
                continue
            src_id = src_rows[0]['$id']
            dst_id = dst_rows[0]['$id']
            var_name = f'w_{idx}'
            ret_write.append(var_name)
            if existing:
                trav = (
                    g()
                    .e_with_label(self.rel_type)
                    .where(Predicate.eq('uuid', edge.uuid))
                    .where(Predicate.eq('group_id', edge.group_id))
                )
                for k, v in props.items():
                    trav = trav.set_property(k, v)
                wb = wb.var_as(var_name, trav.edge_properties())
            else:
                wb = wb.var_as(
                    var_name,
                    g().n(src_id).add_e(self.rel_type, dst_id, props).edge_properties(),
                )
        if ret_write:
            await run_batch(client, wb.returning(ret_write), query_name=f'save_{self.rel_type}')

    async def save(
        self,
        executor: QueryExecutor,
        edge: AnyEdgeT,
        tx: Transaction | None = None,
    ) -> None:
        await self._upsert_edges(executor, [edge])

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[AnyEdgeT],
        tx: Transaction | None = None,
    ) -> None:
        await self._upsert_edges(executor, edges)

    async def delete(
        self,
        executor: QueryExecutor,
        edge: AnyEdgeT,
        tx: Transaction | None = None,
    ) -> None:
        await self.delete_by_uuids(executor, [edge.uuid], edge.group_id, tx=tx)

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        if not uuids:
            return
        client = get_helix_client(executor)
        wb = write_batch()
        vars_out: list[str] = []
        for idx, uid in enumerate(uuids):
            v = f'd_{idx}'
            vars_out.append(v)
            wb = wb.var_as(
                v,
                g()
                .e_with_label(self.rel_type)
                .where(Predicate.eq('uuid', uid))
                .where(Predicate.eq('group_id', group_id))
                .drop(),
            )
        await run_batch(client, wb.returning(vars_out), query_name=f'del_{self.rel_type}')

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
            g().e_with_label(self.rel_type).where(Predicate.eq('group_id', group_id)).drop(),
        )
        await run_batch(client, wb.returning(['d']), query_name=f'del_group_{self.rel_type}')

    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
        group_id: str,
    ) -> AnyEdgeT:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'e',
                g()
                .e_with_label(self.rel_type)
                .where(Predicate.eq('uuid', uuid))
                .where(Predicate.eq('group_id', group_id))
                .edge_properties(),
            )
            .returning(['e'])
        )
        res = await run_batch(client, rb, query_name=f'get_{self.rel_type}')
        rows = res.get('e') or []
        if not rows:
            raise EdgeNotFoundError(uuid)
        return self._from_props(rows[0], with_embeddings=False)

    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[AnyEdgeT]:
        if not uuids:
            return []
        client = get_helix_client(executor)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, uid in enumerate(uuids):
            v = f'e_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .e_with_label(self.rel_type)
                .where(Predicate.eq('uuid', uid))
                .where(Predicate.eq('group_id', group_id))
                .edge_properties(),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name=f'gets_{self.rel_type}')
        edges: list[AnyEdgeT] = []
        for v in vars_out:
            for row in res.get(v) or []:
                edges.append(self._from_props(row, with_embeddings=False))
        return edges

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[AnyEdgeT]:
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
                g()
                .e_with_label(self.rel_type)
                .where(Predicate.eq('group_id', gid))
                .edge_properties(),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name=f'group_{self.rel_type}')
        items: list[AnyEdgeT] = []
        for v in vars_out:
            for row in res.get(v) or []:
                items.append(self._from_props(row, with_embeddings=with_embeddings))
        return paginate_by_cursor(items, limit, uuid_cursor)


class HelixEntityEdgeOperations(_HelixEdgeOperationsBase[EntityEdge], EntityEdgeOperations):
    rel_type = REL_ENTITY
    source_label = ENTITY_LABEL
    target_label = ENTITY_LABEL

    def _to_props(self, edge: EntityEdge) -> dict[str, Any]:
        return entity_edge_to_props(edge)

    def _from_props(
        self, props: dict[str, Any], *, with_embeddings: bool = False
    ) -> EntityEdge:
        return props_to_entity_edge(props, with_embeddings=with_embeddings)

    async def _maybe_ensure_vector_index(
        self, executor: QueryExecutor, edge: EntityEdge
    ) -> None:
        if edge.fact_embedding:
            driver = get_helix_driver(executor)
            await ensure_vector_index(
                driver, REL_ENTITY, 'fact_embedding', len(edge.fact_embedding), is_edge=True
            )

    async def get_between_nodes(
        self,
        executor: QueryExecutor,
        source_node_uuid: str,
        target_node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'edges',
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', source_node_uuid))
                .where(Predicate.eq('group_id', group_id))
                .out_e(REL_ENTITY)
                .where(Predicate.eq('group_id', group_id))
                .where(Predicate.eq('target_node_uuid', target_node_uuid))
                .edge_properties(),
            )
            .returning(['edges'])
        )
        res = await run_batch(client, rb, query_name='entity_edges_between')
        return [props_to_entity_edge(row) for row in (res.get('edges') or [])]

    async def get_by_node_uuid(
        self,
        executor: QueryExecutor,
        node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]:
        client = get_helix_client(executor)
        rb = (
            read_batch()
            .var_as(
                'edges',
                g()
                .n_with_label(ENTITY_LABEL)
                .where(Predicate.eq('uuid', node_uuid))
                .where(Predicate.eq('group_id', group_id))
                .both_e(REL_ENTITY)
                .where(Predicate.eq('group_id', group_id))
                .edge_properties(),
            )
            .returning(['edges'])
        )
        res = await run_batch(client, rb, query_name='entity_edges_by_node')
        seen: dict[str, EntityEdge] = {}
        for row in res.get('edges') or []:
            edge = props_to_entity_edge(row)
            seen[edge.uuid] = edge
        return list(seen.values())

    async def load_embeddings(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        group_id: str,
    ) -> None:
        await self.load_embeddings_bulk(executor, [edge], group_id)

    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        group_id: str,
    ) -> None:
        if not edges:
            return
        client = get_helix_client(executor)
        rb = read_batch()
        vars_out: list[str] = []
        for idx, edge in enumerate(edges):
            v = f'e_{idx}'
            vars_out.append(v)
            rb = rb.var_as(
                v,
                g()
                .e_with_label(REL_ENTITY)
                .where(Predicate.eq('uuid', edge.uuid))
                .where(Predicate.eq('group_id', group_id))
                .edge_properties(),
            )
        res = await run_batch(client, rb.returning(vars_out), query_name='load_edge_embs')
        emb_by_uuid: dict[str, list[float] | None] = {}
        for v in vars_out:
            for row in res.get(v) or []:
                emb_by_uuid[str(row['uuid'])] = to_float_list(row.get('fact_embedding'))
        for edge in edges:
            if edge.uuid in emb_by_uuid:
                edge.fact_embedding = emb_by_uuid[edge.uuid]


class _HelixSimpleEdgeOperations(_HelixEdgeOperationsBase[SimpleEdgeT]):
    edge_cls: type[SimpleEdgeT]

    def _to_props(self, edge: SimpleEdgeT) -> dict[str, Any]:
        return {
            'uuid': edge.uuid,
            'group_id': edge.group_id,
            'source_node_uuid': edge.source_node_uuid,
            'target_node_uuid': edge.target_node_uuid,
            'created_at': serialize_dt(edge.created_at) or '',
        }

    def _from_props(
        self, props: dict[str, Any], *, with_embeddings: bool = False
    ) -> SimpleEdgeT:
        return self.edge_cls(
            uuid=str(props['uuid']),
            group_id=str(props['group_id']),
            source_node_uuid=str(props['source_node_uuid']),
            target_node_uuid=str(props['target_node_uuid']),
            created_at=deserialize_dt(props.get('created_at')) or datetime.now().astimezone(),
        )

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[SimpleEdgeT]:
        return await super().get_by_group_ids(
            executor, group_ids, limit=limit, uuid_cursor=uuid_cursor, with_embeddings=False
        )


class HelixEpisodicEdgeOperations(
    _HelixSimpleEdgeOperations[EpisodicEdge], EpisodicEdgeOperations
):
    edge_cls = EpisodicEdge
    rel_type = REL_EPISODIC
    source_label = EPISODE_LABEL
    target_label = ENTITY_LABEL

    async def save_bulk_records(
        self,
        executor: QueryExecutor,
        records: list[dict[str, Any]],
        tx: Transaction | None = None,
    ) -> None:
        edges = [
            EpisodicEdge(
                uuid=r['uuid'],
                group_id=r['group_id'],
                source_node_uuid=r['source_node_uuid'],
                target_node_uuid=r['target_node_uuid'],
                created_at=r['created_at'],
            )
            for r in records
        ]
        await _HelixEdgeOperationsBase.save_bulk(self, executor, edges, tx=tx)


class HelixCommunityEdgeOperations(
    _HelixSimpleEdgeOperations[CommunityEdge], CommunityEdgeOperations
):
    edge_cls = CommunityEdge
    rel_type = REL_COMMUNITY
    source_label = COMMUNITY_LABEL
    target_label = ENTITY_LABEL


class HelixHasEpisodeEdgeOperations(
    _HelixSimpleEdgeOperations[HasEpisodeEdge], HasEpisodeEdgeOperations
):
    edge_cls = HasEpisodeEdge
    rel_type = REL_HAS_EPISODE
    source_label = SAGA_LABEL
    target_label = EPISODE_LABEL


class HelixNextEpisodeEdgeOperations(
    _HelixSimpleEdgeOperations[NextEpisodeEdge], NextEpisodeEdgeOperations
):
    edge_cls = NextEpisodeEdge
    rel_type = REL_NEXT_EPISODE
    source_label = EPISODE_LABEL
    target_label = EPISODE_LABEL
