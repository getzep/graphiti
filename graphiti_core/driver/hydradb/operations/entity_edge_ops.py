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

from collections.abc import Mapping, Sequence
from typing import Any

from graphiti_core.driver.hydradb.cypher import (
    ENTITY_EDGE_FIELDS,
    ENTITY_EDGE_READ_FIELDS,
    decode_embedding,
    equality_any,
)
from graphiti_core.driver.hydradb.operations.relationship import HydraDBRelationshipOperations
from graphiti_core.driver.hydradb.store import (
    entity_edge_from_record,
    entity_edge_record,
    execute,
    read_relationships,
    require_edge,
)
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import EntityEdge


class HydraDBEntityEdgeOperations(HydraDBRelationshipOperations, EntityEdgeOperations):
    rel_type = 'RELATES_TO'
    fields = ENTITY_EDGE_READ_FIELDS
    write_fields = ENTITY_EDGE_FIELDS
    source_label = 'Entity'
    target_label = 'Entity'
    parse = staticmethod(entity_edge_from_record)
    to_record = staticmethod(entity_edge_record)

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await self.save_bulk_records(executor, [entity_edge_record(edge) for edge in edges], tx)

    async def save_bulk_records(
        self,
        executor: QueryExecutor,
        records: Sequence[Mapping[str, Any]],
        tx: Transaction | None = None,
        *,
        create: bool = True,
    ) -> None:
        await super().save_bulk_records(executor, records, tx, create=create)

    async def update_bulk_records(
        self,
        executor: QueryExecutor,
        records: Sequence[Mapping[str, Any]],
        tx: Transaction | None = None,
    ) -> None:
        """Update edges that exist. A missing edge is not created."""
        await super().save_bulk_records(executor, records, tx, create=False)

    async def get_between_nodes(
        self,
        executor: QueryExecutor,
        source_node_uuid: str,
        target_node_uuid: str,
    ) -> list[EntityEdge]:
        records = await read_relationships(
            executor,
            self.rel_type,
            self.fields,
            'source.uuid = $source AND target.uuid = $target',
            {'source': source_node_uuid, 'target': target_node_uuid},
        )
        return [entity_edge_from_record(record) for record in records]

    async def get_by_node_uuid(self, executor: QueryExecutor, node_uuid: str) -> list[EntityEdge]:
        # Undirected patterns are rejected, so each direction is its own statement.
        outgoing = await read_relationships(
            executor,
            self.rel_type,
            self.fields,
            'source.uuid = $uuid',
            {'uuid': node_uuid},
        )
        incoming = await read_relationships(
            executor,
            self.rel_type,
            self.fields,
            'target.uuid = $uuid',
            {'uuid': node_uuid},
        )
        edges = [entity_edge_from_record(record) for record in [*outgoing, *incoming]]
        unique: dict[str, EntityEdge] = {edge.uuid: edge for edge in edges}
        return list(unique.values())

    async def load_embeddings(self, executor: QueryExecutor, edge: EntityEdge) -> None:
        records = await execute(
            executor,
            'MATCH ()-[e:RELATES_TO]->()\n'
            'WHERE e.uuid = $uuid\n'
            'RETURN e.fact_embedding AS fact_embedding',
            uuid=edge.uuid,
        )
        loaded = require_edge(records, edge.uuid, lambda record: record)
        edge.fact_embedding = decode_embedding(loaded['fact_embedding'])

    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        batch_size: int = 100,
    ) -> None:
        del batch_size
        if not edges:
            return
        found: dict[str, Any] = {}
        uuids = [edge.uuid for edge in edges]
        for start in range(0, len(uuids), 64):
            where, params = equality_any('e.uuid', uuids[start : start + 64], 'uuid')
            records = await execute(
                executor,
                'MATCH ()-[e:RELATES_TO]->()\n'
                f'WHERE {where}\n'
                'RETURN e.uuid AS uuid, e.fact_embedding AS fact_embedding',
                **params,
            )
            for record in records:
                found[record['uuid']] = decode_embedding(record['fact_embedding'])
        for edge in edges:
            if edge.uuid in found:
                edge.fact_embedding = found[edge.uuid]


# Write path includes the embedding column. Reads omit it until load_embeddings.
ENTITY_EDGE_WRITE_FIELDS = ENTITY_EDGE_FIELDS
