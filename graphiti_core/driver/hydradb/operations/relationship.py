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
# Shared relationship reads and writes for the HydraDB operations.

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from graphiti_core.driver.hydradb.cypher import equality_any
from graphiti_core.driver.hydradb.store import (
    delete_relationships,
    read_relationships,
    require_edge,
    simple_edge_record,
    write_relationship,
)
from graphiti_core.driver.query_executor import QueryExecutor, Transaction


class HydraDBRelationshipOperations:
    """Directed, single-type relationship operations.

    Subclasses set ``rel_type``, the stored property list, and a record parser.
    Parallel edges of one type are kept apart by ``uuid``. The batch ``CREATE``
    form is not used, because HydraDB deduplicates that form on the endpoints
    and the type only.
    """

    rel_type: str
    fields: Sequence[str]
    write_fields: Sequence[str] | None = None
    source_label: str | None = None
    target_label: str | None = None
    parse: Callable[[Any], Any]
    to_record: Callable[[Any], dict[str, Any]] = staticmethod(simple_edge_record)  # type: ignore[assignment]

    def _written_fields(self) -> Sequence[str]:
        return self.write_fields or self.fields

    async def save(
        self,
        executor: QueryExecutor,
        edge: Any,
        tx: Transaction | None = None,
    ) -> None:
        await write_relationship(
            executor,
            tx,
            self.rel_type,
            self.to_record(edge),
            self._written_fields(),
            create=True,
            source_label=self.source_label,
            target_label=self.target_label,
        )

    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[Any],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        for edge in edges:
            await self.save(executor, edge, tx)

    async def save_bulk_records(
        self,
        executor: QueryExecutor,
        records: Sequence[Mapping[str, Any]],
        tx: Transaction | None = None,
        *,
        create: bool = True,
    ) -> None:
        for record in records:
            await write_relationship(
                executor,
                tx,
                self.rel_type,
                record,
                self._written_fields(),
                create=create,
                source_label=self.source_label,
                target_label=self.target_label,
            )

    async def delete(
        self,
        executor: QueryExecutor,
        edge: Any,
        tx: Transaction | None = None,
    ) -> None:
        await delete_relationships(executor, tx, self.rel_type, [edge.uuid])

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
    ) -> None:
        await delete_relationships(executor, tx, self.rel_type, uuids)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str) -> Any:
        records = await read_relationships(
            executor, self.rel_type, self.fields, 'e.uuid = $uuid', {'uuid': uuid}
        )
        return require_edge(records, uuid, self.parse)

    async def get_by_uuids(self, executor: QueryExecutor, uuids: list[str]) -> list[Any]:
        if not uuids:
            return []
        found: list[Any] = []
        for start in range(0, len(uuids), 64):
            chunk = uuids[start : start + 64]
            where, params = equality_any('e.uuid', chunk, 'uuid')
            records = await read_relationships(executor, self.rel_type, self.fields, where, params)
            found.extend(self.parse(record) for record in records)
        return found

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[Any]:
        if not group_ids:
            return []
        where, params = equality_any('e.group_id', group_ids, 'group')
        if uuid_cursor:
            where = f'{where} AND e.uuid < $cursor'
            params['cursor'] = uuid_cursor
        records = await read_relationships(
            executor,
            self.rel_type,
            self.fields,
            where,
            params,
            limit=limit,
        )
        return [self.parse(record) for record in records]
