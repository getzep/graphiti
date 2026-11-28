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
from datetime import datetime
from typing import Any

from graphiti_core.driver.hydradb.cypher import (
    EPISODE_NODE_FIELDS,
    EPISODE_NODE_READ_FIELDS,
    encode_datetime,
    equality_any,
    identifier,
)
from graphiti_core.driver.hydradb.store import (
    delete_label_by_groups,
    delete_vertices,
    episode_from_record,
    execute,
    read_nodes_by_groups,
    read_nodes_by_uuids,
    require_node,
    write_episode_records,
)
from graphiti_core.driver.operations.episode_node_ops import EpisodeNodeOperations
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.nodes import EpisodicNode


def _episode_projection() -> str:
    return ',\n    '.join(f'e.{identifier(field)} AS {field}' for field in EPISODE_NODE_READ_FIELDS)


class HydraDBEpisodeNodeOperations(EpisodeNodeOperations):
    async def save(
        self,
        executor: QueryExecutor,
        node: EpisodicNode,
        tx: Transaction | None = None,
    ) -> None:
        await write_episode_records(executor, [node.model_dump()], tx, create=True)

    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EpisodicNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await self.save_bulk_records(executor, [node.model_dump() for node in nodes], tx)

    async def save_bulk_records(
        self,
        executor: QueryExecutor,
        records: Sequence[Mapping[str, Any]],
        tx: Transaction | None = None,
    ) -> None:
        normalized: list[dict[str, Any]] = []
        for record in records:
            item = dict(record)
            source = item.get('source')
            source_value = getattr(source, 'value', None)
            if isinstance(source_value, str):
                item['source'] = source_value
            item.pop('labels', None)
            normalized.append(item)
        await write_episode_records(executor, normalized, tx, create=True)

    async def delete(
        self,
        executor: QueryExecutor,
        node: EpisodicNode,
        tx: Transaction | None = None,
    ) -> None:
        await delete_vertices(executor, tx, [node.uuid])

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await delete_label_by_groups(executor, tx, 'Episodic', [group_id])

    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        del batch_size
        await delete_vertices(executor, tx, uuids)

    async def get_by_uuid(self, executor: QueryExecutor, uuid: str) -> EpisodicNode:
        records = await read_nodes_by_uuids(executor, 'Episodic', [uuid], EPISODE_NODE_READ_FIELDS)
        return require_node(records, uuid, episode_from_record)

    async def get_by_uuids(self, executor: QueryExecutor, uuids: list[str]) -> list[EpisodicNode]:
        records = await read_nodes_by_uuids(executor, 'Episodic', uuids, EPISODE_NODE_READ_FIELDS)
        return [episode_from_record(record) for record in records]

    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EpisodicNode]:
        records = await read_nodes_by_groups(
            executor,
            'Episodic',
            group_ids,
            EPISODE_NODE_READ_FIELDS,
            limit=limit,
            uuid_cursor=uuid_cursor,
        )
        return [episode_from_record(record) for record in records]

    async def get_by_entity_node_uuid(
        self, executor: QueryExecutor, entity_node_uuid: str
    ) -> list[EpisodicNode]:
        query = (
            'MATCH (e:Episodic)-[:MENTIONS]->(n:Entity)\n'
            'WHERE n.uuid = $uuid\n'
            'RETURN DISTINCT\n    ' + _episode_projection()
        )
        records = await execute(executor, query, uuid=entity_node_uuid)
        return [episode_from_record(record) for record in records]

    async def retrieve_episodes(
        self,
        executor: QueryExecutor,
        reference_time: datetime,
        last_n: int = 3,
        group_ids: list[str] | None = None,
        source: str | None = None,
        saga: str | None = None,
    ) -> list[EpisodicNode]:
        # ``e.valid_at`` is the canonical UTC string written by this driver.
        # ORDER BY uses the projected alias; ``ORDER BY e.valid_at`` is outside
        # the subset HydraDB documents for sort keys.
        projection = _episode_projection()
        params: dict[str, Any] = {
            'reference_time': encode_datetime(reference_time),
            'num_episodes': last_n,
        }
        source_clause = ''
        if source:
            source_clause = ' AND e.source = $source'
            params['source'] = source
        if saga is not None and group_ids:
            params['saga'] = saga
            params['group_id'] = group_ids[0]
            query = (
                'MATCH (s:Saga)-[:HAS_EPISODE]->(e:Episodic)\n'
                'WHERE s.name = $saga AND s.group_id = $group_id '
                'AND e.valid_at <= $reference_time'
                f'{source_clause}\n'
                f'RETURN\n    {projection}\n'
                'ORDER BY valid_at DESC\n'
                'LIMIT $num_episodes'
            )
        else:
            where = 'e.valid_at <= $reference_time'
            if group_ids:
                group_where, group_params = equality_any('e.group_id', group_ids, 'group')
                where = f'{where} AND {group_where}'
                params.update(group_params)
            query = (
                'MATCH (e:Episodic)\n'
                f'WHERE {where}{source_clause}\n'
                f'RETURN\n    {projection}\n'
                'ORDER BY valid_at DESC\n'
                'LIMIT $num_episodes'
            )
        records = await execute(executor, query, **params)
        return [episode_from_record(record) for record in records]


# Field list referenced by the query-module tests.
EPISODE_SAVE_FIELDS = EPISODE_NODE_FIELDS
