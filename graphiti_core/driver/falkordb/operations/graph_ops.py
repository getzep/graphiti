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
from typing import TYPE_CHECKING, cast

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.graph_queries import (
    get_fulltext_indices,
    get_range_indices,
    get_vector_indices,
)

if TYPE_CHECKING:
    from graphiti_core.driver.falkordb_driver import FalkorDriver


class FalkorGraphMaintenanceOperations(GraphMaintenanceOperations):
    async def clear_data(
        self,
        driver: GraphDriver,
        group_ids: list[str] | None = None,
    ) -> None:
        if group_ids is None:
            await super().clear_data(driver, None)
            return

        falkor_driver = cast('FalkorDriver', driver)
        await super().clear_data(driver, group_ids)

        existing_graphs = await falkor_driver.client.list_graphs()
        for group_id in dict.fromkeys(group_ids):
            if group_id == falkor_driver.database or group_id not in existing_graphs:
                continue

            group_driver = cast('FalkorDriver', falkor_driver.clone(database=group_id))
            if group_driver._init_task is not None:
                await group_driver._init_task
            await super().clear_data(group_driver, group_ids)

    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
        embedding_dim: int | None = None,
    ) -> None:
        if delete_existing:
            await self.delete_all_indexes(executor)

        range_indices = get_range_indices(GraphProvider.FALKORDB)
        fulltext_indices = get_fulltext_indices(GraphProvider.FALKORDB)
        # A vector index is only useful at the embedder's own dimension, so it is built only when
        # the caller supplies one; there is no safe default to guess.
        vector_indices = (
            get_vector_indices(GraphProvider.FALKORDB, embedding_dim) if embedding_dim else []
        )
        index_queries = range_indices + fulltext_indices + vector_indices

        # FalkorDB executes indices sequentially (catches "already indexed" in execute_query)
        # Keep range indexes first; FalkorDB 6.x range lookups fail if fulltext indexes cover a property first.
        for query in index_queries:
            await executor.execute_query(query)

    async def delete_all_indexes(
        self,
        executor: QueryExecutor,
    ) -> None:
        result = await executor.execute_query('CALL db.indexes()')
        if not result:
            return

        records, _, _ = result
        drop_tasks = []

        for record in records:
            label = record['label']
            entity_type = record['entitytype']

            for field_name, index_type in record['types'].items():
                if 'RANGE' in index_type:
                    drop_tasks.append(
                        executor.execute_query(f'DROP INDEX ON :{label}({field_name})')
                    )
                elif 'FULLTEXT' in index_type:
                    if entity_type == 'NODE':
                        drop_tasks.append(
                            executor.execute_query(
                                f'DROP FULLTEXT INDEX FOR (n:{label}) ON (n.{field_name})'
                            )
                        )
                    elif entity_type == 'RELATIONSHIP':
                        drop_tasks.append(
                            executor.execute_query(
                                f'DROP FULLTEXT INDEX FOR ()-[e:{label}]-() ON (e.{field_name})'
                            )
                        )

        if drop_tasks:
            await asyncio.gather(*drop_tasks)
