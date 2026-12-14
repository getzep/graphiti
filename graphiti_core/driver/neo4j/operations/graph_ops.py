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

import logging
from typing import LiteralString

from neo4j import EagerResult
from neo4j.exceptions import ClientError

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.query_executor import QueryExecutor
from graphiti_core.graph_queries import get_fulltext_indices, get_range_indices
from graphiti_core.helpers import semaphore_gather

logger = logging.getLogger(__name__)


class Neo4jGraphMaintenanceOperations(GraphMaintenanceOperations):
    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
        embedding_dim: int | None = None,   # backend keeps no vector index; accepted for parity
    ) -> None:
        if delete_existing:
            await self.delete_all_indexes(executor)

        range_indices = get_range_indices(GraphProvider.NEO4J)
        fulltext_indices = get_fulltext_indices(GraphProvider.NEO4J)
        index_queries = range_indices + fulltext_indices

        await semaphore_gather(
            *[self._execute_index_query(executor, query) for query in index_queries]
        )

    async def _execute_index_query(
        self,
        executor: QueryExecutor,
        query: LiteralString,
    ) -> EagerResult | None:
        """Execute an index creation query, ignoring 'index already exists' errors.

        Neo4j can raise EquivalentSchemaRuleAlreadyExists when concurrent CREATE INDEX IF NOT EXISTS
        queries race, even though the index exists. This is safe to ignore.
        """
        try:
            return await executor.execute_query(query)
        except ClientError as e:
            if 'EquivalentSchemaRuleAlreadyExists' in str(e):
                logger.debug(f'Index already exists (concurrent creation): {query[:50]}...')
                return None
            raise

    async def delete_all_indexes(
        self,
        executor: QueryExecutor,
    ) -> None:
        await executor.execute_query('CALL db.indexes() YIELD name DROP INDEX name')
