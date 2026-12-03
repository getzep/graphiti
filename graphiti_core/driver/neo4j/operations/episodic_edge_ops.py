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

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neo4j.operations.utils import execute_batched_relationship_delete
from graphiti_core.driver.operations.episodic_edge_ops_base import (
    EpisodicEdgeOperationsBase,
)
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.models.edges.edge_db_queries import EPISODIC_EDGE_RETURN


class Neo4jEpisodicEdgeOperations(EpisodicEdgeOperationsBase):
    def __init__(self):
        super().__init__(GraphProvider.NEO4J, EPISODIC_EDGE_RETURN, route_reads=True)

    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        match_query = """
            MATCH ()-[r:MENTIONS]->()
            WHERE r.group_id = $group_id
        """
        await execute_batched_relationship_delete(
            executor, tx, match_query, batch_size, group_id=group_id
        )
