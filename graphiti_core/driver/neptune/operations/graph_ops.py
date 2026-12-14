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

from __future__ import annotations

from typing import TYPE_CHECKING

from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
from graphiti_core.driver.query_executor import QueryExecutor

if TYPE_CHECKING:
    from graphiti_core.driver.neptune_driver import NeptuneDriver


class NeptuneGraphMaintenanceOperations(GraphMaintenanceOperations):
    def __init__(self, driver: NeptuneDriver):
        self._driver = driver

    async def build_indices_and_constraints(
        self,
        executor: QueryExecutor,
        delete_existing: bool = False,
        embedding_dim: int | None = None,   # backend keeps no vector index; accepted for parity
    ) -> None:
        if delete_existing:
            await self._driver.delete_aoss_indices()

        await self._driver.create_aoss_indices()

    async def delete_all_indexes(
        self,
        executor: QueryExecutor,
    ) -> None:
        await self._driver.delete_aoss_indices()
