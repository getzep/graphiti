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

from typing import Any, cast

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.query_executor import QueryExecutor, Transaction


async def execute_batched_node_delete(
    executor: QueryExecutor,
    tx: Transaction | None,
    match_query: str,
    batch_size: int,
    **parameters: Any,
) -> None:
    if tx is not None:
        await tx.run(f'{match_query}\nDETACH DELETE n', **parameters)
        return

    async with cast(GraphDriver, executor).session() as session:
        await session.run(
            f'{match_query}\nCALL (n) {{\n    DETACH DELETE n\n}} IN TRANSACTIONS OF $batch_size ROWS',
            **parameters,
            batch_size=batch_size,
        )


async def execute_batched_relationship_delete(
    executor: QueryExecutor,
    tx: Transaction | None,
    match_query: str,
    batch_size: int,
    **parameters: Any,
) -> None:
    if tx is not None:
        await tx.run(f'{match_query}\nDELETE r', **parameters)
        return

    async with cast(GraphDriver, executor).session() as session:
        result = await session.run(
            f'{match_query}\nCALL (r) {{\n    DELETE r\n}} IN TRANSACTIONS OF $batch_size ROWS',
            **parameters,
            batch_size=batch_size,
        )
        await result.consume()
