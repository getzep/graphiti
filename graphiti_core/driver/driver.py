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

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import Enum
from typing import TYPE_CHECKING, Any

from graphiti_core.driver.query_executor import QueryExecutor, Transaction

if TYPE_CHECKING:
    from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
    from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
    from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
    from graphiti_core.driver.operations.entity_node_ops import EntityNodeOperations
    from graphiti_core.driver.operations.episode_node_ops import EpisodeNodeOperations
    from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
    from graphiti_core.driver.operations.graph_ops import GraphMaintenanceOperations
    from graphiti_core.driver.operations.has_episode_edge_ops import HasEpisodeEdgeOperations
    from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
    from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
    from graphiti_core.driver.operations.search_ops import SearchOperations

logger = logging.getLogger(__name__)


class GraphProvider(Enum):
    NEO4J = 'neo4j'
    FALKORDB = 'falkordb'
    NEPTUNE = 'neptune'
    RELATE = 'relate'


class GraphDriverSession(ABC):
    async def __aenter__(self):
        return self

    @abstractmethod
    async def __aexit__(self, exc_type, exc, tb):
        pass

    @abstractmethod
    async def run(self, query: str, **kwargs: Any) -> Any:
        raise NotImplementedError()

    @abstractmethod
    async def close(self):
        raise NotImplementedError()

    @abstractmethod
    async def execute_write(self, func, *args, **kwargs):
        raise NotImplementedError()


class GraphDriver(QueryExecutor, ABC):
    provider: GraphProvider
    _database: str
    default_group_id: str = ''

    @abstractmethod
    async def execute_query(self, cypher_query_: str, **kwargs: Any) -> Any:
        raise NotImplementedError()

    @abstractmethod
    def session(self, database: str | None = None) -> GraphDriverSession:
        raise NotImplementedError()

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError()

    async def execute_write(self, func, /, *args, timeout: float | None = None, **kwargs):
        session = self.session()
        try:
            if timeout is None:
                return await session.execute_write(func, *args, **kwargs)
            if hasattr(session, 'query_timeout_ms'):
                session.query_timeout_ms = max(1, int(timeout * 1000))  # type: ignore[attr-defined]
            return await asyncio.wait_for(session.execute_write(func, *args, **kwargs), timeout)
        finally:
            await session.close()

    @abstractmethod
    async def delete_all_indexes(self) -> None:
        raise NotImplementedError()

    @abstractmethod
    async def build_indices_and_constraints(self, delete_existing: bool = False):
        raise NotImplementedError()

    @property
    def database(self) -> str:
        return self._database

    def clone(self, database: str) -> GraphDriver:
        """Clone the driver with a different database or graph name."""
        return self

    def build_fulltext_query(
        self, query: str, group_ids: list[str] | None = None, max_query_length: int = 128
    ) -> str:
        """
        Specific fulltext query builder for database providers.
        Only implemented by providers that need custom fulltext query building.
        """
        raise NotImplementedError(f'build_fulltext_query not implemented for {self.provider}')

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Transaction]:
        """Return a transaction context manager.

        Usage::

            async with driver.transaction() as tx:
                await ops.save(driver, node, tx=tx)

        Neo4j and Relate commit on clean exit and roll back on exception.
        FalkorDB and Neptune run queries immediately without native transactions.

        The base implementation provides a no-op wrapper using the session. Drivers
        should override this to provide real transaction semantics where supported.
        """
        session = self.session()
        try:
            yield _SessionTransaction(session)
        finally:
            await session.close()

    @property
    @abstractmethod
    def entity_node_ops(self) -> EntityNodeOperations: ...

    @property
    @abstractmethod
    def episode_node_ops(self) -> EpisodeNodeOperations: ...

    @property
    @abstractmethod
    def community_node_ops(self) -> CommunityNodeOperations: ...

    @property
    @abstractmethod
    def saga_node_ops(self) -> SagaNodeOperations: ...

    @property
    @abstractmethod
    def entity_edge_ops(self) -> EntityEdgeOperations: ...

    @property
    @abstractmethod
    def episodic_edge_ops(self) -> EpisodicEdgeOperations: ...

    @property
    @abstractmethod
    def community_edge_ops(self) -> CommunityEdgeOperations: ...

    @property
    @abstractmethod
    def has_episode_edge_ops(self) -> HasEpisodeEdgeOperations: ...

    @property
    @abstractmethod
    def next_episode_edge_ops(self) -> NextEpisodeEdgeOperations: ...

    @property
    @abstractmethod
    def search_ops(self) -> SearchOperations:
        ...

    @property
    @abstractmethod
    def graph_ops(self) -> GraphMaintenanceOperations:
        ...


class _SessionTransaction(Transaction):
    """Fallback transaction that wraps a session — queries execute immediately."""

    def __init__(self, session: GraphDriverSession):
        self._session = session

    async def run(self, query: str, **kwargs: Any) -> Any:
        return await self._session.run(query, **kwargs)
