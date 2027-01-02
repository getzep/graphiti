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
from os import PathLike, fspath
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import helixdb as _helixdb  # noqa: F401  # pyright: ignore[reportMissingImports]
else:
    try:
        import helixdb as _helixdb  # noqa: F401
    except ImportError:
        raise ImportError(
            'helix-db is required for HelixDriver. '
            'Install it with: pip install graphiti-core[helixdb]'
        ) from None

from helixdb import AsyncClient, Disk, InMemory  # pyright: ignore[reportMissingImports]

from graphiti_core.driver.driver import GraphDriver, GraphDriverSession, GraphProvider
from graphiti_core.driver.helix.operations import (
    HelixCommunityEdgeOperations,
    HelixCommunityNodeOperations,
    HelixEntityEdgeOperations,
    HelixEntityNodeOperations,
    HelixEpisodeNodeOperations,
    HelixEpisodicEdgeOperations,
    HelixGraphMaintenanceOperations,
    HelixHasEpisodeEdgeOperations,
    HelixNextEpisodeEdgeOperations,
    HelixSagaNodeOperations,
    HelixSearchOperations,
)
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


class HelixDriverSession(GraphDriverSession):
    def __init__(self, driver: HelixDriver):
        self._driver = driver

    async def __aenter__(self) -> HelixDriverSession:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        # Lifecycle of the underlying AsyncClient is owned by HelixDriver.
        pass

    async def run(self, query: str, **kwargs: Any) -> Any:
        raise NotImplementedError('HelixDriver does not execute Cypher queries.')

    async def execute_write(self, func, *args, **kwargs):
        return await func(self, *args, **kwargs)


class HelixDriver(GraphDriver):
    """Native HelixDB V2 graph driver supporting HTTP and embedded modes."""

    provider: GraphProvider = GraphProvider.HELIXDB

    def __init__(
        self,
        url: str = 'http://localhost:6969',
        *,
        api_key: str | None = None,
        database: str = 'default',
        client: Any | None = None,
    ):
        self._url = url
        self._api_key = api_key
        self._database = database
        self.client: Any = (
            client
            if client is not None
            else AsyncClient(url, api_key=api_key, database_id=database)
        )
        self._ensured_indexes: set[str] = set()

        self._entity_node_ops = HelixEntityNodeOperations()
        self._episode_node_ops = HelixEpisodeNodeOperations()
        self._community_node_ops = HelixCommunityNodeOperations()
        self._saga_node_ops = HelixSagaNodeOperations()
        self._entity_edge_ops = HelixEntityEdgeOperations()
        self._episodic_edge_ops = HelixEpisodicEdgeOperations()
        self._community_edge_ops = HelixCommunityEdgeOperations()
        self._has_episode_edge_ops = HelixHasEpisodeEdgeOperations()
        self._next_episode_edge_ops = HelixNextEpisodeEdgeOperations()
        self._search_ops = HelixSearchOperations()
        self._graph_ops = HelixGraphMaintenanceOperations()

    @classmethod
    async def open(
        cls,
        path: str | PathLike[str] | None = None,
        *,
        database: str = 'default',
    ) -> HelixDriver:
        """Open an embedded HelixDB V2 store (in-memory when ``path`` is None, or disk-backed)."""
        if path is not None:
            Path(path).mkdir(parents=True, exist_ok=True)
        source = InMemory(database) if path is None else Disk(fspath(path), database)
        try:
            client = await AsyncClient.embedded(source)
        except ImportError as exc:
            raise ImportError(
                'helix-db-embedded is required for HelixDriver.open(). '
                'Install it with: pip install graphiti-core[helixdb-embedded]'
            ) from exc
        return cls(url='embedded://local', database=database, client=client)

    async def execute_query(self, cypher_query_: str, **kwargs: Any) -> Any:
        raise NotImplementedError(
            'HelixDriver uses native HelixDB V2 traversals and does not execute Cypher queries.'
        )

    def session(self, database: str | None = None) -> GraphDriverSession:
        return HelixDriverSession(self)

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()

    @property
    def entity_node_ops(self) -> EntityNodeOperations:
        return self._entity_node_ops

    @property
    def episode_node_ops(self) -> EpisodeNodeOperations:
        return self._episode_node_ops

    @property
    def community_node_ops(self) -> CommunityNodeOperations:
        return self._community_node_ops

    @property
    def saga_node_ops(self) -> SagaNodeOperations:
        return self._saga_node_ops

    @property
    def entity_edge_ops(self) -> EntityEdgeOperations:
        return self._entity_edge_ops

    @property
    def episodic_edge_ops(self) -> EpisodicEdgeOperations:
        return self._episodic_edge_ops

    @property
    def community_edge_ops(self) -> CommunityEdgeOperations:
        return self._community_edge_ops

    @property
    def has_episode_edge_ops(self) -> HasEpisodeEdgeOperations:
        return self._has_episode_edge_ops

    @property
    def next_episode_edge_ops(self) -> NextEpisodeEdgeOperations:
        return self._next_episode_edge_ops

    @property
    def search_ops(self) -> SearchOperations:
        return self._search_ops

    @property
    def graph_ops(self) -> GraphMaintenanceOperations:
        return self._graph_ops
