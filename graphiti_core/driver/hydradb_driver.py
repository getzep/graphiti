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
# Bolt driver for HydraDB.
#
# HydraDB speaks Bolt 5.1–5.4, so this driver uses the official Neo4j Python
# driver. The password is the HydraDB bearer token. The Bolt ``database`` is the
# graph id (``default`` on a local node).
#
# Bolt ``BEGIN`` is rejected, so ``session`` runs each statement in auto-commit
# and ``execute_write`` does not open a server transaction. ``transaction()``
# uses the base auto-commit wrapper for the same reason.
#
# ``build_indices_and_constraints`` and ``delete_all_indexes`` do not send DDL.
# HydraDB has no ``CREATE INDEX`` and no fulltext index procedure. See
# ``graphiti_core.driver.hydradb.cypher``.

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Coroutine
from contextlib import suppress
from typing import Any, cast

from neo4j import AsyncGraphDatabase
from typing_extensions import LiteralString

from graphiti_core.driver.driver import GraphDriver, GraphDriverSession, GraphProvider
from graphiti_core.driver.hydradb.graph_operations_interface import (
    HydraDBGraphOperationsInterface,
)
from graphiti_core.driver.hydradb.operations import (
    HydraDBCommunityEdgeOperations,
    HydraDBCommunityNodeOperations,
    HydraDBEntityEdgeOperations,
    HydraDBEntityNodeOperations,
    HydraDBEpisodeNodeOperations,
    HydraDBEpisodicEdgeOperations,
    HydraDBGraphMaintenanceOperations,
    HydraDBHasEpisodeEdgeOperations,
    HydraDBNextEpisodeEdgeOperations,
    HydraDBSagaNodeOperations,
    HydraDBSearchOperations,
)
from graphiti_core.driver.hydradb.search_interface import HydraDBSearchInterface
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

# Published local-development credential from the HydraDB README. Deployed
# servers require the operator's token via ``password`` or ``HYDRADB_TOKEN``.
_LOCAL_DEV_TOKEN = 'local-development-token-32-bytes'


class HydraDBDriver(GraphDriver):
    """Graphiti driver for a HydraDB graph reached over Bolt."""

    provider = GraphProvider.HYDRADB
    default_group_id: str = ''

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        database: str = 'default',
    ):
        super().__init__()
        resolved_uri = uri or os.environ.get('HYDRADB_URI', 'bolt://127.0.0.1:7687')
        resolved_user = user if user is not None else os.environ.get('HYDRADB_USER', 'neo4j')
        resolved_password = (
            password if password is not None else os.environ.get('HYDRADB_TOKEN', _LOCAL_DEV_TOKEN)
        )
        self.client = AsyncGraphDatabase.driver(
            resolved_uri,
            auth=(resolved_user, resolved_password),
        )
        self._database = database or os.environ.get('HYDRADB_DATABASE', 'default')

        self._entity_node_ops = HydraDBEntityNodeOperations()
        self._episode_node_ops = HydraDBEpisodeNodeOperations()
        self._community_node_ops = HydraDBCommunityNodeOperations()
        self._saga_node_ops = HydraDBSagaNodeOperations()
        self._entity_edge_ops = HydraDBEntityEdgeOperations()
        self._episodic_edge_ops = HydraDBEpisodicEdgeOperations()
        self._community_edge_ops = HydraDBCommunityEdgeOperations()
        self._has_episode_edge_ops = HydraDBHasEpisodeEdgeOperations()
        self._next_episode_edge_ops = HydraDBNextEpisodeEdgeOperations()
        self._search_ops = HydraDBSearchOperations()
        self._graph_ops = HydraDBGraphMaintenanceOperations()

        # Legacy entry points. Generic Cypher is not valid on HydraDB.
        self.graph_operations_interface = HydraDBGraphOperationsInterface()
        self.search_interface = HydraDBSearchInterface()

        self._init_task: asyncio.Task[None] | None = None
        try:
            loop = asyncio.get_running_loop()
            self._init_task = loop.create_task(self.build_indices_and_constraints())
        except RuntimeError:
            pass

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

    async def execute_query(self, cypher_query_: str, **kwargs: Any) -> Any:
        params = dict(kwargs.pop('params', None) or {})
        kwargs.pop('routing_', None)
        database = kwargs.pop('database_', self._database)
        params.update(kwargs)
        try:
            # AsyncDriver.execute_query opens an explicit transaction. HydraDB
            # rejects BEGIN and only accepts auto-commit RUN.
            return await _auto_commit(self.client, cypher_query_, params, database)
        except Exception as exc:
            logger.error(
                'Error executing HydraDB query: %s\n%s\nparameter keys: %s',
                exc,
                cypher_query_,
                sorted(params),
            )
            raise

    def session(self, database: str | None = None) -> GraphDriverSession:
        return HydraDBDriverSession(self, database or self._database)

    async def close(self) -> None:
        if self._init_task is not None:
            if not self._init_task.done():
                self._init_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._init_task
            elif not self._init_task.cancelled():
                self._init_task.exception()
        await self.client.close()

    def delete_all_indexes(self) -> Coroutine[Any, Any, None]:
        return self._graph_ops.delete_all_indexes(self)

    async def build_indices_and_constraints(self, delete_existing: bool = False) -> None:
        await self._graph_ops.build_indices_and_constraints(self, delete_existing)

    async def health_check(self) -> None:
        await self.client.verify_connectivity()


class HydraDBDriverSession(GraphDriverSession):
    """Auto-commit session.

    HydraDB rejects Bolt ``BEGIN``. ``execute_write`` invokes the callback
    immediately, and each ``run`` commits on its own.
    """

    provider = GraphProvider.HYDRADB

    def __init__(self, driver: HydraDBDriver, database: str):
        self._driver = driver
        self._database = database

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()

    async def close(self):
        return None

    async def run(self, query: str, **kwargs: Any) -> Any:
        params = dict(kwargs.pop('params', None) or {})
        kwargs.pop('routing_', None)
        kwargs.pop('database_', None)
        params.update(kwargs)
        return await _auto_commit(self._driver.client, query, params, self._database)

    async def execute_write(self, func, *args, **kwargs):
        return await func(self, *args, **kwargs)


async def _auto_commit(
    client: Any, query: str, params: dict[str, Any], database: str
) -> tuple[list[Any], Any, list[Any]]:
    """Run one statement without Bolt BEGIN."""
    session = client.session(database=database)
    try:
        cursor = await session.run(cast(LiteralString, query), params)
        records = [record async for record in cursor]
        summary = await cursor.consume()
        return records, summary, list(cursor.keys())
    finally:
        await session.close()
