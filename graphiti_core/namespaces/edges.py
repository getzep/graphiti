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

from typing import Any

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.operations.has_episode_edge_ops import HasEpisodeEdgeOperations
from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
from graphiti_core.driver.query_executor import Transaction
from graphiti_core.edges import (
    CommunityEdge,
    Edge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.embedder import EmbedderClient
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.helpers import require_group_id, require_group_ids
from graphiti_core.namespaces.routing import route_grouped_namespace


@route_grouped_namespace
class EntityEdgeNamespace:
    """Namespace for entity edge operations. Accessed as ``graphiti.edges.entity``."""

    def __init__(
        self,
        driver: GraphDriver,
        ops: EntityEdgeOperations,
        embedder: EmbedderClient,
    ):
        self._driver = driver
        self._ops = ops
        self._embedder = embedder

    async def save(
        self,
        edge: EntityEdge,
        tx: Transaction | None = None,
    ) -> EntityEdge:
        require_group_id(edge.group_id)
        await edge.generate_embedding(self._embedder)
        await self._ops.save(self._driver, edge, tx=tx)
        return edge

    async def update(
        self,
        uuid: str,
        *,
        group_id: str,
        fact: str | None = None,
        attributes: dict[str, Any] | None = None,
        tx: Transaction | None = None,
    ) -> EntityEdge:
        """The read runs outside `tx`, and concurrent updates to one record use last-writer-wins.
        The update generates the embedding again from the saved fact with the configured embedder."""
        group_id = require_group_id(group_id)
        if fact is None and attributes is None:
            raise ValueError('At least one field must be provided')

        edge = await self._ops.get_by_uuid(self._driver, uuid, group_id)
        fact_changed = fact is not None and fact != edge.fact
        if fact is not None:
            edge.fact = fact
        if attributes is not None:
            edge.attributes = attributes
        if fact_changed or edge.fact_embedding is None:
            await edge.generate_embedding(self._embedder)
        await self._ops.save(self._driver, edge, tx=tx)
        return edge

    async def save_bulk(
        self,
        edges: list[EntityEdge],
        tx: Transaction | None = None,
    ) -> None:
        for edge in edges:
            require_group_id(edge.group_id)
        await self._ops.save_bulk(self._driver, edges, tx=tx)

    async def delete(
        self,
        edge: EntityEdge,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(edge.group_id)
        await self._ops.delete(self._driver, edge, tx=tx)

    async def delete_by_uuids(
        self,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(group_id)
        await self._ops.delete_by_uuids(self._driver, uuids, group_id=group_id, tx=tx)

    async def delete_by_group_id(
        self,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        group_id = require_group_id(group_id)
        await self._ops.delete_by_group_id(self._driver, group_id, tx=tx, batch_size=batch_size)

    async def get_by_uuid(
        self,
        uuid: str,
        group_id: str,
    ) -> EntityEdge:
        return await self._ops.get_by_uuid(self._driver, uuid, require_group_id(group_id))

    async def get_by_uuids(
        self,
        uuids: list[str],
        group_id: str,
    ) -> list[EntityEdge]:
        return await self._ops.get_by_uuids(self._driver, uuids, require_group_id(group_id))

    async def get_by_group_ids(
        self,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[EntityEdge]:
        return await self._ops.get_by_group_ids(
            self._driver, require_group_ids(group_ids), limit, uuid_cursor, with_embeddings
        )

    async def get_between_nodes(
        self,
        source_node_uuid: str,
        target_node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]:
        return await self._ops.get_between_nodes(
            self._driver, source_node_uuid, target_node_uuid, require_group_id(group_id)
        )

    async def get_by_node_uuid(self, node_uuid: str, group_id: str) -> list[EntityEdge]:
        return await self._ops.get_by_node_uuid(self._driver, node_uuid, require_group_id(group_id))

    async def load_embeddings(self, edge: EntityEdge, group_id: str) -> None:
        require_group_id(group_id)
        await self._ops.load_embeddings(self._driver, edge, group_id=group_id)

    async def load_fact_embedding(self, edge: EntityEdge, group_id: str) -> None:
        require_group_id(group_id)
        await self._ops.load_embeddings(self._driver, edge, group_id=group_id)

    async def load_embeddings_bulk(
        self,
        edges: list[EntityEdge],
        group_id: str,
    ) -> None:
        require_group_id(group_id)
        await self._ops.load_embeddings_bulk(self._driver, edges, group_id)


@route_grouped_namespace
class EpisodicEdgeNamespace:
    """Namespace for episodic edge operations. Accessed as ``graphiti.edges.episodic``."""

    def __init__(self, driver: GraphDriver, ops: EpisodicEdgeOperations):
        self._driver = driver
        self._ops = ops

    async def save(
        self,
        edge: EpisodicEdge,
        tx: Transaction | None = None,
    ) -> EpisodicEdge:
        require_group_id(edge.group_id)
        await self._ops.save(self._driver, edge, tx=tx)
        return edge

    async def save_bulk(
        self,
        edges: list[EpisodicEdge],
        tx: Transaction | None = None,
    ) -> None:
        await self._ops.save_bulk(self._driver, edges, tx=tx)

    async def delete(
        self,
        edge: EpisodicEdge,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(edge.group_id)
        await self._ops.delete(self._driver, edge, tx=tx)

    async def delete_by_uuids(
        self,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(group_id)
        await self._ops.delete_by_uuids(self._driver, uuids, group_id=group_id, tx=tx)

    async def delete_by_group_id(
        self,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        group_id = require_group_id(group_id)
        await self._ops.delete_by_group_id(self._driver, group_id, tx=tx, batch_size=batch_size)

    async def get_by_uuid(self, uuid: str, group_id: str) -> EpisodicEdge:
        return await self._ops.get_by_uuid(self._driver, uuid, require_group_id(group_id))

    async def get_by_uuids(self, uuids: list[str], group_id: str) -> list[EpisodicEdge]:
        return await self._ops.get_by_uuids(self._driver, uuids, require_group_id(group_id))

    async def get_by_group_ids(
        self,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EpisodicEdge]:
        return await self._ops.get_by_group_ids(
            self._driver, require_group_ids(group_ids), limit, uuid_cursor
        )


@route_grouped_namespace
class CommunityEdgeNamespace:
    """Namespace for community edge operations. Accessed as ``graphiti.edges.community``."""

    def __init__(self, driver: GraphDriver, ops: CommunityEdgeOperations):
        self._driver = driver
        self._ops = ops

    async def save(
        self,
        edge: CommunityEdge,
        tx: Transaction | None = None,
    ) -> CommunityEdge:
        require_group_id(edge.group_id)
        await self._ops.save(self._driver, edge, tx=tx)
        return edge

    async def save_bulk(
        self,
        edges: list[CommunityEdge],
        tx: Transaction | None = None,
    ) -> None:
        for edge in edges:
            require_group_id(edge.group_id)
        await self._ops.save_bulk(self._driver, edges, tx=tx)

    async def delete(
        self,
        edge: CommunityEdge,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(edge.group_id)
        await self._ops.delete(self._driver, edge, tx=tx)

    async def delete_by_uuids(
        self,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(group_id)
        await self._ops.delete_by_uuids(self._driver, uuids, group_id=group_id, tx=tx)

    async def delete_by_group_id(
        self,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        group_id = require_group_id(group_id)
        await self._ops.delete_by_group_id(self._driver, group_id, tx=tx, batch_size=batch_size)

    async def get_by_uuid(self, uuid: str, group_id: str) -> CommunityEdge:
        return await self._ops.get_by_uuid(self._driver, uuid, require_group_id(group_id))

    async def get_by_uuids(self, uuids: list[str], group_id: str) -> list[CommunityEdge]:
        return await self._ops.get_by_uuids(self._driver, uuids, require_group_id(group_id))

    async def get_by_group_ids(
        self,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[CommunityEdge]:
        return await self._ops.get_by_group_ids(
            self._driver, require_group_ids(group_ids), limit, uuid_cursor
        )


@route_grouped_namespace
class HasEpisodeEdgeNamespace:
    """Namespace for has_episode edge operations. Accessed as ``graphiti.edges.has_episode``."""

    def __init__(self, driver: GraphDriver, ops: HasEpisodeEdgeOperations):
        self._driver = driver
        self._ops = ops

    async def save(
        self,
        edge: HasEpisodeEdge,
        tx: Transaction | None = None,
    ) -> HasEpisodeEdge:
        require_group_id(edge.group_id)
        await self._ops.save(self._driver, edge, tx=tx)
        return edge

    async def save_bulk(
        self,
        edges: list[HasEpisodeEdge],
        tx: Transaction | None = None,
    ) -> None:
        for edge in edges:
            require_group_id(edge.group_id)
        await self._ops.save_bulk(self._driver, edges, tx=tx)

    async def delete(
        self,
        edge: HasEpisodeEdge,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(edge.group_id)
        await self._ops.delete(self._driver, edge, tx=tx)

    async def delete_by_uuids(
        self,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(group_id)
        await self._ops.delete_by_uuids(self._driver, uuids, group_id=group_id, tx=tx)

    async def delete_by_group_id(
        self,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        group_id = require_group_id(group_id)
        await self._ops.delete_by_group_id(self._driver, group_id, tx=tx, batch_size=batch_size)

    async def get_by_uuid(self, uuid: str, group_id: str) -> HasEpisodeEdge:
        return await self._ops.get_by_uuid(self._driver, uuid, require_group_id(group_id))

    async def get_by_uuids(self, uuids: list[str], group_id: str) -> list[HasEpisodeEdge]:
        return await self._ops.get_by_uuids(self._driver, uuids, require_group_id(group_id))

    async def get_by_group_ids(
        self,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[HasEpisodeEdge]:
        return await self._ops.get_by_group_ids(
            self._driver, require_group_ids(group_ids), limit, uuid_cursor
        )


@route_grouped_namespace
class NextEpisodeEdgeNamespace:
    """Namespace for next_episode edge operations. Accessed as ``graphiti.edges.next_episode``."""

    def __init__(self, driver: GraphDriver, ops: NextEpisodeEdgeOperations):
        self._driver = driver
        self._ops = ops

    async def save(
        self,
        edge: NextEpisodeEdge,
        tx: Transaction | None = None,
    ) -> NextEpisodeEdge:
        require_group_id(edge.group_id)
        await self._ops.save(self._driver, edge, tx=tx)
        return edge

    async def save_bulk(
        self,
        edges: list[NextEpisodeEdge],
        tx: Transaction | None = None,
    ) -> None:
        for edge in edges:
            require_group_id(edge.group_id)
        await self._ops.save_bulk(self._driver, edges, tx=tx)

    async def delete(
        self,
        edge: NextEpisodeEdge,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(edge.group_id)
        await self._ops.delete(self._driver, edge, tx=tx)

    async def delete_by_uuids(
        self,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None:
        require_group_id(group_id)
        await self._ops.delete_by_uuids(self._driver, uuids, group_id=group_id, tx=tx)

    async def delete_by_group_id(
        self,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None:
        group_id = require_group_id(group_id)
        await self._ops.delete_by_group_id(self._driver, group_id, tx=tx, batch_size=batch_size)

    async def get_by_uuid(self, uuid: str, group_id: str) -> NextEpisodeEdge:
        return await self._ops.get_by_uuid(self._driver, uuid, require_group_id(group_id))

    async def get_by_uuids(self, uuids: list[str], group_id: str) -> list[NextEpisodeEdge]:
        return await self._ops.get_by_uuids(self._driver, uuids, require_group_id(group_id))

    async def get_by_group_ids(
        self,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[NextEpisodeEdge]:
        return await self._ops.get_by_group_ids(
            self._driver, require_group_ids(group_ids), limit, uuid_cursor
        )


@route_grouped_namespace
class EdgeNamespace:
    """Namespace for all edge operations. Accessed as ``graphiti.edges``.

    Each edge operation has a sub-namespace.
    """

    entity: EntityEdgeNamespace
    episodic: EpisodicEdgeNamespace
    community: CommunityEdgeNamespace
    has_episode: HasEpisodeEdgeNamespace
    next_episode: NextEpisodeEdgeNamespace

    def __init__(self, driver: GraphDriver, embedder: EmbedderClient):
        self._driver = driver
        self.entity = EntityEdgeNamespace(driver, driver.entity_edge_ops, embedder)
        self.episodic = EpisodicEdgeNamespace(driver, driver.episodic_edge_ops)
        self.community = CommunityEdgeNamespace(driver, driver.community_edge_ops)
        self.has_episode = HasEpisodeEdgeNamespace(driver, driver.has_episode_edge_ops)
        self.next_episode = NextEpisodeEdgeNamespace(driver, driver.next_episode_edge_ops)

    async def save(self, edge: Edge, tx: Transaction | None = None) -> Edge:
        require_group_id(edge.group_id)
        if isinstance(edge, EntityEdge):
            return await self.entity.save(edge, tx=tx)
        if isinstance(edge, EpisodicEdge):
            return await self.episodic.save(edge, tx=tx)
        if isinstance(edge, CommunityEdge):
            return await self.community.save(edge, tx=tx)
        if isinstance(edge, HasEpisodeEdge):
            return await self.has_episode.save(edge, tx=tx)
        if isinstance(edge, NextEpisodeEdge):
            return await self.next_episode.save(edge, tx=tx)
        raise NotImplementedError(f'No edge namespace supports {type(edge).__name__}')

    async def delete(self, edge: Edge, tx: Transaction | None = None) -> None:
        require_group_id(edge.group_id)
        if isinstance(edge, HasEpisodeEdge):
            await self.has_episode.delete(edge, tx=tx)
        elif isinstance(edge, NextEpisodeEdge):
            await self.next_episode.delete(edge, tx=tx)
        elif tx is not None and isinstance(edge, EntityEdge):
            await self.entity.delete(edge, tx=tx)
        elif tx is not None and isinstance(edge, EpisodicEdge):
            await self.episodic.delete(edge, tx=tx)
        elif tx is not None and isinstance(edge, CommunityEdge):
            await self.community.delete(edge, tx=tx)
        else:
            await self.delete_by_uuids([edge.uuid], edge.group_id)

    async def get_by_uuid(self, uuid: str, group_id: str) -> Edge:
        group_id = require_group_id(group_id)
        namespaces = (
            self.entity,
            self.episodic,
            self.community,
            self.has_episode,
            self.next_episode,
        )
        for namespace in namespaces:
            try:
                return await namespace.get_by_uuid(uuid, group_id)
            except EdgeNotFoundError:
                continue
        raise EdgeNotFoundError(uuid)

    async def get_by_uuids(self, uuids: list[str], group_id: str) -> list[Edge]:
        group_id = require_group_id(group_id)
        edges: list[Edge] = []
        for namespace in (
            self.entity,
            self.episodic,
            self.community,
            self.has_episode,
            self.next_episode,
        ):
            try:
                edges.extend(await namespace.get_by_uuids(uuids, group_id))
            except EdgeNotFoundError:
                continue
        return edges

    async def delete_by_uuids(self, uuids: list[str], group_id: str) -> None:
        group_id = require_group_id(group_id)
        await self.entity.delete_by_uuids(uuids, group_id)
        await self.episodic.delete_by_uuids(uuids, group_id)
        await self.community.delete_by_uuids(uuids, group_id)
        await self.has_episode.delete_by_uuids(uuids, group_id)
        await self.next_episode.delete_by_uuids(uuids, group_id)
