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

from abc import ABC, abstractmethod

from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.edges import EntityEdge


class EntityEdgeOperations(ABC):
    @abstractmethod
    async def save(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def save_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def delete(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def delete_by_group_id(
        self,
        executor: QueryExecutor,
        group_id: str,
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None: ...

    @abstractmethod
    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
        group_id: str,
    ) -> EntityEdge: ...

    @abstractmethod
    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[EntityEdge]: ...

    @abstractmethod
    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[EntityEdge]: ...

    @abstractmethod
    async def get_between_nodes(
        self,
        executor: QueryExecutor,
        source_node_uuid: str,
        target_node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]: ...

    @abstractmethod
    async def get_by_node_uuid(
        self,
        executor: QueryExecutor,
        node_uuid: str,
        group_id: str,
    ) -> list[EntityEdge]: ...

    @abstractmethod
    async def load_embeddings(
        self,
        executor: QueryExecutor,
        edge: EntityEdge,
        group_id: str,
    ) -> None: ...

    @abstractmethod
    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        edges: list[EntityEdge],
        group_id: str,
    ) -> None: ...

    async def remove_episode_from_edges(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        episode_uuid: str,
        group_id: str,
    ) -> list[str]:
        """Remove episode_uuid from the episodes of the edges, and delete the edges that
        no episode supports after that.

        One statement reads and writes the episodes of each edge, so an episode that a
        concurrent add_episode has added to an edge is kept, and the edge with it. An edge
        whose episodes do not include episode_uuid does not change.

        Returns the uuids of the deleted edges.
        """
        if not uuids:
            return []
        records, _, _ = await executor.execute_query(
            """
            MATCH (:Entity)-[e:RELATES_TO]->(:Entity)
            WHERE e.uuid IN $uuids AND e.group_id = $group_id AND $episode_uuid IN e.episodes
            SET e.episodes = [episode IN e.episodes WHERE episode <> $episode_uuid]
            WITH e, e.uuid AS uuid
            WHERE size(e.episodes) = 0
            DELETE e
            RETURN uuid
            """,
            uuids=uuids,
            episode_uuid=episode_uuid,
            group_id=group_id,
        )
        return [record['uuid'] for record in records]
