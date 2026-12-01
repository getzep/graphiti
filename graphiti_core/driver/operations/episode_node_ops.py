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
from datetime import datetime

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodicNode


async def get_episode_by_uuid(
    driver: GraphDriver,
    uuid: str,
    group_id: str | None = None,
) -> EpisodicNode:
    operations = driver.episode_node_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement episode_node_ops')

    episode = await operations.get_by_uuid(driver, uuid, group_id)
    if group_id is not None and episode.group_id != group_id:
        raise NodeNotFoundError(uuid)
    return episode


async def get_episodes_by_uuids(
    driver: GraphDriver,
    uuids: list[str],
    group_id: str | None = None,
    *,
    require_all: bool = False,
) -> list[EpisodicNode]:
    operations = driver.episode_node_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement episode_node_ops')

    episodes = await operations.get_by_uuids(driver, uuids, group_id)
    if group_id is not None:
        episodes = [episode for episode in episodes if episode.group_id == group_id]
    if require_all:
        found_uuids = {episode.uuid for episode in episodes}
        for uuid in uuids:
            if uuid not in found_uuids:
                raise NodeNotFoundError(uuid)
    return episodes


class EpisodeNodeOperations(ABC):
    @abstractmethod
    async def save(
        self,
        executor: QueryExecutor,
        node: EpisodicNode,
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EpisodicNode],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None: ...

    @abstractmethod
    async def delete(
        self,
        executor: QueryExecutor,
        node: EpisodicNode,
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
    async def delete_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        tx: Transaction | None = None,
        batch_size: int = 100,
    ) -> None: ...

    @abstractmethod
    async def get_by_uuid(
        self,
        executor: QueryExecutor,
        uuid: str,
        group_id: str | None = None,
    ) -> EpisodicNode: ...

    @abstractmethod
    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str | None = None,
    ) -> list[EpisodicNode]: ...

    @abstractmethod
    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[EpisodicNode]: ...

    @abstractmethod
    async def get_by_entity_node_uuid(
        self,
        executor: QueryExecutor,
        entity_node_uuid: str,
    ) -> list[EpisodicNode]: ...

    @abstractmethod
    async def retrieve_episodes(
        self,
        executor: QueryExecutor,
        reference_time: datetime,
        last_n: int = 3,
        group_ids: list[str] | None = None,
        source: str | None = None,
        saga: str | None = None,
    ) -> list[EpisodicNode]: ...
