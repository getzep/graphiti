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
from typing import Any

from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.nodes import SagaNode, get_saga_node_from_record


class SagaNodeOperations(ABC):
    @abstractmethod
    async def save(
        self,
        executor: QueryExecutor,
        node: SagaNode,
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[SagaNode],
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def delete(
        self,
        executor: QueryExecutor,
        node: SagaNode,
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
    ) -> SagaNode: ...

    @abstractmethod
    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[SagaNode]: ...

    @abstractmethod
    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
    ) -> list[SagaNode]: ...

    async def get_by_name(
        self,
        executor: QueryExecutor,
        name: str,
        group_id: str,
    ) -> SagaNode | None:
        records, _, _ = await executor.execute_query(
            """
            MATCH (s:Saga {name: $name, group_id: $group_id})
            RETURN s.uuid AS uuid, s.name AS name, s.group_id AS group_id, s.created_at AS created_at,
                   s.summary AS summary, s.first_episode_uuid AS first_episode_uuid,
                   s.last_episode_uuid AS last_episode_uuid,
                   s.last_summarized_at AS last_summarized_at,
                   s.last_summarized_episode_valid_at AS last_summarized_episode_valid_at,
                   s.last_summarized_episode_uuid AS last_summarized_episode_uuid
            """,
            name=name,
            group_id=group_id,
            routing_='r',
        )

        return get_saga_node_from_record(records[0]) if records else None

    async def get_previous_episode_uuid(
        self,
        executor: QueryExecutor,
        saga_uuid: str,
        current_episode_uuid: str,
        group_id: str,
    ) -> str | None:
        records, _, _ = await executor.execute_query(
            """
            MATCH (s:Saga {uuid: $saga_uuid, group_id: $group_id})
                  -[:HAS_EPISODE]->(e:Episodic {group_id: $group_id})
            WHERE e.uuid <> $current_episode_uuid
            RETURN e.uuid AS uuid
            ORDER BY e.valid_at DESC, e.created_at DESC
            LIMIT 1
            """,
            saga_uuid=saga_uuid,
            current_episode_uuid=current_episode_uuid,
            group_id=group_id,
            routing_='r',
        )
        if records:
            return records[0]['uuid']
        return None

    async def forget_episode(
        self,
        executor: QueryExecutor,
        episode_uuid: str,
        group_id: str,
    ) -> None:
        """Remove what the sagas of an episode keep about it. Call this before the episode
        is deleted.

        summarize_saga extends the stored summary, so a summary that covers the episode is
        cleared with its watermarks. The next summarize_saga call starts again from the
        remaining episodes.
        """
        await executor.execute_query(
            """
            MATCH (s:Saga {group_id: $group_id})
                  -[:HAS_EPISODE]->(e:Episodic {uuid: $episode_uuid, group_id: $group_id})
            WHERE s.last_summarized_at IS NULL OR e.created_at <= s.last_summarized_at
            SET s.summary = '',
                s.last_summarized_at = null,
                s.last_summarized_episode_uuid = null,
                s.last_summarized_episode_valid_at = null
            """,
            episode_uuid=episode_uuid,
            group_id=group_id,
        )
        await executor.execute_query(
            """
            MATCH (s:Saga {group_id: $group_id})
                  -[:HAS_EPISODE]->(:Episodic {uuid: $episode_uuid, group_id: $group_id})
            WHERE s.first_episode_uuid = $episode_uuid OR s.last_episode_uuid = $episode_uuid
            OPTIONAL MATCH (s)-[:HAS_EPISODE]->(e:Episodic {group_id: $group_id})
            WHERE e.uuid <> $episode_uuid
            WITH s, e
            ORDER BY e.valid_at ASC, e.created_at ASC
            WITH s, collect(e.uuid) AS uuids
            SET s.first_episode_uuid = CASE WHEN s.first_episode_uuid = $episode_uuid
                    THEN uuids[0] ELSE s.first_episode_uuid END,
                s.last_episode_uuid = CASE WHEN s.last_episode_uuid = $episode_uuid
                    THEN uuids[size(uuids) - 1] ELSE s.last_episode_uuid END
            """,
            episode_uuid=episode_uuid,
            group_id=group_id,
        )

    async def get_episodes_for_summary(
        self,
        executor: QueryExecutor,
        saga_uuid: str,
        group_id: str,
        since: datetime | None,
        limit: int,
        after_uuid: str | None = None,
    ) -> list[dict[str, Any]]:
        if since is not None and after_uuid is not None:
            records, _, _ = await executor.execute_query(
                """
                MATCH (s:Saga {uuid: $saga_uuid, group_id: $group_id})
                      -[:HAS_EPISODE]->(e:Episodic {group_id: $group_id})
                WHERE e.group_id = s.group_id AND e.created_at IS NOT NULL
                      AND (e.created_at > $since OR (e.created_at = $since AND e.uuid > $after_uuid))
                RETURN e.content AS content, e.valid_at AS valid_at, e.created_at AS created_at,
                       e.uuid AS uuid
                ORDER BY e.created_at ASC, e.uuid ASC
                LIMIT $limit
                """,
                saga_uuid=saga_uuid,
                group_id=group_id,
                since=since,
                after_uuid=after_uuid,
                limit=limit,
                routing_='r',
            )
        elif since is not None:
            # Legacy sagas saved before last_summarized_episode_uuid existed have
            # after_uuid=None. Include episodes tied with `since` so any previously
            # deferred episodes at that timestamp are recovered; once summarized,
            # last_summarized_episode_uuid is persisted and subsequent runs use the
            # strict composite (created_at, uuid) cursor above.
            records, _, _ = await executor.execute_query(
                """
                MATCH (s:Saga {uuid: $saga_uuid, group_id: $group_id})
                      -[:HAS_EPISODE]->(e:Episodic {group_id: $group_id})
                WHERE e.group_id = s.group_id AND e.created_at IS NOT NULL
                      AND e.created_at >= $since
                RETURN e.content AS content, e.valid_at AS valid_at, e.created_at AS created_at,
                       e.uuid AS uuid
                ORDER BY e.created_at ASC, e.uuid ASC
                LIMIT $limit
                """,
                saga_uuid=saga_uuid,
                group_id=group_id,
                since=since,
                limit=limit,
                routing_='r',
            )
        else:
            records, _, _ = await executor.execute_query(
                """
                MATCH (s:Saga {uuid: $saga_uuid, group_id: $group_id})
                      -[:HAS_EPISODE]->(e:Episodic {group_id: $group_id})
                WHERE e.group_id = s.group_id AND e.created_at IS NOT NULL
                RETURN e.content AS content, e.valid_at AS valid_at, e.created_at AS created_at,
                       e.uuid AS uuid
                ORDER BY e.created_at ASC, e.uuid ASC
                LIMIT $limit
                """,
                saga_uuid=saga_uuid,
                group_id=group_id,
                limit=limit,
                routing_='r',
            )
        return records
