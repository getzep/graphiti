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
from graphiti_core.utils.datetime_utils import ensure_utc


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
        *,
        valid_at: datetime | None = None,
        created_at: datetime | None = None,
        exclude_uuids: list[str] | None = None,
    ) -> str | None:
        excluded = list(
            dict.fromkeys(
                ([current_episode_uuid] if current_episode_uuid else []) + (exclude_uuids or [])
            )
        )
        if valid_at is None and not exclude_uuids:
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
            return records[0]['uuid'] if records else None

        params: dict[str, Any] = {
            'saga_uuid': saga_uuid,
            'group_id': group_id,
        }
        exclude_clause = ''
        peer_exclude_clause = ''
        if excluded:
            params['exclude_uuids'] = excluded
            exclude_clause = 'NOT e.uuid IN $exclude_uuids'
            peer_exclude_clause = 'NOT peer.uuid IN $exclude_uuids AND '

        where_parts: list[str] = []
        if exclude_clause:
            where_parts.append(exclude_clause)
        if valid_at is not None:
            params['valid_at'] = ensure_utc(valid_at)
            if created_at is not None:
                params['created_at'] = ensure_utc(created_at)
                where_parts.append(
                    '(e.valid_at < $valid_at OR (e.valid_at = $valid_at AND e.created_at <= $created_at))'
                )
            else:
                where_parts.append('e.valid_at <= $valid_at')
        where_sql = f'WHERE {" AND ".join(where_parts)}' if where_parts else ''

        records, _, _ = await executor.execute_query(
            f"""
            MATCH (s:Saga {{uuid: $saga_uuid, group_id: $group_id}})
                  -[:HAS_EPISODE]->(e:Episodic {{group_id: $group_id}})
            {where_sql}
            OPTIONAL MATCH (e)-[:NEXT_EPISODE {{group_id: $group_id}}]->(peer:Episodic {{group_id: $group_id}})<-[:HAS_EPISODE]-(s)
            WHERE {peer_exclude_clause}peer.uuid <> e.uuid AND peer.valid_at = e.valid_at AND peer.created_at = e.created_at
            WITH e, count(peer) AS same_ts_next
            RETURN e.uuid AS uuid, e.valid_at AS valid_at, e.created_at AS created_at, same_ts_next
            ORDER BY valid_at DESC, created_at DESC, same_ts_next ASC, uuid DESC
            LIMIT 1
            """,
            routing_='r',
            **params,
        )
        if records:
            return records[0]['uuid']
        return None

    async def get_next_episode_uuid(
        self,
        executor: QueryExecutor,
        saga_uuid: str,
        current_episode_uuid: str,
        group_id: str,
        *,
        valid_at: datetime | None = None,
        created_at: datetime | None = None,
        after_episode_uuid: str | None = None,
        exclude_uuids: list[str] | None = None,
    ) -> str | None:
        excluded = list(
            dict.fromkeys(
                ([current_episode_uuid] if current_episode_uuid else []) + (exclude_uuids or [])
            )
        )
        params: dict[str, Any] = {
            'saga_uuid': saga_uuid,
            'group_id': group_id,
        }
        if excluded:
            params['exclude_uuids'] = excluded

        if after_episode_uuid is not None:
            params['after_episode_uuid'] = after_episode_uuid
            where_sql = 'WHERE NOT e.uuid IN $exclude_uuids' if excluded else ''
            records, _, _ = await executor.execute_query(
                f"""
                MATCH (s:Saga {{uuid: $saga_uuid, group_id: $group_id}})
                      -[:HAS_EPISODE]->(prev:Episodic {{uuid: $after_episode_uuid, group_id: $group_id}})
                      -[:NEXT_EPISODE {{group_id: $group_id}}]->(e:Episodic {{group_id: $group_id}})
                MATCH (s)-[:HAS_EPISODE]->(e)
                {where_sql}
                RETURN e.uuid AS uuid, e.valid_at AS valid_at, e.created_at AS created_at
                ORDER BY valid_at ASC, created_at ASC, uuid ASC
                LIMIT 1
                """,
                routing_='r',
                **params,
            )
            return records[0]['uuid'] if records else None

        if valid_at is None:
            return None

        params['valid_at'] = ensure_utc(valid_at)
        where_parts: list[str] = []
        peer_exclude_clause = ''
        if excluded:
            where_parts.append('NOT e.uuid IN $exclude_uuids')
            peer_exclude_clause = 'NOT peer.uuid IN $exclude_uuids AND '
        if created_at is not None:
            params['created_at'] = ensure_utc(created_at)
            where_parts.append(
                '(e.valid_at > $valid_at OR (e.valid_at = $valid_at AND e.created_at > $created_at))'
            )
        else:
            where_parts.append('e.valid_at > $valid_at')
        where_sql = f'WHERE {" AND ".join(where_parts)}'

        records, _, _ = await executor.execute_query(
            f"""
            MATCH (s:Saga {{uuid: $saga_uuid, group_id: $group_id}})
                  -[:HAS_EPISODE]->(e:Episodic {{group_id: $group_id}})
            {where_sql}
            OPTIONAL MATCH (s)-[:HAS_EPISODE]->(peer:Episodic {{group_id: $group_id}})-[:NEXT_EPISODE {{group_id: $group_id}}]->(e)
            WHERE {peer_exclude_clause}peer.uuid <> e.uuid AND peer.valid_at = e.valid_at AND peer.created_at = e.created_at
            WITH e, count(peer) AS same_ts_prev
            RETURN e.uuid AS uuid, e.valid_at AS valid_at, e.created_at AS created_at, same_ts_prev
            ORDER BY valid_at ASC, created_at ASC, same_ts_prev ASC, uuid ASC
            LIMIT 1
            """,
            routing_='r',
            **params,
        )
        if records:
            return records[0]['uuid']
        return None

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
