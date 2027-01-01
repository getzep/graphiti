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
from typing import Any

from graphiti_core.driver.driver import GraphDriver, GraphProvider
from graphiti_core.driver.query_executor import QueryExecutor, Transaction
from graphiti_core.helpers import SAFE_CYPHER_IDENTIFIER_PATTERN, validate_node_labels
from graphiti_core.models.nodes.node_db_queries import get_entity_node_return_query
from graphiti_core.nodes import (
    NODE_DEDUP_CANDIDATE_LIMIT,
    EntityNode,
    get_entity_node_from_record,
)


def validate_attribute_lookup(attributes: dict[str, Any], labels: list[str] | None) -> None:
    for property_name in attributes:
        if not SAFE_CYPHER_IDENTIFIER_PATTERN.fullmatch(property_name):
            raise ValueError(f'Invalid attribute name: {property_name}')
    validate_node_labels(labels or [])


class EntityNodeOperations(ABC):
    async def update_summary(
        self, executor: QueryExecutor, uuid: str, group_id: str, summary: str
    ) -> None:
        """Update only the summary of an existing entity in this group."""
        await executor.execute_query(
            """
            MATCH (n:Entity {uuid: $uuid, group_id: $group_id})
            SET n.summary = $summary
            """,
            uuid=uuid,
            group_id=group_id,
            summary=summary,
        )

    @abstractmethod
    async def save(
        self,
        executor: QueryExecutor,
        node: EntityNode,
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def save_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
        tx: Transaction | None = None,
    ) -> None: ...

    @abstractmethod
    async def delete(
        self,
        executor: QueryExecutor,
        node: EntityNode,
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
    ) -> EntityNode: ...

    @abstractmethod
    async def get_by_uuids(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        group_id: str,
    ) -> list[EntityNode]: ...

    @abstractmethod
    async def get_by_group_ids(
        self,
        executor: QueryExecutor,
        group_ids: list[str],
        limit: int | None = None,
        uuid_cursor: str | None = None,
        with_embeddings: bool = False,
    ) -> list[EntityNode]: ...

    async def get_by_names(
        self,
        executor: GraphDriver,
        names: list[str],
        group_ids: list[str],
    ) -> list[EntityNode]:
        if not names or not group_ids:
            return []

        unique_names = sorted({name for name in names if name})
        unique_group_ids = sorted({group_id for group_id in group_ids if group_id})
        if not unique_names or not unique_group_ids:
            return []

        provider = executor.provider
        parameters: dict[str, Any] = {
            'names': unique_names,
            'group_ids': unique_group_ids,
            'routing_': 'r',
        }
        records, _, _ = await executor.execute_query(
            """
            MATCH (n:Entity)
            WHERE n.group_id IN $group_ids
            AND n.name IN $names
            RETURN
            """
            + get_entity_node_return_query(provider),
            **parameters,
        )
        return [get_entity_node_from_record(record) for record in records]

    async def get_by_attribute_values(
        self,
        executor: GraphDriver,
        group_id: str,
        attributes: dict[str, Any],
        labels: list[str] | None = None,
        limit: int = NODE_DEDUP_CANDIDATE_LIMIT,
    ) -> list[EntityNode]:
        if not attributes:
            return []

        validate_attribute_lookup(attributes, labels)
        provider = executor.provider
        if provider not in (GraphProvider.NEO4J, GraphProvider.FALKORDB):
            raise NotImplementedError(f'Attribute lookup is not supported for {provider.value}')

        property_names = list(attributes)
        filtered_labels = [label for label in (labels or []) if label != 'Entity']
        label_query = ''.join(f':{label}' for label in filtered_labels)
        attribute_conditions = [
            f'AND n.`{property_name}` = $attribute_{index}'
            for index, property_name in enumerate(property_names)
        ]
        query = (
            f"""
            MATCH (n:Entity{label_query})
            WHERE n.group_id = $group_id
            {' '.join(attribute_conditions)}
            RETURN
            """
            + get_entity_node_return_query(provider)
            + """
            LIMIT $limit
            """
        )
        parameters = {
            f'attribute_{index}': attributes[property_name]
            for index, property_name in enumerate(property_names)
        }
        parameters.update(group_id=group_id, limit=limit)
        if provider == GraphProvider.NEO4J:
            parameters['routing_'] = 'r'

        records, _, _ = await executor.execute_query(query, **parameters)
        return [get_entity_node_from_record(record) for record in records]

    @abstractmethod
    async def load_embeddings(
        self,
        executor: QueryExecutor,
        node: EntityNode,
        group_id: str,
    ) -> None: ...

    @abstractmethod
    async def load_embeddings_bulk(
        self,
        executor: QueryExecutor,
        nodes: list[EntityNode],
        group_id: str,
    ) -> None: ...

    async def get_episode_mention_count(
        self,
        executor: QueryExecutor,
        node_uuid: str,
        group_id: str,
    ) -> int:
        records, _, _ = await executor.execute_query(
            'MATCH (e:Episodic {group_id: $group_id})-[:MENTIONS]->'
            '(n:Entity {uuid: $uuid, group_id: $group_id}) '
            'RETURN count(*) AS episode_count',
            uuid=node_uuid,
            group_id=group_id,
            routing_='r',
        )
        return records[0]['episode_count'] if records else 0

    async def delete_mentioned_only_by(
        self,
        executor: QueryExecutor,
        uuids: list[str],
        episode_uuid: str,
        group_id: str,
    ) -> list[str]:
        """Delete the entities that no episode other than episode_uuid mentions.

        The mention check and the delete are one statement, so an entity that a concurrent
        add_episode has mentioned since the caller counted its mentions is kept. A backend
        that does not run the writes of add_episode in one transaction can still run this
        statement between the write of an entity and the write of its mention.

        Returns the uuids of the deleted entities.
        """
        if not uuids:
            return []
        records, _, _ = await executor.execute_query(
            """
            MATCH (n:Entity)
            WHERE n.uuid IN $uuids AND n.group_id = $group_id
            OPTIONAL MATCH (other:Episodic {group_id: $group_id})-[:MENTIONS]->(n)
            WHERE other.uuid <> $episode_uuid
            WITH n, count(other) AS other_mentions
            WHERE other_mentions = 0
            WITH n, n.uuid AS uuid
            DETACH DELETE n
            RETURN uuid
            """,
            uuids=uuids,
            episode_uuid=episode_uuid,
            group_id=group_id,
        )
        return [record['uuid'] for record in records]
