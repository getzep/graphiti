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

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.helpers import validate_node_labels


def _validate_entity_labels(labels: str | list[str]) -> list[str]:
    resolved_labels = labels.split(':') if isinstance(labels, str) else labels
    filtered_labels = [label for label in resolved_labels if label]
    validate_node_labels(filtered_labels)
    return filtered_labels


def get_episode_node_save_query(
    provider: GraphProvider, *, include_episode_metadata: bool = False
) -> str:
    match provider:
        case GraphProvider.NEPTUNE:
            query = """
                MERGE (n:Episodic {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, source_description: $source_description, source: $source, content: $content,
                entity_edges: join([x IN coalesce($entity_edges, []) | toString(x) ], '|'), created_at: $created_at, valid_at: $valid_at, episode_metadata: $episode_metadata}
                RETURN n.uuid AS uuid
            """
        case GraphProvider.FALKORDB:
            query = """
                MERGE (n:Episodic {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, source_description: $source_description, source: $source, content: $content,
                entity_edges: $entity_edges, created_at: $created_at, valid_at: $valid_at, episode_metadata: $episode_metadata}
                RETURN n.uuid AS uuid
            """
        case _:  # Neo4j
            query = """
                MERGE (n:Episodic {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, source_description: $source_description, source: $source, content: $content,
                entity_edges: $entity_edges, created_at: $created_at, valid_at: $valid_at, episode_metadata: $episode_metadata}
                RETURN n.uuid AS uuid
            """
    if not include_episode_metadata:
        query = query.replace(', episode_metadata: $episode_metadata', '')
    return query


def get_episode_node_save_bulk_query(provider: GraphProvider) -> str:
    match provider:
        case GraphProvider.NEPTUNE:
            return """
                UNWIND $episodes AS episode
                MERGE (n:Episodic {uuid: episode.uuid})
                SET n = {uuid: episode.uuid, name: episode.name, group_id: episode.group_id, source_description: episode.source_description,
                    source: episode.source, content: episode.content,
                entity_edges: join([x IN coalesce(episode.entity_edges, []) | toString(x) ], '|'), created_at: episode.created_at, valid_at: episode.valid_at, episode_metadata: episode.episode_metadata}
                RETURN n.uuid AS uuid
            """
        case GraphProvider.FALKORDB:
            return """
                UNWIND $episodes AS episode
                MERGE (n:Episodic {uuid: episode.uuid})
                SET n = {uuid: episode.uuid, name: episode.name, group_id: episode.group_id, source_description: episode.source_description, source: episode.source, content: episode.content, 
                entity_edges: episode.entity_edges, created_at: episode.created_at, valid_at: episode.valid_at, episode_metadata: episode.episode_metadata}
                RETURN n.uuid AS uuid
            """
        case _:  # Neo4j
            return """
                UNWIND $episodes AS episode
                MERGE (n:Episodic {uuid: episode.uuid})
                SET n = {uuid: episode.uuid, name: episode.name, group_id: episode.group_id, source_description: episode.source_description, source: episode.source, content: episode.content, 
                entity_edges: episode.entity_edges, created_at: episode.created_at, valid_at: episode.valid_at, episode_metadata: episode.episode_metadata}
                RETURN n.uuid AS uuid
            """


EPISODIC_NODE_RETURN = """
    e.uuid AS uuid,
    e.name AS name,
    e.group_id AS group_id,
    e.created_at AS created_at,
    e.source AS source,
    e.source_description AS source_description,
    e.content AS content,
    e.valid_at AS valid_at,
    e.entity_edges AS entity_edges,
    e.episode_metadata AS episode_metadata
"""

EPISODIC_NODE_RETURN_NEPTUNE = """
    e.content AS content,
    e.created_at AS created_at,
    e.valid_at AS valid_at,
    e.uuid AS uuid,
    e.name AS name,
    e.group_id AS group_id,
    e.source_description AS source_description,
    e.source AS source,
    split(e.entity_edges, ",") AS entity_edges,
    e.episode_metadata AS episode_metadata
"""


def get_entity_node_save_query(provider: GraphProvider, labels: str) -> str:
    validated_labels = _validate_entity_labels(labels)
    labels = ':'.join(validated_labels)

    match provider:
        case GraphProvider.FALKORDB:
            return f"""
                MERGE (n:Entity {{uuid: $entity_data.uuid}})
                SET n:{labels}
                SET n = $entity_data
                SET n.name_embedding = vecf32($entity_data.name_embedding)
                RETURN n.uuid AS uuid
            """
        case GraphProvider.NEPTUNE:
            label_subquery = ''
            for label in validated_labels:
                label_subquery += f' SET n:{label}\n'
            return f"""
                MERGE (n:Entity {{uuid: $entity_data.uuid}})
                {label_subquery}
                SET n = removeKeyFromMap(removeKeyFromMap($entity_data, "labels"), "name_embedding")
                SET n.name_embedding = join([x IN coalesce($entity_data.name_embedding, []) | toString(x) ], ",")
                RETURN n.uuid AS uuid
            """
        case GraphProvider.RELATE:
            return f"""
                MERGE (n:Entity {{uuid: $entity_data.uuid}})
                SET n:{labels}
                SET n = $entity_data
                SET n.labels = null
                RETURN n.uuid AS uuid
            """
        case _:
            return (
                f"""
                MERGE (n:Entity {{uuid: $entity_data.uuid}})
                SET n:{labels}
                SET n = $entity_data
                """
                + 'WITH n CALL db.create.setNodeVectorProperty(n, "name_embedding", $entity_data.name_embedding)'
                + """
                RETURN n.uuid AS uuid
            """
            )


def get_entity_node_save_bulk_query(provider: GraphProvider, nodes: list[dict]) -> str | Any:
    for node in nodes:
        _validate_entity_labels(node.get('labels', []))

    match provider:
        case GraphProvider.FALKORDB:
            queries = []
            for node in nodes:
                # Exclude the labels list so it is not persisted as a node property
                # by `SET n = node`.
                node_data = {k: v for k, v in node.items() if k != 'labels'}
                # Apply all labels in a single query instead of one query per label.
                label_expr = ':'.join(node['labels']) if node['labels'] else 'Entity'
                queries.append(
                    (
                        f"""
                        UNWIND $nodes AS node
                        MERGE (n:Entity {{uuid: node.uuid}})
                        SET n:{label_expr}
                        SET n = node
                        WITH n, node
                        SET n.name_embedding = vecf32(node.name_embedding)
                        RETURN n.uuid AS uuid
                        """,
                        {'nodes': [node_data]},
                    )
                )
            return queries
        case GraphProvider.NEPTUNE:
            queries = []
            for node in nodes:
                labels = ''
                for label in node['labels']:
                    labels += f' SET n:{label}\n'
                queries.append(
                    f"""
                        UNWIND $nodes AS node
                        MERGE (n:Entity {{uuid: node.uuid}})
                        {labels}
                        SET n = removeKeyFromMap(removeKeyFromMap(node, "labels"), "name_embedding")
                        SET n.name_embedding = join([x IN coalesce(node.name_embedding, []) | toString(x) ], ",")
                        RETURN n.uuid AS uuid
                    """
                )
            return queries
        case GraphProvider.RELATE:
            return """
                UNWIND $nodes AS node
                MERGE (n:Entity {uuid: node.uuid})
                SET n:$(node.labels)
                SET n = node
                SET n.labels = null
                RETURN n.uuid AS uuid
            """
        case _:  # Neo4j
            return """
                    UNWIND $nodes AS node
                    MERGE (n:Entity {uuid: node.uuid})
                    SET n:$(node.labels)
                    SET n = node
                    WITH n, node CALL db.create.setNodeVectorProperty(n, "name_embedding", node.name_embedding)
                RETURN n.uuid AS uuid
            """


def get_entity_node_update_bulk_query(provider: GraphProvider, nodes: list[dict]) -> str | Any:
    """Return the bulk save query of the provider, with `MATCH` in the place of `MERGE`.

    The query changes a node that exists and creates nothing. Concurrent ingestion
    uses it to update a stored node, so that a node that a different writer deleted
    is not created again. The result has the form of `get_entity_node_save_bulk_query`.
    """

    def to_update(query: str) -> str:
        if query.count('MERGE (n:Entity {uuid: ') != 1:
            raise ValueError(f'no update query for the entity node save query of {provider}')
        return query.replace('MERGE (n:Entity {uuid: ', 'MATCH (n:Entity {uuid: ')

    queries = get_entity_node_save_bulk_query(provider, nodes)
    if isinstance(queries, str):
        return to_update(queries)
    return [
        (to_update(query[0]), query[1]) if isinstance(query, tuple) else to_update(query)
        for query in queries
    ]


def get_entity_node_return_query(provider: GraphProvider) -> str:
    # `name_embedding` is not returned by default and must be loaded manually using `load_name_embedding()`.
    return """
        n.uuid AS uuid,
        n.name AS name,
        n.group_id AS group_id,
        n.created_at AS created_at,
        n.summary AS summary,
        labels(n) AS labels,
        properties(n) AS attributes
    """


def get_community_node_save_query(provider: GraphProvider) -> str:
    match provider:
        case GraphProvider.FALKORDB:
            return """
                MERGE (n:Community {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, summary: $summary, created_at: $created_at, name_embedding: vecf32($name_embedding)}
                RETURN n.uuid AS uuid
            """
        case GraphProvider.NEPTUNE:
            return """
                MERGE (n:Community {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, summary: $summary, created_at: $created_at}
                SET n.name_embedding = join([x IN coalesce($name_embedding, []) | toString(x) ], ",")
                RETURN n.uuid AS uuid
            """
        case GraphProvider.RELATE:
            return """
                MERGE (n:Community {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, summary: $summary, created_at: $created_at, name_embedding: $name_embedding}
                RETURN n.uuid AS uuid
            """
        case _:  # Neo4j
            return """
                MERGE (n:Community {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, summary: $summary, created_at: $created_at}
                WITH n CALL db.create.setNodeVectorProperty(n, "name_embedding", $name_embedding)
                RETURN n.uuid AS uuid
            """


def get_community_node_save_bulk_query(provider: GraphProvider) -> str:
    match provider:
        case GraphProvider.FALKORDB:
            return """
                UNWIND $communities AS community
                MERGE (n:Community {uuid: community.uuid})
                SET n = {uuid: community.uuid, name: community.name, group_id: community.group_id,
                    summary: community.summary, created_at: community.created_at,
                    name_embedding: vecf32(community.name_embedding)}
                RETURN n.uuid AS uuid
            """
        case GraphProvider.NEPTUNE:
            return """
                UNWIND $communities AS community
                MERGE (n:Community {uuid: community.uuid})
                SET n = {uuid: community.uuid, name: community.name, group_id: community.group_id,
                    summary: community.summary, created_at: community.created_at}
                RETURN n.uuid AS uuid
            """
        case _:
            return """
                UNWIND $communities AS community
                MERGE (n:Community {uuid: community.uuid})
                SET n = {uuid: community.uuid, name: community.name, group_id: community.group_id,
                    summary: community.summary, created_at: community.created_at}
                WITH n CALL db.create.setNodeVectorProperty(
                    n, "name_embedding", community.name_embedding
                )
                RETURN n.uuid AS uuid
            """


COMMUNITY_NODE_RETURN = """
    c.uuid AS uuid,
    c.name AS name,
    c.group_id AS group_id,
    c.created_at AS created_at,
    c.name_embedding AS name_embedding,
    c.summary AS summary
"""

COMMUNITY_NODE_RETURN_NEPTUNE = """
    n.uuid AS uuid,
    n.name AS name,
    [x IN split(n.name_embedding, ",") | toFloat(x)] AS name_embedding,
    n.group_id AS group_id,
    n.summary AS summary,
    n.created_at AS created_at
"""


def get_saga_node_save_query(provider: GraphProvider) -> str:
    match provider:
        case _:  # Neo4j, FalkorDB, Neptune
            return """
                MERGE (n:Saga {uuid: $uuid})
                SET n = {uuid: $uuid, name: $name, group_id: $group_id, created_at: $created_at, summary: $summary, first_episode_uuid: $first_episode_uuid, last_episode_uuid: $last_episode_uuid, last_summarized_at: $last_summarized_at, last_summarized_episode_valid_at: $last_summarized_episode_valid_at}
                RETURN n.uuid AS uuid
            """


def get_saga_node_save_bulk_query() -> str:
    return """
        UNWIND $sagas AS saga
        MERGE (n:Saga {uuid: saga.uuid})
        SET n = {
            uuid: saga.uuid,
            name: saga.name,
            group_id: saga.group_id,
            created_at: saga.created_at,
            summary: saga.summary,
            first_episode_uuid: saga.first_episode_uuid,
            last_episode_uuid: saga.last_episode_uuid,
            last_summarized_at: saga.last_summarized_at,
            last_summarized_episode_valid_at: saga.last_summarized_episode_valid_at
        }
        RETURN n.uuid AS uuid
    """


SAGA_NODE_RETURN = """
    s.uuid AS uuid,
    s.name AS name,
    s.group_id AS group_id,
    s.created_at AS created_at,
    s.summary AS summary,
    s.first_episode_uuid AS first_episode_uuid,
    s.last_episode_uuid AS last_episode_uuid,
    s.last_summarized_at AS last_summarized_at,
    s.last_summarized_episode_valid_at AS last_summarized_episode_valid_at
"""

SAGA_NODE_RETURN_NEPTUNE = """
    s.uuid AS uuid,
    s.name AS name,
    s.group_id AS group_id,
    s.created_at AS created_at,
    s.summary AS summary,
    s.first_episode_uuid AS first_episode_uuid,
    s.last_episode_uuid AS last_episode_uuid,
    s.last_summarized_at AS last_summarized_at,
    s.last_summarized_episode_valid_at AS last_summarized_episode_valid_at
"""
