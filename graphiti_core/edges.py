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

import logging
from abc import ABC
from datetime import datetime
from time import time
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from graphiti_core.embedder import EmbedderClient
from graphiti_core.helpers import graph_safe_attribute_values, parse_db_date

logger = logging.getLogger(__name__)

ENTITY_EDGE_ENDPOINT_KEYS = frozenset(
    {'source_uuid', 'target_uuid', 'source_node_uuid', 'target_node_uuid'}
)
ENTITY_EDGE_RESERVED_KEYS = ENTITY_EDGE_ENDPOINT_KEYS | {
    'uuid',
    'fact',
    'fact_embedding',
    'name',
    'group_id',
    'episodes',
    'created_at',
    'expired_at',
    'valid_at',
    'invalid_at',
    'reference_time',
    'authority',
}


def strip_entity_edge_reserved_keys(attributes: dict[str, Any]) -> dict[str, Any]:
    for key in ENTITY_EDGE_RESERVED_KEYS:
        attributes.pop(key, None)
    return attributes


class Edge(BaseModel, ABC):
    uuid: str = Field(default_factory=lambda: str(uuid4()))
    group_id: str = Field(description='partition of the graph')
    source_node_uuid: str
    target_node_uuid: str
    created_at: datetime

    def __hash__(self):
        return hash(self.uuid)

    def __eq__(self, other):
        if isinstance(other, Edge):
            return self.uuid == other.uuid
        return False


class EpisodicEdge(Edge):
    pass


class EntityEdge(Edge):
    name: str = Field(description='name of the edge, relation name')
    authority: int = 0
    fact: str = Field(description='fact representing the edge and nodes that it connects')
    fact_embedding: list[float] | None = Field(default=None, description='embedding of the fact')
    episodes: list[str] = Field(
        default=[],
        description='list of episode ids that reference these entity edges',
    )
    expired_at: datetime | None = Field(
        default=None,
        description=(
            'datetime of when Graphiti marked the edge as invalidated (transaction time); '
            'use invalid_at to find when the fact stopped being true'
        ),
    )
    valid_at: datetime | None = Field(
        default=None,
        description=(
            'datetime of when the fact became true; future-tense plans/promises use the '
            'episode reference time rather than the future occurrence date'
        ),
    )
    invalid_at: datetime | None = Field(
        default=None,
        description='datetime of when the fact stopped being true; soft deadlines are not invalid_at',
    )
    reference_time: datetime | None = Field(
        default=None, description='reference timestamp from the episode that produced this edge'
    )
    attributes: dict[str, Any] = Field(
        default={}, description='Additional attributes of the edge. Dependent on edge name'
    )

    async def generate_embedding(self, embedder: EmbedderClient):
        start = time()

        text = self.fact.replace('\n', ' ')
        self.fact_embedding = await embedder.create(input_data=[text])

        end = time()
        logger.debug(
            f'embedded edge {self.uuid} fact ({len(text)} chars) in {(end - start) * 1000} ms'
        )

        return self.fact_embedding


class CommunityEdge(Edge):
    pass


class HasEpisodeEdge(Edge):
    pass


class NextEpisodeEdge(Edge):
    pass


# Edge helpers
def entity_edge_attributes_without_endpoint_keys(edge: EntityEdge) -> dict[str, Any]:
    attributes = graph_safe_attribute_values(edge.attributes or {})
    return {
        key: value
        for key, value in attributes.items()
        if key not in ENTITY_EDGE_ENDPOINT_KEYS and key != 'authority'
    }


def get_entity_edge_from_record(record: Any) -> EntityEdge:
    episodes = record['episodes']
    attributes = strip_entity_edge_reserved_keys(record['attributes'])

    edge = EntityEdge(
        uuid=record['uuid'],
        source_node_uuid=record['source_node_uuid'],
        target_node_uuid=record['target_node_uuid'],
        fact=record['fact'],
        authority=record.get('authority') or 0,
        fact_embedding=record.get('fact_embedding'),
        name=record['name'],
        group_id=record['group_id'],
        episodes=episodes,
        created_at=parse_db_date(record['created_at']),  # type: ignore
        expired_at=parse_db_date(record['expired_at']),
        valid_at=parse_db_date(record['valid_at']),
        invalid_at=parse_db_date(record['invalid_at']),
        reference_time=parse_db_date(record.get('reference_time')),
        attributes=attributes,
    )

    return edge


async def create_entity_edge_embeddings(embedder: EmbedderClient, edges: list[EntityEdge]):
    # filter out falsey values from edges
    filtered_edges = [edge for edge in edges if edge.fact]

    if len(filtered_edges) == 0:
        return
    fact_embeddings = await embedder.create_batch([edge.fact for edge in filtered_edges])
    for edge, fact_embedding in zip(filtered_edges, fact_embeddings, strict=True):
        edge.fact_embedding = fact_embedding
