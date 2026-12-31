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

import json
import logging
from abc import ABC
from datetime import datetime
from enum import Enum
from time import time
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from graphiti_core.embedder import EmbedderClient
from graphiti_core.helpers import (
    parse_db_date,
    validate_node_labels,
)
from graphiti_core.utils.datetime_utils import utc_now

logger = logging.getLogger(__name__)

NODE_DEDUP_CANDIDATE_LIMIT = 15


class EpisodeType(Enum):
    """
    Enumeration of different types of episodes that can be processed.

    This enum defines the various sources or formats of episodes that the system
    can handle. It's used to categorize and potentially handle different types
    of input data differently.

    Attributes:
    -----------
    message : str
        Represents a standard message-type episode. The content for this type
        should be formatted as "actor: content". For example, "user: Hello, how are you?"
        or "assistant: I'm doing well, thank you for asking."
    json : str
        Represents an episode containing a JSON string object with structured data.
    text : str
        Represents a plain text episode.
    """

    message = 'message'
    json = 'json'
    text = 'text'
    fact_triple = 'fact_triple'

    @staticmethod
    def from_str(episode_type: str):
        if episode_type == 'message':
            return EpisodeType.message
        if episode_type == 'json':
            return EpisodeType.json
        if episode_type == 'text':
            return EpisodeType.text
        if episode_type == 'fact_triple':
            return EpisodeType.fact_triple
        logger.error(f'Episode type: {episode_type} not implemented')
        raise NotImplementedError


class Node(BaseModel, ABC):
    uuid: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(description='name of the node')
    group_id: str = Field(description='partition of the graph')
    labels: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: utc_now())

    model_config = ConfigDict(validate_assignment=True)

    @field_validator('labels')
    @classmethod
    def validate_labels(cls, value: list[str]) -> list[str]:
        validate_node_labels(value)
        return value

    def __hash__(self):
        return hash(self.uuid)

    def __eq__(self, other):
        if isinstance(other, Node):
            return self.uuid == other.uuid
        return False


class EpisodicNode(Node):
    source: EpisodeType = Field(description='source type')
    source_description: str = Field(description='description of the data source')
    content: str = Field(description='raw episode data')
    valid_at: datetime = Field(
        description='datetime of when the original document was created',
    )
    entity_edges: list[str] = Field(
        description='list of entity edges referenced in this episode',
        default_factory=list,
    )
    episode_metadata: dict[str, Any] | None = Field(
        description='customer-defined metadata key-value pairs for filtering',
        default=None,
    )


class EntityNode(Node):
    name_embedding: list[float] | None = Field(default=None, description='embedding of the name')
    summary: str = Field(description='regional summary of surrounding edges', default_factory=str)
    attributes: dict[str, Any] = Field(
        default={}, description='Additional attributes of the node. Dependent on node labels'
    )

    async def generate_name_embedding(self, embedder: EmbedderClient):
        start = time()
        text = self.name.replace('\n', ' ')
        self.name_embedding = await embedder.create(input_data=[text])
        end = time()
        logger.debug(
            f'embedded entity {self.uuid} name ({len(text)} chars) in {(end - start) * 1000} ms'
        )

        return self.name_embedding


class CommunityNode(Node):
    name_embedding: list[float] | None = Field(default=None, description='embedding of the name')
    summary: str = Field(description='region summary of member nodes', default_factory=str)

    async def generate_name_embedding(self, embedder: EmbedderClient):
        start = time()
        text = self.name.replace('\n', ' ')
        self.name_embedding = await embedder.create(input_data=[text])
        end = time()
        logger.debug(
            f'embedded entity {self.uuid} name ({len(text)} chars) in {(end - start) * 1000} ms'
        )

        return self.name_embedding


class SagaNode(Node):
    summary: str = ''
    first_episode_uuid: str | None = None
    last_episode_uuid: str | None = None
    last_summarized_at: datetime | None = None
    # Tie-breaker for the (created_at, uuid) ingestion watermark: the uuid of
    # the last episode actually included in the summary. Episodes sharing the
    # same created_at as the watermark can then still be picked up later.
    last_summarized_episode_uuid: str | None = None
    # Maximum ``valid_at`` (episode reference time) across all episodes covered
    # by the most recent summary. ``last_summarized_at`` is the ingestion-time
    # filter watermark for the next incremental summarize run; this field
    # carries the episode-time semantics for public/temporal consumers.
    last_summarized_episode_valid_at: datetime | None = None
    _summary_episodes_fetched: int = PrivateAttr(default=0)
    _summary_episodes_selected: int = PrivateAttr(default=0)
    _summary_episodes_skipped: int = PrivateAttr(default=0)
    _summary_selected_episode_bytes: int = PrivateAttr(default=0)


# Node helpers
def get_episodic_node_from_record(record: Any) -> EpisodicNode:
    created_at = parse_db_date(record['created_at'])
    valid_at = parse_db_date(record['valid_at'])
    episode_metadata = record.get('episode_metadata')
    if isinstance(episode_metadata, str):
        episode_metadata = json.loads(episode_metadata)

    if created_at is None:
        raise ValueError(f'created_at cannot be None for episode {record.get("uuid", "unknown")}')
    if valid_at is None:
        raise ValueError(f'valid_at cannot be None for episode {record.get("uuid", "unknown")}')

    return EpisodicNode(
        content=record['content'],
        created_at=created_at,
        valid_at=valid_at,
        uuid=record['uuid'],
        group_id=record['group_id'],
        source=EpisodeType.from_str(record['source']),
        name=record['name'],
        source_description=record['source_description'],
        entity_edges=record['entity_edges'],
        episode_metadata=episode_metadata,
    )


def get_entity_node_from_record(record: Any) -> EntityNode:
    attributes = record['attributes']
    attributes.pop('uuid', None)
    attributes.pop('name', None)
    attributes.pop('group_id', None)
    attributes.pop('name_embedding', None)
    attributes.pop('summary', None)
    attributes.pop('created_at', None)
    attributes.pop('labels', None)

    labels = sorted(record.get('labels', []))
    group_id = record.get('group_id')
    if 'Entity_' + group_id.replace('-', '') in labels:
        labels.remove('Entity_' + group_id.replace('-', ''))

    entity_node = EntityNode(
        uuid=record['uuid'],
        name=record['name'],
        name_embedding=record.get('name_embedding'),
        group_id=group_id,
        labels=labels,
        created_at=parse_db_date(record['created_at']),  # type: ignore
        summary=record['summary'],
        attributes=attributes,
    )

    return entity_node


def get_community_node_from_record(record: Any) -> CommunityNode:
    return CommunityNode(
        uuid=record['uuid'],
        name=record['name'],
        group_id=record['group_id'],
        name_embedding=record['name_embedding'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
        summary=record['summary'],
    )


def get_saga_node_from_record(record: Any) -> SagaNode:
    last_summarized_at = record.get('last_summarized_at')
    last_summarized_episode_uuid = record.get('last_summarized_episode_uuid')
    last_summarized_episode_valid_at = record.get('last_summarized_episode_valid_at')
    return SagaNode(
        uuid=record['uuid'],
        name=record['name'],
        group_id=record['group_id'],
        created_at=parse_db_date(record['created_at']),  # type: ignore
        summary=record.get('summary', '') or '',
        first_episode_uuid=record.get('first_episode_uuid'),
        last_episode_uuid=record.get('last_episode_uuid'),
        last_summarized_at=parse_db_date(last_summarized_at) if last_summarized_at else None,  # type: ignore
        last_summarized_episode_uuid=last_summarized_episode_uuid,
        last_summarized_episode_valid_at=(
            parse_db_date(last_summarized_episode_valid_at)  # type: ignore
            if last_summarized_episode_valid_at
            else None
        ),
    )


async def create_entity_node_embeddings(embedder: EmbedderClient, nodes: list[EntityNode]):
    # Only compute embeddings for nodes that need them (have a name but no existing embedding)
    filtered_nodes = [node for node in nodes if node.name and node.name_embedding is None]

    if not filtered_nodes:
        return

    name_embeddings = await embedder.create_batch([node.name for node in filtered_nodes])
    for node, name_embedding in zip(filtered_nodes, name_embeddings, strict=True):
        node.name_embedding = name_embedding
