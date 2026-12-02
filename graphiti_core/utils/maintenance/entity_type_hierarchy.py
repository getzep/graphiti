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
from typing import Any

from pydantic import BaseModel

from graphiti_core.graphiti_types import GraphitiClients, generate_prompt_response
from graphiti_core.helpers import semaphore_gather
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import EntityNode, EpisodicNode
from graphiti_core.prompts.classify_entity_subtype import (
    EntitySubtypeClassification,
)
from graphiti_core.prompts.classify_entity_subtype import (
    classify as classify_entity_subtype_prompt,
)

logger = logging.getLogger(__name__)

PARENT_ENTITY_TYPE_ATTR = '__parent_entity_type__'
MAX_ENTITY_TYPE_SUBTYPE_DEPTH = 4


def parent_entity_type(model: type[BaseModel] | None) -> str | None:
    return getattr(model, PARENT_ENTITY_TYPE_ATTR, None) if model is not None else None


def entity_type_depth(
    type_name: str,
    entity_types: dict[str, type[BaseModel]] | None,
) -> int:
    if not entity_types or type_name not in entity_types:
        return 0
    depth = 0
    visited = {type_name}
    current = type_name
    while current in entity_types:
        parent = parent_entity_type(entity_types[current])
        if not parent or parent not in entity_types or parent in visited:
            break
        visited.add(parent)
        current = parent
        depth += 1
    return depth


def most_specific_entity_type_name(
    labels: list[str],
    entity_types: dict[str, type[BaseModel]] | None,
) -> str | None:
    matching = [label for label in labels if entity_types and label in entity_types]
    if not matching:
        return None
    return max(matching, key=lambda name: entity_type_depth(name, entity_types))


def build_entity_type_hierarchy(
    entity_types: dict[str, type[BaseModel]] | None,
) -> dict[str, list[str]]:
    if not entity_types:
        return {}
    children: dict[str, list[str]] = {}
    for child, model in entity_types.items():
        parent = parent_entity_type(model)
        if parent in entity_types:
            children.setdefault(parent, []).append(child)
    for names in children.values():
        names.sort()
    return children


def top_level_entity_types(
    entity_types: dict[str, type[BaseModel]] | None,
) -> dict[str, type[BaseModel]] | None:
    if entity_types is None:
        return None
    return {
        name: model
        for name, model in entity_types.items()
        if parent_entity_type(model) not in entity_types
    }


def _type_chain(
    type_name: str,
    entity_types: dict[str, type[BaseModel]],
) -> list[dict[str, str | None]]:
    chain: list[dict[str, str | None]] = []
    visited: set[str] = set()
    current = type_name
    while current in entity_types and current not in visited:
        visited.add(current)
        model = entity_types[current]
        chain.append({'name': current, 'description': model.__doc__})
        parent = parent_entity_type(model)
        if not parent or parent not in entity_types or parent in visited:
            break
        current = parent
    chain.reverse()
    return chain


async def classify_entity_subtypes(
    clients: GraphitiClients,
    nodes: list[EntityNode],
    episodes: list[EpisodicNode],
    node_episode_index_map: dict[str, list[int]],
    entity_types: dict[str, type[BaseModel]] | None,
    custom_extraction_instructions: str | None = None,
    excluded_entity_types: list[str] | None = None,
) -> None:
    if not entity_types:
        return
    children = build_entity_type_hierarchy(entity_types)
    if not children:
        return

    async def classify_node(node: EntityNode) -> None:
        current = most_specific_entity_type_name(node.labels, entity_types)
        if current is None:
            return
        episode_indices = node_episode_index_map.get(node.uuid, [])
        node_episodes = [episodes[index] for index in episode_indices if 0 <= index < len(episodes)]
        for _ in range(MAX_ENTITY_TYPE_SUBTYPE_DEPTH):
            if entity_type_depth(current, entity_types) >= MAX_ENTITY_TYPE_SUBTYPE_DEPTH:
                return
            candidates = [
                name
                for name in children.get(current, [])
                if name not in (excluded_entity_types or [])
            ]
            if not candidates:
                return
            context: dict[str, Any] = {
                'entity_name': node.name,
                'chain': _type_chain(current, entity_types),
                'candidates': [
                    {
                        'index': index,
                        'name': name,
                        'description': entity_types[name].__doc__,
                    }
                    for index, name in enumerate(candidates, start=1)
                ],
                'episode_content': [episode.content for episode in (node_episodes or episodes)],
                'custom_extraction_instructions': custom_extraction_instructions or '',
            }
            try:
                result = await generate_prompt_response(
                    clients.llm_client,
                    'classify_entity_subtype.classify',
                    classify_entity_subtype_prompt,
                    context,
                    response_model=EntitySubtypeClassification,
                    model_size=ModelSize.small,
                    group_id=node.group_id,
                )
            except Exception as exc:
                logger.info(
                    'Entity subtype classification failed',
                    extra={'node_uuid': node.uuid, 'exception_type': type(exc).__name__},
                )
                return
            subtype_index = (
                result.get('subtype_index')
                if isinstance(result, dict)
                else getattr(result, 'subtype_index', 0)
            )
            if not isinstance(subtype_index, int) or not 1 <= subtype_index <= len(candidates):
                return
            current = candidates[subtype_index - 1]
            if current not in node.labels:
                node.labels.append(current)

    await semaphore_gather(
        *(classify_node(node) for node in nodes), max_coroutines=clients.max_coroutines
    )
