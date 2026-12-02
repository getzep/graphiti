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

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients, generate_prompt_response
from graphiti_core.helpers import semaphore_gather
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import EntityNode, EpisodicNode
from graphiti_core.prompts.classify_edge_subtype import (
    EdgeSubtypeClassification,
)
from graphiti_core.prompts.classify_edge_subtype import (
    classify as classify_edge_subtype_prompt,
)

logger = logging.getLogger(__name__)

PARENT_EDGE_TYPE_ATTR = '__parent_edge_type__'
MAX_EDGE_TYPE_SUBTYPE_DEPTH = 4


def parent_edge_type(model: type[BaseModel] | None) -> str | None:
    return getattr(model, PARENT_EDGE_TYPE_ATTR, None) if model is not None else None


def build_edge_type_hierarchy(
    edge_types: dict[str, type[BaseModel]] | None,
) -> dict[str, list[str]]:
    if not edge_types:
        return {}
    children: dict[str, list[str]] = {}
    for child, model in edge_types.items():
        parent = parent_edge_type(model)
        if parent in edge_types:
            children.setdefault(parent, []).append(child)
    for names in children.values():
        names.sort()
    return children


def top_level_edge_types(
    edge_types: dict[str, type[BaseModel]] | None,
) -> dict[str, type[BaseModel]] | None:
    if edge_types is None:
        return None
    return {
        name: model
        for name, model in edge_types.items()
        if parent_edge_type(model) not in edge_types
    }


def is_strict_ancestor(
    ancestor: str,
    descendant: str,
    edge_types: dict[str, type[BaseModel]] | None,
) -> bool:
    if not edge_types or ancestor == descendant:
        return False
    visited = {descendant}
    current = descendant
    while current in edge_types:
        parent = parent_edge_type(edge_types[current])
        if not parent or parent not in edge_types or parent in visited:
            return False
        if parent == ancestor:
            return True
        visited.add(parent)
        current = parent
    return False


def _edge_type_depth(type_name: str, edge_types: dict[str, type[BaseModel]]) -> int:
    depth = 0
    visited = {type_name}
    current = type_name
    while current in edge_types:
        parent = parent_edge_type(edge_types[current])
        if not parent or parent not in edge_types or parent in visited:
            break
        visited.add(parent)
        current = parent
        depth += 1
    return depth


def _edge_type_chain(
    type_name: str,
    edge_types: dict[str, type[BaseModel]],
) -> list[dict[str, str | None]]:
    chain: list[dict[str, str | None]] = []
    visited: set[str] = set()
    current = type_name
    while current in edge_types and current not in visited:
        visited.add(current)
        model = edge_types[current]
        chain.append({'name': current, 'description': model.__doc__})
        parent = parent_edge_type(model)
        if not parent or parent not in edge_types or parent in visited:
            break
        current = parent
    chain.reverse()
    return chain


def _edge_types_for_endpoints(
    edge: EntityEdge,
    entities: dict[str, EntityNode],
    edge_type_map: dict[tuple[str, str], list[str]],
) -> set[str]:
    source = entities.get(edge.source_node_uuid)
    target = entities.get(edge.target_node_uuid)
    source_labels = (source.labels if source else []) + ['Entity']
    target_labels = (target.labels if target else []) + ['Entity']
    return {
        name
        for source_label in source_labels
        for target_label in target_labels
        for name in edge_type_map.get((source_label, target_label), [])
    }


async def classify_edge_subtypes(
    clients: GraphitiClients,
    edges: list[EntityEdge],
    episode: EpisodicNode,
    entities: dict[str, EntityNode],
    edge_types: dict[str, type[BaseModel]] | None,
    edge_type_map: dict[tuple[str, str], list[str]],
    custom_extraction_instructions: str | None = None,
) -> None:
    if not edge_types:
        return
    children = build_edge_type_hierarchy(edge_types)
    if not children:
        return
    signed_types = {name for names in edge_type_map.values() for name in names}

    async def classify_edge(edge: EntityEdge) -> None:
        current = edge.name
        matching_types = _edge_types_for_endpoints(edge, entities, edge_type_map)
        for _ in range(MAX_EDGE_TYPE_SUBTYPE_DEPTH):
            if _edge_type_depth(current, edge_types) >= MAX_EDGE_TYPE_SUBTYPE_DEPTH:
                return
            candidates = [
                name
                for name in children.get(current, [])
                if name not in signed_types or name in matching_types
            ]
            if not candidates:
                return
            source = entities.get(edge.source_node_uuid)
            target = entities.get(edge.target_node_uuid)
            context: dict[str, Any] = {
                'fact': edge.fact,
                'source_entity_name': source.name if source else '',
                'target_entity_name': target.name if target else '',
                'chain': _edge_type_chain(current, edge_types),
                'candidates': [
                    {
                        'index': index,
                        'name': name,
                        'description': edge_types[name].__doc__,
                    }
                    for index, name in enumerate(candidates, start=1)
                ],
                'episode_content': episode.content,
                'custom_extraction_instructions': custom_extraction_instructions or '',
            }
            try:
                result = await generate_prompt_response(
                    clients.llm_client,
                    'classify_edge_subtype.classify',
                    classify_edge_subtype_prompt,
                    context,
                    response_model=EdgeSubtypeClassification,
                    model_size=ModelSize.small,
                    group_id=edge.group_id,
                )
            except Exception as exc:
                logger.info(
                    'Edge subtype classification failed',
                    extra={'edge_uuid': edge.uuid, 'exception_type': type(exc).__name__},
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
            edge.name = current

    await semaphore_gather(
        *(classify_edge(edge) for edge in edges), max_coroutines=clients.max_coroutines
    )
