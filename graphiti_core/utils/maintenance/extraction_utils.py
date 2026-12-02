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

from typing import Any, cast

from pydantic import BaseModel


def _build_edge_types_context(
    edge_types: dict[str, type[BaseModel]] | None,
    edge_type_map: dict[tuple[str, str], list[str]] | None,
    *,
    require_edge_type_map: bool = False,
) -> list[dict[str, Any]]:
    if require_edge_type_map and (not edge_types or not edge_type_map):
        return []

    edge_type_signatures_map: dict[str, list[tuple[str, str]]] = {}
    for signature, edge_type_names in cast(
        dict[tuple[str, str], list[str]], edge_type_map
    ).items():
        for edge_type in edge_type_names:
            if edge_type not in edge_type_signatures_map:
                edge_type_signatures_map[edge_type] = []
            edge_type_signatures_map[edge_type].append(signature)

    if edge_types is None:
        return []

    return [
        {
            'fact_type_name': type_name,
            'fact_type_signatures': edge_type_signatures_map.get(
                type_name, [('Entity', 'Entity')]
            ),
            'fact_type_description': type_model.__doc__,
        }
        for type_name, type_model in edge_types.items()
    ]
