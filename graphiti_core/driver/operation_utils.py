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

from dataclasses import dataclass
from inspect import iscoroutinefunction, signature
from typing import Any, cast

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.operations.community_edge_ops import CommunityEdgeOperations
from graphiti_core.driver.operations.community_node_ops import CommunityNodeOperations
from graphiti_core.driver.operations.entity_edge_ops import EntityEdgeOperations
from graphiti_core.driver.operations.entity_node_ops import EntityNodeOperations
from graphiti_core.driver.operations.episode_node_ops import EpisodeNodeOperations
from graphiti_core.driver.operations.episodic_edge_ops import EpisodicEdgeOperations
from graphiti_core.driver.operations.has_episode_edge_ops import HasEpisodeEdgeOperations
from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
from graphiti_core.edges import (
    CommunityEdge,
    Edge,
    EntityEdge,
    EpisodicEdge,
    HasEpisodeEdge,
    NextEpisodeEdge,
)
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodicNode, SagaNode


@dataclass(frozen=True)
class _LegacyHook:
    method: str
    arguments: tuple[str, ...]
    keyword_arguments: tuple[tuple[str, str | None], ...]


def _hook(
    method: str,
    *arguments: str,
    **keyword_arguments: str | None,
) -> _LegacyHook:
    return _LegacyHook(method, arguments, tuple(keyword_arguments.items()))


_NODE_HOOKS = {
    'delete': _hook('node_delete', 'node', 'driver'),
    'delete_by_group_id': _hook(
        'node_delete_by_group_id', 'cls', 'driver', 'group_id', 'batch_size'
    ),
    'delete_by_uuids': _hook(
        'node_delete_by_uuids',
        'cls',
        'driver',
        'uuids',
        group_id=None,
        batch_size='batch_size',
    ),
}

_ENTITY_NODE_HOOKS = {
    **_NODE_HOOKS,
    'save': _hook('node_save', 'node', 'driver'),
    'get_by_uuid': _hook('node_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('node_get_by_uuids', 'cls', 'driver', 'uuids', 'group_id'),
    'get_by_names': _hook('node_get_by_names', 'cls', 'driver', 'names', 'group_ids'),
    'get_by_attribute_values': _hook(
        'node_get_by_attribute_values',
        'cls',
        'driver',
        'group_id',
        'attributes',
        'node_labels',
        'limit',
    ),
    'get_by_group_ids': _hook(
        'node_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
    'load_embeddings': _hook('node_load_embeddings', 'node', 'driver'),
}

_EPISODE_NODE_HOOKS = {
    **_NODE_HOOKS,
    'save': _hook('episodic_node_save', 'node', 'driver'),
    'get_by_uuid': _hook('episodic_node_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('episodic_node_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'episodic_node_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
    'get_by_entity_node_uuid': _hook(
        'episodic_node_get_by_entity_node_uuid', 'cls', 'driver', 'entity_node_uuid'
    ),
}

_COMMUNITY_NODE_HOOKS = {
    **_NODE_HOOKS,
    'save': _hook('community_node_save', 'node', 'driver'),
    'get_by_uuid': _hook('community_node_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('community_node_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'community_node_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
    'load_name_embedding': _hook('community_node_load_name_embedding', 'node', 'driver'),
}

_SAGA_NODE_HOOKS = {
    **_NODE_HOOKS,
    'save': _hook('saga_node_save', 'node', 'driver'),
    'delete': _hook('saga_node_delete', 'node', 'driver'),
    'get_by_uuid': _hook('saga_node_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('saga_node_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'saga_node_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
}

_EDGE_HOOKS = {
    'delete': _hook('edge_delete', 'edge', 'driver'),
    'delete_by_uuids': _hook('edge_delete_by_uuids', 'cls', 'driver', 'uuids'),
}

_ENTITY_EDGE_HOOKS = {
    **_EDGE_HOOKS,
    'save': _hook('edge_save', 'edge', 'driver'),
    'get_by_uuid': _hook('edge_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('edge_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'edge_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
    'get_between_nodes': _hook(
        'edge_get_between_nodes', 'cls', 'driver', 'source_node_uuid', 'target_node_uuid'
    ),
    'get_by_node_uuid': _hook('edge_get_by_node_uuid', 'cls', 'driver', 'node_uuid'),
    'load_embeddings': _hook('edge_load_embeddings', 'edge', 'driver'),
}

_EPISODIC_EDGE_HOOKS = {
    **_EDGE_HOOKS,
    'save': _hook('episodic_edge_save', 'edge', 'driver'),
    'get_by_uuid': _hook('episodic_edge_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('episodic_edge_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'episodic_edge_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
}

_COMMUNITY_EDGE_HOOKS = {
    **_EDGE_HOOKS,
    'save': _hook('community_edge_save', 'edge', 'driver'),
    'get_by_uuid': _hook('community_edge_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('community_edge_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'community_edge_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
}

_HAS_EPISODE_EDGE_HOOKS = {
    **_EDGE_HOOKS,
    'save': _hook('has_episode_edge_save', 'edge', 'driver'),
    'delete': _hook('has_episode_edge_delete', 'edge', 'driver'),
    'get_by_uuid': _hook('has_episode_edge_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('has_episode_edge_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'has_episode_edge_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
}

_NEXT_EPISODE_EDGE_HOOKS = {
    **_EDGE_HOOKS,
    'save': _hook('next_episode_edge_save', 'edge', 'driver'),
    'delete': _hook('next_episode_edge_delete', 'edge', 'driver'),
    'get_by_uuid': _hook('next_episode_edge_get_by_uuid', 'cls', 'driver', 'uuid'),
    'get_by_uuids': _hook('next_episode_edge_get_by_uuids', 'cls', 'driver', 'uuids'),
    'get_by_group_ids': _hook(
        'next_episode_edge_get_by_group_ids', 'cls', 'driver', 'group_ids', 'limit', 'uuid_cursor'
    ),
}


class _LegacyOperations:
    def __init__(
        self,
        driver: GraphDriver,
        operations: Any,
        model_class: type[Any],
        hooks: dict[str, _LegacyHook],
    ):
        self._driver = driver
        self._operations = operations
        self._model_class = model_class
        self._hooks = hooks

    def __getattr__(self, name: str) -> Any:
        operation = getattr(self._operations, name)
        hook = self._hooks.get(name)
        if hook is None:
            return operation

        operation_signature = signature(operation)

        async def call(*args: Any, **kwargs: Any) -> Any:
            interface = self._driver.graph_operations_interface
            if interface:
                try:
                    bound = operation_signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    values = dict(bound.arguments)
                except (TypeError, ValueError):
                    values = {}
                if name == 'get_by_attribute_values':
                    values['node_labels'] = list(values.get('labels') or [])
                required = {
                    argument for argument in hook.arguments if argument not in {'cls', 'driver'}
                }
                required.update(
                    argument
                    for _, argument in hook.keyword_arguments
                    if argument is not None and argument not in {'cls', 'driver'}
                )
                if not required.issubset(values):
                    model_argument = (
                        'edge'
                        if isinstance(self._model_class, type)
                        and issubclass(self._model_class, Edge)
                        else 'node'
                    )
                    operation_arguments = {
                        'save': ('executor', model_argument, 'tx'),
                        'delete': ('executor', model_argument, 'tx'),
                        'delete_by_group_id': ('executor', 'group_id', 'tx', 'batch_size'),
                        'delete_by_uuids': ('executor', 'uuids', 'tx', 'batch_size'),
                        'get_by_uuid': ('executor', 'uuid', 'group_id'),
                        'get_by_uuids': ('executor', 'uuids', 'group_id'),
                        'get_by_group_ids': (
                            'executor',
                            'group_ids',
                            'limit',
                            'uuid_cursor',
                            'with_embeddings',
                        ),
                        'get_by_names': ('executor', 'names', 'group_ids'),
                        'get_by_attribute_values': (
                            'executor',
                            'group_id',
                            'attributes',
                            'labels',
                            'limit',
                        ),
                        'get_by_entity_node_uuid': ('executor', 'entity_node_uuid'),
                        'get_between_nodes': (
                            'executor',
                            'source_node_uuid',
                            'target_node_uuid',
                        ),
                        'get_by_node_uuid': ('executor', 'node_uuid'),
                        'load_embeddings': ('executor', model_argument),
                        'load_name_embedding': ('executor', 'node'),
                    }[name]
                    values = {
                        key: value for key, value in zip(operation_arguments, args, strict=False)
                    }
                    values.update(kwargs)
                    for key, value in {
                        'tx': None,
                        'batch_size': 100,
                        'group_id': None,
                        'limit': None,
                        'uuid_cursor': None,
                        'with_embeddings': False,
                    }.items():
                        values.setdefault(key, value)
                    if name == 'get_by_attribute_values':
                        values['node_labels'] = list(values.get('labels') or [])
                values = {
                    **values,
                    'cls': self._model_class,
                    'driver': self._driver,
                }
                try:
                    hook_kwargs = {
                        key: None if argument is None else values[argument]
                        for key, argument in hook.keyword_arguments
                    }
                    legacy_method = getattr(interface, hook.method)
                except NotImplementedError:
                    pass
                else:
                    if not iscoroutinefunction(legacy_method):
                        return await operation(*args, **kwargs)
                    if values.get('tx') is not None:
                        legacy_parameters = signature(legacy_method).parameters
                        accepts_tx = 'tx' in legacy_parameters or any(
                            parameter.kind == parameter.VAR_KEYWORD
                            for parameter in legacy_parameters.values()
                        )
                        if not accepts_tx:
                            return await operation(*args, **kwargs)
                        hook_kwargs['tx'] = values['tx']
                    if values.get('with_embeddings'):
                        legacy_parameters = signature(legacy_method).parameters
                        accepts_embeddings = 'with_embeddings' in legacy_parameters or any(
                            parameter.kind == parameter.VAR_KEYWORD
                            for parameter in legacy_parameters.values()
                        )
                        if not accepts_embeddings:
                            return await operation(*args, **kwargs)
                        hook_kwargs['with_embeddings'] = True
                    try:
                        return await legacy_method(
                            *(values[argument] for argument in hook.arguments), **hook_kwargs
                        )
                    except NotImplementedError:
                        pass
            return await operation(*args, **kwargs)

        return call


def _with_legacy_hooks(
    driver: GraphDriver,
    operations: Any,
    model_class: type[Any],
    hooks: dict[str, _LegacyHook],
) -> Any:
    return _LegacyOperations(driver, operations, model_class, hooks)


def require_entity_node_ops(driver: GraphDriver) -> EntityNodeOperations:
    operations = driver.entity_node_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement entity_node_ops')
    return cast(
        EntityNodeOperations, _with_legacy_hooks(driver, operations, EntityNode, _ENTITY_NODE_HOOKS)
    )


def require_community_node_ops(driver: GraphDriver) -> CommunityNodeOperations:
    operations = driver.community_node_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement community_node_ops')
    return cast(
        CommunityNodeOperations,
        _with_legacy_hooks(driver, operations, CommunityNode, _COMMUNITY_NODE_HOOKS),
    )


def require_entity_edge_ops(driver: GraphDriver) -> EntityEdgeOperations:
    operations = driver.entity_edge_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement entity_edge_ops')
    return cast(
        EntityEdgeOperations,
        _with_legacy_hooks(driver, operations, EntityEdge, _ENTITY_EDGE_HOOKS),
    )


def require_episodic_edge_ops(driver: GraphDriver) -> EpisodicEdgeOperations:
    operations = driver.episodic_edge_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement episodic_edge_ops')
    return cast(
        EpisodicEdgeOperations,
        _with_legacy_hooks(driver, operations, EpisodicEdge, _EPISODIC_EDGE_HOOKS),
    )


def require_community_edge_ops(driver: GraphDriver) -> CommunityEdgeOperations:
    operations = driver.community_edge_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement community_edge_ops')
    return cast(
        CommunityEdgeOperations,
        _with_legacy_hooks(driver, operations, CommunityEdge, _COMMUNITY_EDGE_HOOKS),
    )


def require_episode_node_ops(driver: GraphDriver) -> EpisodeNodeOperations:
    operations = driver.episode_node_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement episode_node_ops')
    return cast(
        EpisodeNodeOperations,
        _with_legacy_hooks(driver, operations, EpisodicNode, _EPISODE_NODE_HOOKS),
    )


def require_has_episode_edge_ops(driver: GraphDriver) -> HasEpisodeEdgeOperations:
    operations = driver.has_episode_edge_ops
    if operations is None:
        raise NotImplementedError(
            f'{type(driver).__name__} does not implement has_episode_edge_ops'
        )
    return cast(
        HasEpisodeEdgeOperations,
        _with_legacy_hooks(driver, operations, HasEpisodeEdge, _HAS_EPISODE_EDGE_HOOKS),
    )


def require_next_episode_edge_ops(driver: GraphDriver) -> NextEpisodeEdgeOperations:
    operations = driver.next_episode_edge_ops
    if operations is None:
        raise NotImplementedError(
            f'{type(driver).__name__} does not implement next_episode_edge_ops'
        )
    return cast(
        NextEpisodeEdgeOperations,
        _with_legacy_hooks(driver, operations, NextEpisodeEdge, _NEXT_EPISODE_EDGE_HOOKS),
    )


def require_saga_node_ops(driver: GraphDriver) -> SagaNodeOperations:
    operations = driver.saga_node_ops
    if operations is None:
        raise NotImplementedError(f'{type(driver).__name__} does not implement saga_node_ops')
    return cast(
        SagaNodeOperations,
        _with_legacy_hooks(driver, operations, SagaNode, _SAGA_NODE_HOOKS),
    )
