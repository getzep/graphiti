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

from collections import OrderedDict
from collections.abc import Callable
from copy import copy
from functools import wraps
from inspect import BoundArguments, iscoroutinefunction, signature
from typing import Any

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.helpers import require_group_id, require_group_ids
from graphiti_core.utils.datetime_utils import ensure_utc


def _namespace_for_group(namespace: Any, group_id: str) -> Any:
    driver = namespace._driver
    if group_id == driver.database:
        return namespace

    scoped_driver = driver.clone(database=group_id)
    scoped_namespace = copy(namespace)
    scoped_namespace._driver = scoped_driver
    for name, value in vars(namespace).items():
        if name not in {
            'entity',
            'episode',
            'community',
            'saga',
            'episodic',
            'has_episode',
            'next_episode',
        }:
            continue
        value_driver = value._driver
        if value_driver is driver:
            scoped_child = copy(value)
            scoped_child._driver = scoped_driver
            setattr(scoped_namespace, name, scoped_child)
    return scoped_namespace


def _call_with_arguments(
    method: Callable[..., Any],
    method_signature: Any,
    arguments: dict[str, Any],
    namespace: Any,
) -> Any:
    scoped_arguments = arguments.copy()
    scoped_arguments['self'] = namespace
    bound = BoundArguments(method_signature, OrderedDict(scoped_arguments))
    return method(*bound.args, **bound.kwargs)


def _merge_group_results(results: list[Any]) -> Any:
    if all(result is None for result in results):
        return None
    if all(isinstance(result, list) for result in results):
        return [item for result in results for item in result]
    return results


def _validate_transaction_group(driver: Any, tx: Any, group_id: str) -> None:
    if tx is None:
        return
    tx_graph = getattr(tx, 'graph', None)
    tx_graph_name = getattr(tx_graph, 'name', None)
    if not isinstance(tx_graph_name, str):
        tx_graph_name = driver.database
    if tx_graph_name != group_id:
        raise ValueError(
            f'A FalkorDB transaction applies to one graph and cannot be used for '
            f'group {group_id!r}.'
        )


def route_grouped_namespace(namespace_class: type[Any]) -> type[Any]:
    for name, method in vars(namespace_class).items():
        if name.startswith('_') or not iscoroutinefunction(method):
            continue

        method_signature = signature(method)

        @wraps(method)
        async def routed(self, *args, __method=method, __signature=method_signature, **kwargs):
            driver = self._driver
            if driver.provider != GraphProvider.FALKORDB:
                return await __method(self, *args, **kwargs)

            bound = __signature.bind(self, *args, **kwargs)
            arguments = dict(bound.arguments)
            if 'group_id' in arguments:
                group_id = require_group_id(arguments['group_id'])
                _validate_transaction_group(driver, arguments.get('tx'), group_id)
                return await _call_with_arguments(
                    __method,
                    __signature,
                    arguments,
                    _namespace_for_group(self, group_id),
                )

            if 'group_ids' in arguments:
                group_ids = require_group_ids(arguments['group_ids'])
                for group_id in dict.fromkeys(group_ids):
                    _validate_transaction_group(driver, arguments.get('tx'), group_id)
                results = []
                for group_id in dict.fromkeys(group_ids):
                    grouped_arguments = arguments.copy()
                    grouped_arguments['group_ids'] = [group_id]
                    results.append(
                        await _call_with_arguments(
                            __method,
                            __signature,
                            grouped_arguments,
                            _namespace_for_group(self, group_id),
                        )
                    )
                merged_results = _merge_group_results(results)
                last_n = arguments.get('last_n')
                if last_n is None and 'last_n' in __signature.parameters:
                    last_n = __signature.parameters['last_n'].default
                if all(isinstance(result, list) for result in results) and isinstance(last_n, int):
                    # retrieve_episodes returns the last_n most recent episodes, newest
                    # first. Each graph applied last_n on its own.
                    merged_results.sort(
                        key=lambda item: (ensure_utc(item.valid_at), ensure_utc(item.created_at)),
                        reverse=True,
                    )
                    return merged_results[:last_n]
                limit = arguments.get('limit')
                if all(isinstance(result, list) for result in results) and limit is not None:
                    merged_results.sort(key=lambda item: item.uuid, reverse=True)
                    return merged_results[:limit]
                return merged_results

            for parameter in ('node', 'edge'):
                item = arguments.get(parameter)
                if item is not None:
                    group_id = require_group_id(item.group_id)
                    _validate_transaction_group(driver, arguments.get('tx'), group_id)
                    return await _call_with_arguments(
                        __method,
                        __signature,
                        arguments,
                        _namespace_for_group(self, group_id),
                    )

            for parameter in ('nodes', 'edges'):
                items = arguments.get(parameter)
                if items:
                    items_by_group: dict[str, list[Any]] = {}
                    for item in items:
                        group_id = require_group_id(item.group_id)
                        _validate_transaction_group(driver, arguments.get('tx'), group_id)
                        items_by_group.setdefault(group_id, []).append(item)
                    results = []
                    for group_id, grouped_items in items_by_group.items():
                        grouped_arguments = arguments.copy()
                        grouped_arguments[parameter] = grouped_items
                        results.append(
                            await _call_with_arguments(
                                __method,
                                __signature,
                                grouped_arguments,
                                _namespace_for_group(self, group_id),
                            )
                        )
                    return _merge_group_results(results)

            return await __method(self, *args, **kwargs)

        setattr(namespace_class, name, routed)

    return namespace_class
