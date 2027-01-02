from __future__ import annotations

import importlib
import inspect
import pkgutil
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from graphiti_core.driver.relate.operations.graph_ops import RelateGraphMaintenanceOperations
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.graphiti import Graphiti
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodeType
from graphiti_core.search.search_filters import SearchFilters

GROUP_ID = 'query-filter-test'
GROUP_IDS = [GROUP_ID]


class RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.client = SimpleNamespace(list_graphs=AsyncMock(return_value=[]))
        self.database = 'default_db'

    async def execute_query(
        self, cypher_query: str, **params: Any
    ) -> tuple[list[Any], None, list[str]]:
        self.calls.append((cypher_query, params))
        return [], None, []

    async def execute_write(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return await func(RecordingSession(self), *args, **kwargs)

    def clone(self, **_kwargs: Any) -> RecordingExecutor:
        return self

    def session(self) -> RecordingSession:
        return RecordingSession(self)


class RecordingSession:
    def __init__(self, executor: RecordingExecutor) -> None:
        self.executor = executor

    async def __aenter__(self) -> RecordingSession:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def run(self, query: str, **params: Any) -> RecordingResult:
        self.executor.calls.append((query, params))
        return RecordingResult()


class RecordingResult:
    async def consume(self) -> None:
        return None


class RecordingSearchDriver:
    def run_aoss_query(self, _index: str, _query: str, limit: int = 10) -> dict[str, Any]:
        return {
            'hits': {
                'total': {'value': 1},
                'hits': [
                    {
                        '_source': {'uuid': 'record-uuid'},
                        '_score': 1.0,
                    }
                ][:limit],
            }
        }


def _group_operation_methods() -> list[tuple[type[Any], str]]:
    cases: list[tuple[type[Any], str]] = []
    root = Path(__file__).parents[1] / 'graphiti_core' / 'driver'
    shared_operation_modules = {
        'graphiti_core.driver.operations.episodic_edge_ops_base',
        'graphiti_core.driver.operations.simple_edge_ops',
    }
    for provider in ('neo4j', 'falkordb', 'neptune', 'relate'):
        operations_path = root / provider / 'operations'
        for module_info in pkgutil.iter_modules([str(operations_path)]):
            module_name = f'graphiti_core.driver.{provider}.operations.{module_info.name}'
            module = importlib.import_module(module_name)
            for _, operations_class in inspect.getmembers(module, inspect.isclass):
                if (
                    operations_class.__module__ != module.__name__
                    or not operations_class.__name__.endswith('Operations')
                ):
                    continue

                for method_name, method in inspect.getmembers(operations_class, inspect.isfunction):
                    if (
                        operations_class.__name__ == 'RelateGraphMaintenanceOperations'
                        and method_name == 'retrieve_episodes'
                    ):
                        continue
                    if (
                        method.__module__ != module.__name__
                        and method.__module__ not in shared_operation_modules
                    ):
                        continue
                    if not {'group_id', 'group_ids'}.intersection(
                        inspect.signature(method).parameters
                    ):
                        continue
                    if inspect.iscoroutinefunction(method):
                        cases.append((operations_class, method_name))
    return cases


def _parameter_value(
    name: str,
    operations_class: type[Any],
    executor: RecordingExecutor,
) -> Any:
    if name in {'executor', 'driver'}:
        return executor
    if name == 'group_id':
        return GROUP_ID
    if name == 'group_ids':
        return GROUP_IDS
    if name in {
        'uuid',
        'entity_node_uuid',
        'episode_uuid',
        'node_uuid',
        'source_node_uuid',
        'target_node_uuid',
    }:
        return 'record-uuid'
    if name in {'uuids', 'origin_uuids', 'bfs_origin_node_uuids'}:
        return ['record-uuid']
    if name == 'node':
        node_class = CommunityNode if 'Community' in operations_class.__name__ else EntityNode
        return node_class(name='record', group_id=GROUP_ID)
    if name == 'nodes':
        return [EntityNode(name='record', group_id=GROUP_ID)]
    if name == 'edge':
        return EntityEdge(
            source_node_uuid='source-uuid',
            target_node_uuid='target-uuid',
            name='RELATES_TO',
            fact='record fact',
            group_id=GROUP_ID,
            created_at=datetime(2025, 1, 1, tzinfo=UTC),
        )
    if name == 'edges':
        return [
            EntityEdge(
                source_node_uuid='source-uuid',
                target_node_uuid='target-uuid',
                name='RELATES_TO',
                fact='record fact',
                group_id=GROUP_ID,
                created_at=datetime(2025, 1, 1, tzinfo=UTC),
            )
        ]
    if name == 'reference_time':
        return datetime(2025, 1, 1, tzinfo=UTC)
    if name in {'search_filter', '_search_filter'}:
        return SearchFilters()
    if name == 'search_vector':
        return [0.1, 0.2]
    if name == 'query':
        return 'record query'
    if name == 'attributes':
        return {'name': 'record'}
    if name in {'max_depth', 'bfs_max_depth'}:
        return 1
    raise AssertionError(f'Add a test value for required operation parameter {name!r}')


GROUP_OPERATION_METHODS = _group_operation_methods()


def test_add_episode_bulk_group_id_is_keyword_only() -> None:
    group_id_parameter = inspect.signature(Graphiti.add_episode_bulk).parameters['group_id']

    assert group_id_parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_group_filter_guard_includes_edge_group_deletes() -> None:
    expected = {
        (f'{provider}{edge_type}Operations', 'delete_by_group_id')
        for provider in ('Neo4j', 'Falkor', 'Neptune', 'Relate')
        for edge_type in (
            'EntityEdge',
            'EpisodicEdge',
            'CommunityEdge',
            'HasEpisodeEdge',
            'NextEpisodeEdge',
        )
    }
    guarded = {
        (operations_class.__name__, method) for operations_class, method in GROUP_OPERATION_METHODS
    }

    assert expected <= guarded


@pytest.mark.asyncio
async def test_relate_retrieve_episodes_passes_filters_to_episode_operations() -> None:
    retrieve_episodes = AsyncMock(return_value=[])
    driver = SimpleNamespace(episode_node_ops=SimpleNamespace(retrieve_episodes=retrieve_episodes))
    reference_time = datetime(2025, 1, 1, tzinfo=UTC)

    result = await RelateGraphMaintenanceOperations().retrieve_episodes(
        driver,
        reference_time,
        5,
        GROUP_IDS,
        EpisodeType.text,
        'saga-name',
    )

    assert result == []
    retrieve_episodes.assert_awaited_once_with(
        driver,
        reference_time,
        5,
        EpisodeType.text.value,
        'saga-name',
        group_ids=GROUP_IDS,
    )


@pytest.mark.parametrize(
    ('operations_class', 'method_name'),
    GROUP_OPERATION_METHODS,
    ids=[
        f'{operations_class.__name__}.{method_name}'
        for operations_class, method_name in GROUP_OPERATION_METHODS
    ],
)
@pytest.mark.asyncio
async def test_group_operation_queries_filter_and_pass_group(
    operations_class: type[Any],
    method_name: str,
) -> None:
    constructor_parameters = inspect.signature(operations_class).parameters
    if (
        'driver' in constructor_parameters
        and constructor_parameters['driver'].default is inspect.Parameter.empty
    ):
        operation = operations_class(driver=RecordingSearchDriver())
    else:
        operation = operations_class()
    method = getattr(operation, method_name)
    signature = inspect.signature(method)
    executor = RecordingExecutor()
    kwargs: dict[str, Any] = {}
    group_parameters: dict[str, Any] = {}

    for name, parameter in signature.parameters.items():
        if name in {'group_id', 'group_ids'}:
            value = GROUP_ID if name == 'group_id' else GROUP_IDS
            kwargs[name] = value
            group_parameters[name] = value
        elif parameter.default is inspect.Parameter.empty:
            kwargs[name] = _parameter_value(name, operations_class, executor)

    with suppress(EdgeNotFoundError, NodeNotFoundError):
        await method(**kwargs)

    assert executor.calls, f'{operations_class.__name__}.{method_name} did not execute a query'
    for query, params in executor.calls:
        query_text = str(query)
        for name, value in group_parameters.items():
            assert f'${name}' in query_text, (
                f'{operations_class.__name__}.{method_name} query omits ${name}: {query_text}'
            )
            assert params.get(name) == value, (
                f'{operations_class.__name__}.{method_name} did not pass {name}={value!r}'
            )
