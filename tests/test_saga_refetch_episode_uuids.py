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

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from graphiti_core.driver.neo4j.operations.saga_node_ops import Neo4jSagaNodeOperations
from graphiti_core.nodes import SagaNode
from tests.graphiti_test_helpers import make_bare_graphiti

pytest_plugins = ('pytest_asyncio',)


@pytest.mark.asyncio
async def test_get_or_create_saga_refetch_preserves_episode_uuids():
    """An existing saga returned by saga_node_ops.get_by_name keeps first/last_episode_uuid
    and is not saved again.
    """
    existing_saga = SagaNode(
        uuid='saga-1',
        name='my-saga',
        group_id='g1',
        created_at=datetime(2026, 8, 13),
        first_episode_uuid='ep-1',
        last_episode_uuid='ep-2',
    )
    saga_node_ops = SimpleNamespace(
        get_by_name=AsyncMock(return_value=existing_saga),
        save=AsyncMock(),
    )
    driver = SimpleNamespace(saga_node_ops=saga_node_ops)

    graphiti = make_bare_graphiti()
    graphiti.driver = driver

    saga = await graphiti._get_or_create_saga('my-saga', 'g1', datetime(2026, 8, 13), driver=driver)

    assert saga.first_episode_uuid == 'ep-1'
    assert saga.last_episode_uuid == 'ep-2'
    # The existing-saga branch must not write anything back.
    saga_node_ops.get_by_name.assert_awaited_once_with(driver, 'my-saga', 'g1')
    saga_node_ops.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_saga_creates_when_absent():
    """No matching saga row: a fresh node is minted and saved."""
    saga_node_ops = SimpleNamespace(
        get_by_name=AsyncMock(return_value=None),
        save=AsyncMock(),
    )
    driver = SimpleNamespace(saga_node_ops=saga_node_ops)

    graphiti = make_bare_graphiti()
    graphiti.driver = driver

    saga = await graphiti._get_or_create_saga(
        'new-saga', 'g1', datetime(2026, 8, 13), driver=driver
    )

    assert saga.name == 'new-saga'
    assert saga.first_episode_uuid is None
    assert saga.last_episode_uuid is None
    saga_node_ops.get_by_name.assert_awaited_once_with(driver, 'new-saga', 'g1')
    saga_node_ops.save.assert_awaited_once_with(driver, saga)


@pytest.mark.asyncio
async def test_get_by_name_returns_summary_and_watermarks():
    """get_by_name must read every saga field. add_episode saves the saga it returns, so a
    missing field is written back as empty and wipes the stored summary.
    """
    record = {
        'uuid': 'saga-1',
        'name': 'my-saga',
        'group_id': 'g1',
        'created_at': datetime(2026, 8, 13),
        'summary': 'Alice and Bob planned a trip.',
        'first_episode_uuid': 'ep-1',
        'last_episode_uuid': 'ep-2',
        'last_summarized_at': datetime(2026, 8, 14),
        'last_summarized_episode_valid_at': datetime(2026, 8, 13, 12),
        'last_summarized_episode_uuid': 'ep-1',
    }
    executor = SimpleNamespace(execute_query=AsyncMock(return_value=([record], None, None)))

    saga = await Neo4jSagaNodeOperations().get_by_name(executor, 'my-saga', 'g1')

    assert saga is not None
    assert saga.summary == 'Alice and Bob planned a trip.'
    assert saga.first_episode_uuid == 'ep-1'
    assert saga.last_episode_uuid == 'ep-2'
    assert saga.last_summarized_at == datetime(2026, 8, 14)
    assert saga.last_summarized_episode_valid_at == datetime(2026, 8, 13, 12)
    assert saga.last_summarized_episode_uuid == 'ep-1'
    query = executor.execute_query.await_args.args[0]
    assert 's.last_summarized_episode_uuid AS last_summarized_episode_uuid' in query
