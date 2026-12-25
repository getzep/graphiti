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

from graphiti_core.driver.operations.saga_node_ops import SagaNodeOperations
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


class _SagaOps(SagaNodeOperations):
    async def save(self, executor, node, tx=None): ...
    async def save_bulk(self, executor, nodes, tx=None): ...
    async def delete(self, executor, node, tx=None): ...
    async def delete_by_group_id(self, executor, group_id, tx=None, batch_size=100): ...
    async def delete_by_uuids(self, executor, uuids, group_id, tx=None, batch_size=100): ...
    async def get_by_uuid(self, executor, uuid, group_id): ...
    async def get_by_uuids(self, executor, uuids, group_id): ...
    async def get_by_group_ids(self, executor, group_ids, limit=None, uuid_cursor=None): ...


@pytest.mark.asyncio
async def test_get_by_name_preserves_summary_and_watermarks():
    """get_by_name must return the stored summary fields, or the next save of
    the refetched saga wipes them back to the model defaults."""
    record = {
        'uuid': 'saga-1',
        'name': 'trip',
        'group_id': 'demo',
        'created_at': '2026-08-13T00:00:00',
        'summary': 'Alice and Bob planned a trip.',
        'first_episode_uuid': 'ep-1',
        'last_episode_uuid': 'ep-2',
        'last_summarized_at': '2026-08-14T00:00:00',
        'last_summarized_episode_valid_at': '2026-08-13T12:00:00',
    }
    executor = SimpleNamespace(execute_query=AsyncMock(return_value=([record], None, None)))

    saga = await _SagaOps().get_by_name(executor, 'trip', 'demo')

    assert saga is not None
    assert saga.summary == 'Alice and Bob planned a trip.'
    assert saga.first_episode_uuid == 'ep-1'
    assert saga.last_episode_uuid == 'ep-2'
    assert saga.last_summarized_at == datetime(2026, 8, 14)
    assert saga.last_summarized_episode_valid_at == datetime(2026, 8, 13, 12)
    query = executor.execute_query.await_args.args[0]
    assert 's.summary AS summary' in query
    assert 's.last_summarized_at AS last_summarized_at' in query
    assert 's.last_summarized_episode_valid_at AS last_summarized_episode_valid_at' in query


@pytest.mark.asyncio
async def test_get_by_name_defaults_summary_fields_when_unset():
    record = {
        'uuid': 'saga-1',
        'name': 'trip',
        'group_id': 'demo',
        'created_at': '2026-08-13T00:00:00',
        'summary': None,
        'first_episode_uuid': None,
        'last_episode_uuid': None,
        'last_summarized_at': None,
        'last_summarized_episode_valid_at': None,
    }
    executor = SimpleNamespace(execute_query=AsyncMock(return_value=([record], None, None)))

    saga = await _SagaOps().get_by_name(executor, 'trip', 'demo')

    assert saga is not None
    assert saga.summary == ''
    assert saga.last_summarized_at is None
    assert saga.last_summarized_episode_valid_at is None
