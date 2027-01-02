"""
Copyright 2026, Zep Software, Inc.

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

import inspect
import warnings
from unittest.mock import MagicMock, call

import pytest

from graphiti_core.driver.neptune.operations.graph_ops import NeptuneGraphMaintenanceOperations
from graphiti_core.driver.neptune_driver import NeptuneDriver, aoss_indices


def _make_stub_neptune_driver(existing_indices: set[str]) -> NeptuneDriver:
    driver = NeptuneDriver.__new__(NeptuneDriver)
    aoss_client = MagicMock()
    aoss_client.indices.exists.side_effect = lambda *, index: index in existing_indices
    driver.aoss_client = aoss_client
    driver._graph_ops = NeptuneGraphMaintenanceOperations(driver=driver)
    return driver


def test_delete_all_indexes_is_coroutine_function() -> None:
    assert inspect.iscoroutinefunction(NeptuneDriver.delete_all_indexes)


@pytest.mark.asyncio
async def test_delete_all_indexes_awaits_aoss_deletion() -> None:
    index_names = [index['index_name'] for index in aoss_indices]
    existing = {index_names[0], index_names[-1]}
    driver = _make_stub_neptune_driver(existing)

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        result = await driver.delete_all_indexes()

    assert result is None
    assert driver.aoss_client.indices.exists.call_args_list == [
        call(index=name) for name in index_names
    ]
    assert driver.aoss_client.indices.delete.call_args_list == [
        call(index=name) for name in index_names if name in existing
    ]


@pytest.mark.asyncio
async def test_delete_all_indexes_impl_awaits_aoss_deletion() -> None:
    index_names = [index['index_name'] for index in aoss_indices]
    existing = {index_names[1]}
    driver = _make_stub_neptune_driver(existing)

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        result = await driver.delete_all_indexes_impl()

    assert result is None
    assert driver.aoss_client.indices.exists.call_args_list == [
        call(index=name) for name in index_names
    ]
    assert driver.aoss_client.indices.delete.call_args_list == [call(index=index_names[1])]
