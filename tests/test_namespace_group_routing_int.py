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

from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.namespaces.nodes import NodeNamespace
from graphiti_core.nodes import EntityNode


@pytest.mark.integration
@pytest.mark.parametrize('graph_driver', [GraphProvider.FALKORDB], indirect=True)
async def test_falkor_namespace_routes_named_group_for_read_update_delete(graph_driver):
    group_id = f'namespace-route-{uuid4().hex}'
    embedder = Mock()
    embedder.create = AsyncMock(return_value=[1.0])
    namespace = NodeNamespace(graph_driver, embedder)
    node = EntityNode(
        uuid=str(uuid4()),
        name='route test',
        group_id=group_id,
        name_embedding=[1.0],
        summary='before update',
    )
    scoped_driver = graph_driver.clone(database=group_id)

    try:
        await scoped_driver.entity_node_ops.save(scoped_driver, node)

        loaded_node = await namespace.entity.get_by_uuid(node.uuid, group_id)
        assert loaded_node.summary == 'before update'

        loaded_node.summary = 'after update'
        await namespace.entity.save(loaded_node)
        updated_node = await namespace.entity.get_by_uuid(node.uuid, group_id)
        assert updated_node.summary == 'after update'

        await namespace.entity.delete(updated_node)
        with pytest.raises(NodeNotFoundError):
            await namespace.entity.get_by_uuid(node.uuid, group_id)
    finally:
        await namespace.entity.delete_by_group_id(group_id)
