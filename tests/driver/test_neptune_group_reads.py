from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from graphiti_core.driver.neptune.operations.entity_edge_ops import NeptuneEntityEdgeOperations
from graphiti_core.driver.neptune.operations.entity_node_ops import NeptuneEntityNodeOperations


@pytest.mark.asyncio
async def test_neptune_entity_edge_group_read_parses_string_embedding():
    record = {
        'uuid': 'edge-1',
        'source_node_uuid': 'source-1',
        'target_node_uuid': 'target-1',
        'fact': 'Mira works for Acme.',
        'fact_embedding': '0.1,0.2,0.3',
        'name': 'WORKS_FOR',
        'group_id': 'group-1',
        'episodes': [],
        'created_at': datetime.now(UTC),
        'expired_at': None,
        'valid_at': None,
        'invalid_at': None,
        'reference_time': None,
        'attributes': {},
    }
    executor = SimpleNamespace(execute_query=AsyncMock(return_value=([record], None, None)))

    edges = await NeptuneEntityEdgeOperations().get_by_group_ids(
        executor,
        ['group-1'],
        with_embeddings=True,
    )

    assert edges[0].fact_embedding == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_neptune_entity_node_group_read_parses_string_embedding():
    record = {
        'uuid': 'node-1',
        'name': 'Mira',
        'name_embedding': '0.1,0.2,0.3',
        'group_id': 'group-1',
        'created_at': datetime.now(UTC),
        'summary': '',
        'labels': ['Entity'],
        'attributes': {},
    }
    executor = SimpleNamespace(execute_query=AsyncMock(return_value=([record], None, None)))

    nodes = await NeptuneEntityNodeOperations().get_by_group_ids(
        executor,
        ['group-1'],
        with_embeddings=True,
    )

    assert nodes[0].name_embedding == [0.1, 0.2, 0.3]
