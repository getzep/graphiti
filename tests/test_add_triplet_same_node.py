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
from unittest.mock import AsyncMock, Mock, patch

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from tests.helpers_test import group_id
from tests.llm_runtime_helpers import make_llm_runtime

pytest_plugins = ('pytest_asyncio', 'tests.helpers_test')


@pytest.fixture
def mock_llm_client():
    mock_llm = Mock(spec=LLMClient)
    mock_llm.config = Mock()
    mock_llm.model = 'test-model'
    mock_llm.small_model = 'test-small-model'
    mock_llm.temperature = 0.0
    mock_llm.max_tokens = 1000
    mock_llm.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [],
            'duplicate_facts': [],
            'invalidate_facts': [],
        }
    )
    return mock_llm


@pytest.fixture
def mock_cross_encoder_client():
    mock_cross_encoder = Mock(spec=CrossEncoderClient)
    mock_cross_encoder.config = Mock()
    mock_cross_encoder.rerank = AsyncMock(return_value=[])
    return mock_cross_encoder


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('edge_authority', 'authority', 'expected_authority'),
    [(None, 0, -4), (0, 0, 0), (3, 0, 3), (3, -2, -2)],
)
async def test_add_triplet_merges_attributes_when_endpoints_resolve_to_same_node(
    mock_llm_client,
    mock_embedder,
    mock_cross_encoder_client,
    edge_authority,
    authority,
    expected_authority,
):
    graph_driver = Mock()
    graph_driver.__class__ = GraphDriver
    graph_driver._database = group_id
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(mock_llm_client),
        embedder=mock_embedder,
        cross_encoder=mock_cross_encoder_client,
    )

    now = datetime.now()
    source = EntityNode(
        uuid='canonical-person',
        name='Alice',
        group_id=group_id,
        labels=['Person', 'SourceLabel'],
        created_at=now,
        summary='Source summary',
        attributes={'source_only': 's', 'status': 'new'},
        name_embedding=[0.1],
    )
    target = EntityNode(
        uuid='canonical-person',
        name='Alice',
        group_id=group_id,
        labels=['Person', 'TargetLabel'],
        created_at=now,
        summary='Target summary',
        attributes={'target_only': 't'},
        name_embedding=[0.1],
    )
    existing_source = EntityNode(
        uuid='canonical-person',
        name='Alice',
        group_id=group_id,
        labels=['Person'],
        created_at=now,
        summary='Existing summary',
        attributes={'existing': 'kept', 'status': 'old'},
        name_embedding=[0.1],
    )
    existing_target = existing_source.model_copy(deep=True)
    edge = EntityEdge(
        uuid='incoming-edge',
        source_node_uuid=source.uuid,
        target_node_uuid=target.uuid,
        name='KNOWS',
        fact='Alice knows Alice',
        group_id=group_id,
        episodes=[],
        created_at=now,
        valid_at=now,
        fact_embedding=[0.1],
    )
    if edge_authority is not None:
        edge.authority = edge_authority
    episode = EpisodicNode(
        name='Episode',
        group_id=group_id,
        source=EpisodeType.message,
        source_description='test',
        content='Alice knows Alice',
        valid_at=now,
        authority=-4,
    )

    save = AsyncMock()
    with (
        patch.object(
            graph_driver.entity_node_ops,
            'get_by_uuid',
            new=AsyncMock(side_effect=[existing_source, existing_target]),
        ),
        patch.object(
            graph_driver.entity_edge_ops,
            'get_by_uuid',
            new=AsyncMock(side_effect=EdgeNotFoundError(edge.uuid)),
        ),
        patch(
            'graphiti_core.graphiti.gather_edge_candidates',
            new=AsyncMock(return_value=[([], [])]),
        ),
        patch(
            'graphiti_core.graphiti.resolve_extracted_edge',
            new=AsyncMock(return_value=(edge, [], [])),
        ),
        patch(
            'graphiti_core.graphiti.create_entity_edge_embeddings',
            new=AsyncMock(),
        ),
        patch(
            'graphiti_core.graphiti.create_entity_node_embeddings',
            new=AsyncMock(),
        ),
        patch(
            'graphiti_core.graphiti.add_nodes_and_edges_bulk',
            new=save,
        ),
    ):
        await graphiti.add_triplet(source, edge, target, episode, authority=authority)

    saved_nodes = save.await_args.args[3]
    assert save.await_args.args[4][0].authority == expected_authority
    assert len(saved_nodes) == 1
    assert saved_nodes[0].uuid == 'canonical-person'
    assert saved_nodes[0].attributes == {
        'existing': 'kept',
        'source_only': 's',
        'status': 'new',
        'target_only': 't',
    }
