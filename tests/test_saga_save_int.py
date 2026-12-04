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

from datetime import timedelta
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client import LLMClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.utils.datetime_utils import utc_now
from tests.helpers_test import GraphProvider
from tests.llm_runtime_helpers import make_llm_runtime

pytestmark = pytest.mark.integration


async def test_saga_fields_round_trip_through_episode_ingestion(graph_driver, mock_embedder):
    if graph_driver.provider not in {GraphProvider.NEO4J, GraphProvider.FALKORDB}:
        pytest.skip('This case requires Neo4j or FalkorDB')

    async def generate_response(_messages, *, prompt_name=None, **_kwargs):
        if prompt_name == 'extract_nodes.extract_message':
            return {'extracted_entities': []}
        if prompt_name == 'extract_edges.edge':
            return {'edges': []}
        if prompt_name == 'summarize_sagas.summarize_saga':
            return {'summary': 'The saga summary is complete.'}
        raise AssertionError(f'Unexpected prompt: {prompt_name}')

    llm_client = Mock(spec=LLMClient)
    llm_client.generate_response = AsyncMock(side_effect=generate_response)
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(llm_client),
        embedder=mock_embedder,
        cross_encoder=Mock(spec=CrossEncoderClient),
    )
    group_id = graph_driver._database
    saga_name = f'saga-{uuid4()}'
    start = utc_now()
    episodes = []

    try:
        for index in range(2):
            result = await graphiti.add_episode(
                name=f'episode-{index}',
                episode_body=f'episode content {index}',
                source_description='integration test',
                reference_time=start + timedelta(minutes=index),
                source=EpisodeType.message,
                group_id=group_id,
                saga=saga_name,
            )
            episodes.append(result.episode)

        sagas = await graphiti.nodes.saga.get_by_group_ids([group_id])
        saga = next(node for node in sagas if node.name == saga_name)

        assert saga.first_episode_uuid == episodes[0].uuid
        assert saga.last_episode_uuid == episodes[1].uuid
        assert saga.last_summarized_at is None

        await graphiti.summarize_saga(saga.uuid, group_id=group_id)

        saved_sagas = await graphiti.nodes.saga.get_by_group_ids([group_id])
        saved_saga = next(node for node in saved_sagas if node.uuid == saga.uuid)

        assert saved_saga.first_episode_uuid == episodes[0].uuid
        assert saved_saga.last_episode_uuid == episodes[1].uuid
        assert saved_saga.summary == 'The saga summary is complete.'
        assert saved_saga.last_summarized_at is not None
    finally:
        for episode in episodes:
            await graphiti.remove_episode(episode.uuid, group_id=group_id)
        sagas = await graphiti.nodes.saga.get_by_group_ids([group_id])
        for saga in sagas:
            if saga.name == saga_name:
                await graphiti.nodes.saga.delete(saga)
