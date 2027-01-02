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
from tests.helpers_test import GraphProvider, group_id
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


async def _saga_of_three(graph_driver, mock_embedder, *, summarize_after: int):
    """Add three episodes to a saga, and summarize it after the first ``summarize_after``."""
    if graph_driver.provider == GraphProvider.NEPTUNE:
        pytest.skip('This case has no Neptune fixture')
    prompts = []

    async def generate_response(messages, *, prompt_name=None, **_kwargs):
        if prompt_name == 'summarize_sagas.summarize_saga':
            prompts.append(messages[-1].content)
            return {'summary': f'summary {len(prompts)}'}
        return {'extracted_entities': [], 'edges': []}

    llm_client = Mock(spec=LLMClient)
    llm_client.generate_response = AsyncMock(side_effect=generate_response)
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_runtime=make_llm_runtime(llm_client),
        embedder=mock_embedder,
        cross_encoder=Mock(spec=CrossEncoderClient),
    )
    saga_name = f'saga-{uuid4()}'
    start = utc_now()

    async def get_saga():
        sagas = await graphiti.nodes.saga.get_by_group_ids([group_id])
        return next(node for node in sagas if node.name == saga_name)

    uuids = []
    for index in range(3):
        result = await graphiti.add_episode(
            name=f'episode-{index}',
            episode_body=f'content-{index}',
            source_description='integration test',
            reference_time=start + timedelta(minutes=index),
            source=EpisodeType.text,
            group_id=group_id,
            saga=saga_name,
        )
        uuids.append(result.episode.uuid)
        if index + 1 == summarize_after:
            await graphiti.summarize_saga((await get_saga()).uuid, group_id)
    return graphiti, get_saga, uuids, prompts


async def test_remove_episode_clears_saga_summary_that_covers_it(graph_driver, mock_embedder):
    graphiti, get_saga, uuids, prompts = await _saga_of_three(
        graph_driver, mock_embedder, summarize_after=3
    )
    assert (await get_saga()).summary == 'summary 1'

    await graphiti.remove_episode(uuids[1], group_id=group_id)

    saga = await get_saga()
    assert saga.summary == ''
    assert saga.last_summarized_at is None
    assert saga.last_summarized_episode_uuid is None
    assert saga.last_summarized_episode_valid_at is None

    saga = await graphiti.summarize_saga(saga.uuid, group_id)
    assert saga.summary == 'summary 2'
    assert 'content-0' in prompts[-1] and 'content-2' in prompts[-1]
    assert 'content-1' not in prompts[-1] and 'summary 1' not in prompts[-1]


async def test_remove_episode_keeps_saga_summary_that_does_not_cover_it(
    graph_driver, mock_embedder
):
    graphiti, get_saga, uuids, _ = await _saga_of_three(
        graph_driver, mock_embedder, summarize_after=2
    )
    before = await get_saga()

    await graphiti.remove_episode(uuids[2], group_id=group_id)

    saga = await get_saga()
    assert saga.summary == before.summary == 'summary 1'
    assert saga.last_summarized_at == before.last_summarized_at
    assert saga.last_summarized_episode_uuid == uuids[1]


async def test_remove_episode_moves_first_and_last_episode_of_saga(graph_driver, mock_embedder):
    graphiti, get_saga, uuids, _ = await _saga_of_three(
        graph_driver, mock_embedder, summarize_after=0
    )

    await graphiti.remove_episode(uuids[0], group_id=group_id)
    saga = await get_saga()
    assert (saga.first_episode_uuid, saga.last_episode_uuid) == (uuids[1], uuids[2])

    await graphiti.remove_episode(uuids[2], group_id=group_id)
    saga = await get_saga()
    assert (saga.first_episode_uuid, saga.last_episode_uuid) == (uuids[1], uuids[1])

    await graphiti.remove_episode(uuids[1], group_id=group_id)
    saga = await get_saga()
    assert (saga.first_episode_uuid, saga.last_episode_uuid) == (None, None)
