from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from graphiti_core.driver.neo4j.operations.saga_node_ops import Neo4jSagaNodeOperations
from graphiti_core.graphiti import MAX_SAGA_EPISODES_FOR_SUMMARY
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import SagaNode
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.llm_runtime_helpers import make_llm_runtime


def _dt(minute: int) -> datetime:
    return datetime(2026, 1, 1, 0, minute, tzinfo=UTC)


class _RecordingLLM:
    def __init__(self):
        self.calls = []

    async def generate_response(
        self, messages, response_model=None, prompt_name=None, max_tokens=None, **_kwargs
    ):
        assert prompt_name == 'summarize_sagas.summarize_saga'
        self.calls.append('\n'.join(message.content for message in messages))
        return {'summary': 'summarized nonempty content'}


@pytest.mark.asyncio
async def test_get_episodes_for_summary_filters_empty_content_in_cypher():
    ops = Neo4jSagaNodeOperations()
    queries = []

    async def execute_query(query, **_kwargs):
        queries.append(query)
        return ([], None, None)

    executor = SimpleNamespace(execute_query=execute_query)

    await ops.get_episodes_for_summary(executor, 'saga-1', 'group-1', None, limit=20)
    await ops.get_episodes_for_summary(executor, 'saga-1', 'group-1', _dt(1), limit=20)
    await ops.get_episodes_for_summary(
        executor, 'saga-1', 'group-1', _dt(1), limit=20, after_uuid='ep-1'
    )

    assert len(queries) == 3
    for q in queries:
        assert 'e.content IS NOT NULL' in q
        assert "e.content <> ''" in q


@pytest.mark.asyncio
async def test_summarize_saga_advances_past_full_page_of_empty_episodes():
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    episodes = [
        {
            'uuid': f'ep-{i:03d}',
            'content': '' if i % 2 == 0 else None,
            'valid_at': base + timedelta(minutes=i),
            'created_at': base + timedelta(minutes=i),
        }
        for i in range(MAX_SAGA_EPISODES_FOR_SUMMARY)
    ]
    episodes.append(
        {
            'uuid': 'ep-nonempty',
            'content': 'Actual episode text after empty page',
            'valid_at': base + timedelta(minutes=MAX_SAGA_EPISODES_FOR_SUMMARY),
            'created_at': base + timedelta(minutes=MAX_SAGA_EPISODES_FOR_SUMMARY),
        }
    )

    saga = SagaNode(name='test-saga', group_id='group-1')
    llm = _RecordingLLM()
    saved = []

    async def get_episodes_for_summary(
        _executor, _saga_uuid, _group_id, since, limit, after_uuid=None
    ):
        ordered = sorted(episodes, key=lambda ep: (ep['created_at'], ep['uuid']))
        if since is not None:
            if after_uuid is not None:
                ordered = [
                    ep
                    for ep in ordered
                    if ep['created_at'] > since
                    or (ep['created_at'] == since and ep['uuid'] > after_uuid)
                ]
            else:
                ordered = [ep for ep in ordered if ep['created_at'] >= since]
        return [dict(ep) for ep in ordered[:limit]]

    async def save_saga(_executor, node):
        saved.append(node)

    driver = SimpleNamespace(_database='group-1')
    driver.saga_node_ops = SimpleNamespace(
        get_by_uuid=AsyncMock(return_value=saga),
        get_episodes_for_summary=get_episodes_for_summary,
        save=save_saga,
    )
    graphiti = make_bare_graphiti()
    graphiti.driver = driver
    graphiti.llm_runtime = make_llm_runtime(llm)
    graphiti.clients = GraphitiClients.model_construct(
        driver=driver,
        llm_runtime=graphiti.llm_runtime,
        embedder=SimpleNamespace(),
        cross_encoder=SimpleNamespace(),
        tracer=SimpleNamespace(),
    )

    updated = await graphiti.summarize_saga(saga.uuid, 'group-1')

    assert len(llm.calls) == 1
    assert 'Actual episode text after empty page' in llm.calls[0]
    assert updated.summary == 'summarized nonempty content'
    assert updated.last_summarized_episode_uuid == 'ep-nonempty'
    assert len(saved) == 1
