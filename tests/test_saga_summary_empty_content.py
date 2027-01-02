from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip('relate')

from graphiti_core.driver.relate_driver import RelateDriver
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import SagaNode
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.llm_runtime_helpers import make_llm_runtime


async def _add_episode(driver, uuid, content, created_at):
    await driver.execute_query(
        """MATCH (s:Saga {uuid: $saga_uuid})
           CREATE (e:Episodic {uuid: $uuid, group_id: $group_id, content: $content,
                               created_at: $created_at, valid_at: $valid_at})
           CREATE (s)-[:HAS_EPISODE]->(e)""",
        saga_uuid='saga',
        uuid=uuid,
        group_id='group',
        content=content,
        created_at=created_at,
        valid_at=created_at,
    )


async def test_summarize_saga_skips_empty_page():
    now = datetime(2026, 1, 1, tzinfo=UTC)
    driver = RelateDriver()
    try:
        await driver.saga_node_ops.save(
            driver, SagaNode(uuid='saga', name='saga', group_id='group', created_at=now)
        )
        for i in range(20):
            await _add_episode(driver, f'{i:02}', '', now + timedelta(seconds=i))
        last = now + timedelta(seconds=20)
        await _add_episode(driver, '20', 'real text', last)
        llm = SimpleNamespace(generate_response=AsyncMock(return_value={'summary': 'updated'}))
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

        saga = await graphiti.summarize_saga('saga', group_id='group')
        assert llm.generate_response.await_count == 1
        assert saga.summary == 'updated'
        assert saga.last_summarized_at == last
        assert saga.last_summarized_episode_uuid == '20'
        assert saga.last_summarized_episode_valid_at == last
        assert (
            await driver.saga_node_ops.get_by_uuid(driver, 'saga', 'group')
        ).summary == 'updated'
        await graphiti.summarize_saga('saga', group_id='group')
        assert llm.generate_response.await_count == 1
    finally:
        await driver.close()


@pytest.mark.parametrize('cursor', ['initial', 'timestamp', 'composite'])
async def test_summary_query_filters_before_limit_and_preserves_cursor(cursor):
    now = datetime(2026, 1, 1, tzinfo=UTC)
    driver = RelateDriver()
    try:
        await driver.saga_node_ops.save(
            driver, SagaNode(uuid='saga', name='saga', group_id='group', created_at=now)
        )
        for i in range(20):
            await _add_episode(driver, f'a{i:02}', '' if i % 2 else None, now)
        for uuid, content in [('z1', ' '), ('z2', 'real'), ('z3', 'later')]:
            await _add_episode(driver, uuid, content, now)
        since = None if cursor == 'initial' else now
        after_uuid = 'a00' if cursor == 'composite' else None
        rows = await driver.saga_node_ops.get_episodes_for_summary(
            driver, 'saga', 'group', since, limit=2, after_uuid=after_uuid
        )
        assert [(row['uuid'], row['content']) for row in rows] == [('z1', ' '), ('z2', 'real')]
        rows = await driver.saga_node_ops.get_episodes_for_summary(
            driver, 'saga', 'group', now, limit=2, after_uuid='z2'
        )
        assert [row['uuid'] for row in rows] == ['z3']
    finally:
        await driver.close()
