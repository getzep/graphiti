from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

from graphiti_core.driver.neo4j.operations.saga_node_ops import Neo4jSagaNodeOperations
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import SagaNode, get_saga_node_from_record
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
        return {'summary': f'summary {len(self.calls)}'}


def _make_graphiti(episodes, saga, llm):
    seek_calls = []

    async def get_episodes_for_summary(
        _executor, _saga_uuid, _group_id, since, limit, after_uuid=None
    ):
        seek_calls.append({'since': since, 'after_uuid': after_uuid, 'limit': limit})
        ordered = sorted(episodes, key=lambda episode: (episode['created_at'], episode['uuid']))
        if since is not None:
            if after_uuid is not None:
                ordered = [
                    episode
                    for episode in ordered
                    if episode['created_at'] > since
                    or (episode['created_at'] == since and episode['uuid'] > after_uuid)
                ]
            else:
                ordered = [episode for episode in ordered if episode['created_at'] >= since]
        return [dict(episode, content=episode['content'][:]) for episode in ordered[:limit]]

    driver = SimpleNamespace(_database='graph-1')
    saved = []

    async def save_saga(_executor, node):
        saved.append(node)

    driver.saga_node_ops = SimpleNamespace(
        get_by_uuid=AsyncMock(side_effect=lambda _executor, _uuid, _group_id: saga),
        save=AsyncMock(side_effect=save_saga),
        get_episodes_for_summary=AsyncMock(side_effect=get_episodes_for_summary),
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
    return graphiti, seek_calls, saved


async def test_saga_summary_picks_up_episode_tied_with_watermark():
    """Two episodes share one created_at and exceed the budget: the deferred one
    must be selected on the next run instead of being skipped by a strict >."""
    created_at = _dt(5)
    episodes = [
        {
            'uuid': 'episode-a',
            'content': 'alpha ' + ('a' * 60_000),
            'valid_at': _dt(1),
            'created_at': created_at,
        },
        {
            'uuid': 'episode-b',
            'content': 'beta ' + ('b' * 60_000),
            'valid_at': _dt(2),
            'created_at': created_at,
        },
    ]
    saga = SagaNode(uuid='saga-1', name='test saga', group_id='graph-1', created_at=_dt(0))
    llm = _RecordingLLM()
    graphiti, seek_calls, saved = _make_graphiti(episodes, saga, llm)

    await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert len(llm.calls) == 1
    assert 'alpha' in llm.calls[0] and 'beta' not in llm.calls[0]
    assert seek_calls[0] == {'since': None, 'after_uuid': None, 'limit': 20}
    assert saga.last_summarized_at == created_at
    assert saga.last_summarized_episode_uuid == 'episode-a'

    await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert len(llm.calls) == 2
    assert 'beta' in llm.calls[1] and 'alpha' not in llm.calls[1]
    assert seek_calls[1] == {
        'since': created_at,
        'after_uuid': 'episode-a',
        'limit': 20,
    }
    assert saga.last_summarized_at == created_at
    assert saga.last_summarized_episode_uuid == 'episode-b'
    assert saved and saved[-1] is saga

    await graphiti.summarize_saga('saga-1', group_id='graph-1')
    assert len(llm.calls) == 2


async def test_legacy_saga_without_uuid_watermark_recovers_tied_episodes():
    """A pre-upgrade saga with last_summarized_at set and no uuid cursor must
    recover deferred episodes tied with the watermark, then stop repeating once
    the uuid cursor is populated."""
    created_at = _dt(5)
    episodes = [
        {
            'uuid': 'episode-a',
            'content': 'alpha ' + ('a' * 60_000),
            'valid_at': _dt(1),
            'created_at': created_at,
        },
        {
            'uuid': 'episode-b',
            'content': 'beta ' + ('b' * 60_000),
            'valid_at': _dt(2),
            'created_at': created_at,
        },
    ]
    saga = SagaNode(
        uuid='saga-1',
        name='test saga',
        group_id='graph-1',
        created_at=_dt(0),
        summary='prior summary covering alpha',
        last_summarized_at=created_at,
        last_summarized_episode_uuid=None,
    )
    llm = _RecordingLLM()
    graphiti, seek_calls, _saved = _make_graphiti(episodes, saga, llm)

    # First run after upgrade uses >= since to backfill the uuid cursor.
    await graphiti.summarize_saga('saga-1', group_id='graph-1')
    assert len(llm.calls) == 1
    assert 'alpha' in llm.calls[0] and 'beta' not in llm.calls[0]
    assert seek_calls[0] == {'since': created_at, 'after_uuid': None, 'limit': 20}
    assert saga.last_summarized_at == created_at
    assert saga.last_summarized_episode_uuid == 'episode-a'

    # Second run uses the composite (created_at, uuid) cursor and recovers beta.
    await graphiti.summarize_saga('saga-1', group_id='graph-1')
    assert len(llm.calls) == 2
    assert 'beta' in llm.calls[1] and 'alpha' not in llm.calls[1]
    assert seek_calls[1] == {
        'since': created_at,
        'after_uuid': 'episode-a',
        'limit': 20,
    }
    assert saga.last_summarized_at == created_at
    assert saga.last_summarized_episode_uuid == 'episode-b'

    # Third run sees no remaining episodes.
    await graphiti.summarize_saga('saga-1', group_id='graph-1')
    assert len(llm.calls) == 2


async def test_get_episodes_for_summary_uses_gte_when_after_uuid_is_none():
    executor = SimpleNamespace(execute_query=AsyncMock(return_value=([], None, None)))
    operations = Neo4jSagaNodeOperations()

    await operations.get_episodes_for_summary(
        executor, 'saga-1', 'graph-1', _dt(5), 20, after_uuid=None
    )

    query = executor.execute_query.await_args.args[0]
    assert 'e.created_at >= $since' in query
    assert 'ORDER BY e.created_at ASC, e.uuid ASC' in query
    assert 'e.uuid AS uuid' in query
    assert 'after_uuid' not in executor.execute_query.await_args.kwargs


async def test_get_episodes_for_summary_uses_uuid_tiebreaker():
    executor = SimpleNamespace(execute_query=AsyncMock(return_value=([], None, None)))
    operations = Neo4jSagaNodeOperations()

    await operations.get_episodes_for_summary(
        executor, 'saga-1', 'graph-1', _dt(5), 20, after_uuid='episode-a'
    )

    query = executor.execute_query.await_args.args[0]
    assert 'e.created_at > $since OR (e.created_at = $since AND e.uuid > $after_uuid)' in query
    assert 'ORDER BY e.created_at ASC, e.uuid ASC' in query
    assert 'e.uuid AS uuid' in query
    assert executor.execute_query.await_args.kwargs['after_uuid'] == 'episode-a'


def test_saga_record_includes_summarized_episode_uuid():
    record = {
        'uuid': 'saga-1',
        'name': 'test saga',
        'group_id': 'graph-1',
        'created_at': _dt(0),
        'summary': 'summary',
        'first_episode_uuid': 'episode-a',
        'last_episode_uuid': 'episode-b',
        'last_summarized_at': _dt(5),
        'last_summarized_episode_uuid': 'episode-a',
        'last_summarized_episode_valid_at': _dt(2),
    }

    saga = get_saga_node_from_record(record)

    assert saga.last_summarized_episode_uuid == 'episode-a'
