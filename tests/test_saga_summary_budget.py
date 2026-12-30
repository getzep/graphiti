from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from graphiti_core.graphiti import (
    MAX_SAGA_EPISODES_FOR_SUMMARY,
    SAGA_SUMMARY_MAX_EPISODE_CHARS,
    SAGA_SUMMARY_MAX_TOKENS,
    select_saga_summary_episodes,
)
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import SagaNode
from graphiti_core.prompts import create_prompt_library
from graphiti_core.prompts.models import ChatPrompt, SystemMessage, UserMessage
from graphiti_core.utils.text_utils import SAGA_SUMMARY_MAX_CHARS
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.llm_runtime_helpers import make_llm_runtime


def _dt(minute: int) -> datetime:
    return datetime(2026, 1, 1, 0, minute, tzinfo=UTC)


def test_saga_summary_budget_constants():
    assert MAX_SAGA_EPISODES_FOR_SUMMARY == 20
    assert SAGA_SUMMARY_MAX_EPISODE_CHARS == 100_000
    assert SAGA_SUMMARY_MAX_TOKENS == 8192
    assert SAGA_SUMMARY_MAX_CHARS == 4000


def test_saga_summary_episode_selection_respects_byte_budget():
    episodes = [
        ('a' * 40, None, _dt(1)),
        ('b' * 40, None, _dt(2)),
        ('c' * 40, None, _dt(3)),
    ]

    selected, selected_bytes, dropped = select_saga_summary_episodes(episodes, max_episode_chars=90)

    assert [content for content, _, _ in selected] == ['a' * 40, 'b' * 40]
    assert [created_at for _, _, created_at in selected] == [_dt(1), _dt(2)]
    assert selected_bytes == 80
    assert dropped is True


def test_saga_summary_episode_selection_counts_characters_not_utf8_bytes():
    episodes = [
        ('é' * 10, None, _dt(1)),
        ('a' * 10, None, _dt(2)),
    ]

    selected, selected_bytes, dropped = select_saga_summary_episodes(episodes, max_episode_chars=15)

    assert [content for content, _, _ in selected] == ['é' * 10]
    assert selected_bytes == len(('é' * 10).encode('utf-8'))
    assert dropped is True


def test_saga_summary_episode_selection_truncates_first_oversized_episode():
    selected, selected_bytes, dropped = select_saga_summary_episodes(
        [('é' * 10, None, _dt(1))], max_episode_chars=7
    )

    assert [content for content, _, _ in selected] == ['é' * 7]
    assert selected_bytes == len(('é' * 7).encode('utf-8'))
    assert dropped is True


class _FakeGraphOperations:
    def __init__(self, episodes=None):
        self.episodes = episodes or [
            ('a' * 40, _dt(1), _dt(11)),
            ('b' * 40, _dt(2), _dt(12)),
            ('c' * 40, _dt(3), _dt(13)),
        ]
        self.saved_saga = None

    async def saga_node_get_by_uuid(self, _cls, _driver, uuid: str):
        return SagaNode(uuid=uuid, name='test saga', group_id='graph-1', created_at=_dt(0))

    async def saga_node_save(self, saga, _driver):
        self.saved_saga = saga


class _FakeLLMClient:
    def __init__(self):
        self.messages = None
        self.max_tokens = None

    async def generate_response(
        self, messages, response_model=None, prompt_name=None, max_tokens=None, **_kwargs
    ):
        assert prompt_name == 'summarize_sagas.summarize_saga'
        self.messages = messages
        self.max_tokens = max_tokens
        return {'summary': 'updated summary'}


def _make_graphiti(operations, llm):
    graphiti = make_bare_graphiti()

    async def get_episodes_for_summary(
        _executor, _saga_uuid, _group_id, _since, limit, after_uuid=None
    ):
        return [
            {
                'content': content,
                'valid_at': valid_at,
                'created_at': created_at,
                'uuid': f'episode-{index}',
            }
            for index, (content, valid_at, created_at) in enumerate(operations.episodes)
        ]

    driver = SimpleNamespace()
    driver._database = 'graph-1'

    async def get_saga_by_uuid(executor, uuid, _group_id):
        return await operations.saga_node_get_by_uuid(SagaNode, executor, uuid)

    async def save_saga(executor, saga):
        await operations.saga_node_save(saga, executor)

    driver.saga_node_ops = SimpleNamespace(
        get_by_uuid=AsyncMock(side_effect=get_saga_by_uuid),
        save=AsyncMock(side_effect=save_saga),
        get_episodes_for_summary=AsyncMock(side_effect=get_episodes_for_summary),
    )
    graphiti.driver = driver
    graphiti.llm_runtime = make_llm_runtime(llm)
    graphiti.clients = GraphitiClients.model_construct(
        driver=graphiti.driver,
        llm_runtime=graphiti.llm_runtime,
        embedder=SimpleNamespace(),
        cross_encoder=SimpleNamespace(),
        tracer=SimpleNamespace(),
    )
    return graphiti


async def test_saga_summary_cursor_advances_only_to_latest_selected_episode(monkeypatch):
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_EPISODE_CHARS', 90)
    operations = _FakeGraphOperations()
    llm = _FakeLLMClient()
    graphiti = _make_graphiti(operations, llm)

    saga = await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert saga.summary == 'updated summary'
    assert saga.last_summarized_at == _dt(12)
    assert saga.last_summarized_episode_valid_at == _dt(2)
    assert saga._summary_episodes_fetched == 3
    assert saga._summary_episodes_selected == 2
    assert saga._summary_episodes_skipped == 1
    assert saga._summary_selected_episode_bytes == 80
    assert operations.saved_saga is saga
    assert llm.max_tokens == SAGA_SUMMARY_MAX_TOKENS


async def test_saga_summary_watermark_advances_for_partial_fetch_window(monkeypatch):
    """A 20-episode fetch that only fits five episodes must advance
    last_summarized_at to the fifth episode's created_at so the rest remain
    eligible on the next run."""
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_EPISODE_CHARS', 5_000)
    episodes = [('e' * 1_000, _dt(i), _dt(10 + i)) for i in range(1, 21)]
    operations = _FakeGraphOperations(episodes=episodes)
    llm = _FakeLLMClient()
    graphiti = _make_graphiti(operations, llm)

    saga = await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert saga._summary_episodes_fetched == 20
    assert saga._summary_episodes_selected == 5
    assert saga._summary_episodes_skipped == 15
    assert saga.last_summarized_at == _dt(15)
    assert saga.last_summarized_episode_valid_at == _dt(5)


class _LongSummaryLLMClient(_FakeLLMClient):
    async def generate_response(
        self, messages, response_model=None, prompt_name=None, max_tokens=None, **_kwargs
    ):
        await super().generate_response(
            messages, response_model=response_model, prompt_name=prompt_name, max_tokens=max_tokens
        )
        return {
            'summary': ('Kept sentence. ' + ('x' * (SAGA_SUMMARY_MAX_CHARS + 50)) + ' Dropped.')
        }


async def test_saga_summary_truncates_stored_text_to_8k_chars():
    operations = _FakeGraphOperations()
    llm = _LongSummaryLLMClient()
    graphiti = _make_graphiti(operations, llm)

    saga = await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert len(saga.summary) <= SAGA_SUMMARY_MAX_CHARS
    assert saga.summary.startswith('Kept sentence.')
    assert 'Dropped.' not in saga.summary
    assert llm.max_tokens == SAGA_SUMMARY_MAX_TOKENS


async def test_saga_summary_cursor_follows_created_at_not_valid_at(monkeypatch):
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_EPISODE_CHARS', 50)
    operations = _FakeGraphOperations(
        episodes=[
            ('regular earlier ingestion', _dt(20), _dt(9)),
            ('backfill newer ingestion but older valid_at', _dt(1), _dt(10)),
        ]
    )
    graphiti = _make_graphiti(operations, _FakeLLMClient())

    saga = await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert saga.summary == 'updated summary'
    assert saga.last_summarized_at == _dt(9)
    assert saga.last_summarized_episode_valid_at == _dt(20)
    assert operations.saved_saga is saga


async def test_saga_summary_prompt_orders_selected_episodes_by_valid_at(monkeypatch):
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_EPISODE_CHARS', 200)
    operations = _FakeGraphOperations(
        episodes=[
            ('regular earlier ingestion', _dt(20), _dt(9)),
            ('backfill newer ingestion but older valid_at', _dt(1), _dt(10)),
        ]
    )
    graphiti = _make_graphiti(operations, _FakeLLMClient())

    await graphiti.summarize_saga('saga-1', group_id='graph-1')

    user_prompt = graphiti.llm_client.messages[1].content
    assert user_prompt.index('backfill newer ingestion') < user_prompt.index(
        'regular earlier ingestion'
    )


async def test_saga_summary_truncates_oversized_first_episode_and_advances_cursor(
    monkeypatch,
):
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_EPISODE_CHARS', 10)
    operations = _FakeGraphOperations()
    llm = _FakeLLMClient()
    graphiti = _make_graphiti(operations, llm)

    saga = await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert saga.summary == 'updated summary'
    assert saga.last_summarized_at == _dt(11)
    assert saga._summary_episodes_fetched == 3
    assert saga._summary_episodes_selected == 1
    assert saga._summary_episodes_skipped == 2
    assert saga._summary_selected_episode_bytes == 10
    assert llm.max_tokens == SAGA_SUMMARY_MAX_TOKENS
    assert operations.saved_saga is saga


async def test_saga_summary_prompt_stays_under_context_cap(monkeypatch):
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_PROMPT_BYTES', 12_000)
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_EPISODE_CHARS', 12_000)
    operations = _FakeGraphOperations(episodes=[('x' * 4_000, _dt(i), _dt(i)) for i in range(1, 8)])
    llm = _FakeLLMClient()
    graphiti = _make_graphiti(operations, llm)

    saga = await graphiti.summarize_saga('saga-1', group_id='graph-1')

    prompt_bytes = sum(len(message.content.encode('utf-8')) for message in llm.messages)
    assert prompt_bytes <= 12_000
    assert saga._summary_episodes_selected < 7
    assert saga._summary_episodes_skipped > 0
    assert saga.last_summarized_at == _dt(saga._summary_episodes_selected)
    assert llm.max_tokens == SAGA_SUMMARY_MAX_TOKENS


async def test_saga_summary_budget_uses_routed_prompt(monkeypatch):
    monkeypatch.setattr('graphiti_core.graphiti.SAGA_SUMMARY_MAX_PROMPT_BYTES', 25_000)
    episodes = [('x' * 4_000, _dt(index), _dt(index)) for index in range(1, 6)]

    default_llm = _FakeLLMClient()
    default_graphiti = _make_graphiti(_FakeGraphOperations(episodes=episodes), default_llm)
    default_saga = await default_graphiti.summarize_saga('saga-1', group_id='graph-1')

    def padded_prompt(context: dict[str, Any]) -> ChatPrompt:
        return ChatPrompt(
            system=SystemMessage(content='P' * 14_000),
            user=UserMessage(content='\n---\n'.join(context['episodes'])),
        )

    library = create_prompt_library({'summarize_sagas': {'summarize_saga': padded_prompt}})
    routed_llm = _FakeLLMClient()
    routed_graphiti = _make_graphiti(_FakeGraphOperations(episodes=episodes), routed_llm)
    routed_graphiti.clients = GraphitiClients.model_construct(
        driver=routed_graphiti.driver,
        llm_runtime=make_llm_runtime(routed_llm, library=library),
    )
    routed_saga = await routed_graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert routed_saga._summary_episodes_selected < default_saga._summary_episodes_selected
    for llm in (default_llm, routed_llm):
        prompt_bytes = sum(len(message.content.encode('utf-8')) for message in llm.messages)
        assert prompt_bytes <= 25_000
    assert routed_llm.messages[0].content.startswith('P' * 100)


class _ExistingSummaryGraphOperations(_FakeGraphOperations):
    async def saga_node_get_by_uuid(self, _cls, _driver, uuid: str):
        return SagaNode(
            uuid=uuid,
            name='test saga',
            group_id='graph-1',
            created_at=_dt(0),
            summary='previous summary',
            last_summarized_at=_dt(5),
            last_summarized_episode_valid_at=_dt(3),
        )


class _FixedResponseLLMClient(_FakeLLMClient):
    def __init__(self, response):
        super().__init__()
        self.response = response

    async def generate_response(
        self, messages, response_model=None, prompt_name=None, max_tokens=None, **_kwargs
    ):
        assert prompt_name == 'summarize_sagas.summarize_saga'
        self.messages = messages
        self.max_tokens = max_tokens
        return self.response


@pytest.mark.parametrize(
    'blank_response',
    [
        {'summary': ''},
        {'summary': '   \n\t'},
        {},
        {'summary': None},
        {'summary': ' ' * SAGA_SUMMARY_MAX_CHARS + 'meaningful text'},
    ],
    ids=['empty', 'whitespace', 'missing', 'none', 'blank-after-truncation'],
)
async def test_saga_summary_keeps_previous_summary_when_llm_returns_blank(blank_response):
    """A blank stored summary, including after truncation, must leave the previous
    summary and both watermarks unchanged so the episodes can be retried."""
    operations = _ExistingSummaryGraphOperations()
    graphiti = _make_graphiti(operations, _FixedResponseLLMClient(blank_response))

    saga = await graphiti.summarize_saga('saga-1', group_id='graph-1')

    assert graphiti.llm_client.messages is not None
    assert saga.summary == 'previous summary'
    assert saga.last_summarized_at == _dt(5)
    assert saga.last_summarized_episode_valid_at == _dt(3)
    assert operations.saved_saga is None
