from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

import graphiti_core.search.search as search_module
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.nodes import CommunityNode, EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search import community_search, episode_search, node_search
from graphiti_core.search.search_config import (
    CommunitySearchConfig,
    EpisodeSearchConfig,
    NodeSearchConfig,
    Reranker,
    SearchMethod,
)
from graphiti_core.search.search_filters import SearchFilters

NOW = datetime(2026, 1, 1, tzinfo=UTC)
DRIVER = cast(GraphDriver, SimpleNamespace())


class RecordingCrossEncoder(CrossEncoderClient):
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[list[str]] = []

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        self.calls.append(list(passages))
        ranked = [(passage, self.scores[passage]) for passage in passages]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked


def _entity(uuid: str, name: str, summary: str) -> EntityNode:
    return EntityNode(
        uuid=uuid,
        name=name,
        group_id='group',
        created_at=NOW,
        summary=summary,
    )


def _episode(uuid: str, content: str) -> EpisodicNode:
    return EpisodicNode(
        uuid=uuid,
        name=uuid,
        group_id='group',
        created_at=NOW,
        source=EpisodeType.message,
        source_description='chat',
        content=content,
        valid_at=NOW,
    )


def _community(uuid: str, name: str) -> CommunityNode:
    return CommunityNode(uuid=uuid, name=name, group_id='group', created_at=NOW)


@pytest.mark.asyncio
async def test_node_cross_encoder_keeps_same_name_candidates(monkeypatch: pytest.MonkeyPatch):
    first = _entity('alice-eng', 'Alice', 'Alice is a backend engineer.')
    second = _entity('alice-doc', 'Alice', 'Alice is a pediatrician.')
    bob = _entity('bob', 'Bob', 'Bob is unrelated.')
    cross_encoder = RecordingCrossEncoder({'Alice': 0.9, 'Bob': 0.2})

    async def fake_node_fulltext_search(*args: Any, **kwargs: Any) -> list[EntityNode]:
        return [first, second, bob]

    monkeypatch.setattr(search_module, 'node_fulltext_search', fake_node_fulltext_search)

    nodes, scores = await node_search(
        driver=DRIVER,
        cross_encoder=cross_encoder,
        query='Alice',
        query_vector=[],
        group_ids=['group'],
        config=NodeSearchConfig(
            search_methods=[SearchMethod.bm25],
            reranker=Reranker.cross_encoder,
        ),
        search_filter=SearchFilters(),
    )

    assert cross_encoder.calls == [['Alice', 'Bob']]
    assert [node.uuid for node in nodes] == ['alice-eng', 'alice-doc', 'bob']
    assert scores == [0.9, 0.9, 0.2]


@pytest.mark.asyncio
async def test_node_cross_encoder_shared_passage_respects_min_score(
    monkeypatch: pytest.MonkeyPatch,
):
    first = _entity('alice-eng', 'Alice', 'Alice is a backend engineer.')
    second = _entity('alice-doc', 'Alice', 'Alice is a pediatrician.')
    bob = _entity('bob', 'Bob', 'Bob is unrelated.')
    cross_encoder = RecordingCrossEncoder({'Alice': 0.8, 'Bob': 0.3})

    async def fake_node_fulltext_search(*args: Any, **kwargs: Any) -> list[EntityNode]:
        return [first, second, bob]

    monkeypatch.setattr(search_module, 'node_fulltext_search', fake_node_fulltext_search)

    nodes, scores = await node_search(
        driver=DRIVER,
        cross_encoder=cross_encoder,
        query='Alice',
        query_vector=[],
        group_ids=['group'],
        config=NodeSearchConfig(
            search_methods=[SearchMethod.bm25],
            reranker=Reranker.cross_encoder,
        ),
        search_filter=SearchFilters(),
        reranker_min_score=0.5,
    )

    assert [node.uuid for node in nodes] == ['alice-eng', 'alice-doc']
    assert scores == [0.8, 0.8]


@pytest.mark.asyncio
async def test_episode_cross_encoder_keeps_duplicate_contents(monkeypatch: pytest.MonkeyPatch):
    first = _episode('ep-1', 'user: ok, thanks')
    second = _episode('ep-2', 'user: ok, thanks')
    third = _episode('ep-3', 'user: what is the status?')
    cross_encoder = RecordingCrossEncoder(
        {'user: ok, thanks': 0.7, 'user: what is the status?': 0.2}
    )

    async def fake_episode_fulltext_search(*args: Any, **kwargs: Any) -> list[EpisodicNode]:
        return [first, second, third]

    monkeypatch.setattr(search_module, 'episode_fulltext_search', fake_episode_fulltext_search)

    episodes, scores = await episode_search(
        driver=DRIVER,
        cross_encoder=cross_encoder,
        query='ok',
        _query_vector=[],
        group_ids=['group'],
        config=EpisodeSearchConfig(
            search_methods=[SearchMethod.bm25],
            reranker=Reranker.cross_encoder,
        ),
    )

    assert cross_encoder.calls == [['user: ok, thanks', 'user: what is the status?']]
    assert [episode.uuid for episode in episodes] == ['ep-1', 'ep-2', 'ep-3']
    assert scores == [0.7, 0.7, 0.2]


@pytest.mark.asyncio
async def test_community_cross_encoder_keeps_same_name_and_deduplicates_candidates(
    monkeypatch: pytest.MonkeyPatch,
):
    first = _community('team-1', 'Team')
    second = _community('team-2', 'Team')
    other = _community('other', 'Other')
    cross_encoder = RecordingCrossEncoder({'Team': 0.6, 'Other': 0.1})

    async def fake_community_fulltext_search(*args: Any, **kwargs: Any) -> list[CommunityNode]:
        return [first, second, other]

    async def fake_community_similarity_search(*args: Any, **kwargs: Any) -> list[CommunityNode]:
        return [first]

    monkeypatch.setattr(search_module, 'community_fulltext_search', fake_community_fulltext_search)
    monkeypatch.setattr(
        search_module, 'community_similarity_search', fake_community_similarity_search
    )

    communities, scores = await community_search(
        driver=DRIVER,
        cross_encoder=cross_encoder,
        query='team',
        query_vector=[],
        group_ids=['group'],
        config=CommunitySearchConfig(
            search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
            reranker=Reranker.cross_encoder,
        ),
    )

    assert cross_encoder.calls == [['Team', 'Other']]
    assert [community.uuid for community in communities] == ['team-1', 'team-2', 'other']
    assert scores == [0.6, 0.6, 0.1]


@pytest.mark.parametrize(('score', 'threshold'), [(float('nan'), 0.0), (1.0, float('nan'))])
def test_unordered_scores_do_not_pass_threshold(score, threshold):
    assert search_module._expand_ranked_passages(
        [('text', score)], {'text': ['a', 'b']}, threshold
    ) == ([], [])
