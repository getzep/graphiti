"""Regression tests for the entity boundary of edge invalidation.

A new fact may only contradict stored facts that share at least one entity with
it.  A fact about Acme Corp and a fact about Globex Corp are different subjects,
even when both mention an SSO provider.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode, EpisodicNode
from graphiti_core.search.search_config import SearchResults
from graphiti_core.utils.maintenance import edge_operations as edge_ops
from graphiti_core.utils.maintenance.edge_operations import resolve_extracted_edges
from tests.llm_runtime_helpers import make_clients_for


def _edge(
    uuid: str,
    source: str,
    target: str,
    fact: str,
    valid_at: datetime,
) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        source_node_uuid=source,
        target_node_uuid=target,
        name='RELATES_TO',
        group_id='group_1',
        fact=fact,
        episodes=[],
        created_at=valid_at,
        valid_at=valid_at,
        invalid_at=None,
    )


def _clients(llm_client: MagicMock):
    return make_clients_for(
        llm_client,
        driver=MagicMock(),
        embedder=MagicMock(),
        cross_encoder=MagicMock(),
        tracer=MagicMock(),
    )


async def _resolve_with_invalidation_candidate(
    monkeypatch: pytest.MonkeyPatch,
    *,
    extracted: EntityEdge,
    candidate: EntityEdge,
    nodes: list[EntityNode],
) -> tuple[list[EntityEdge], list[EntityEdge], MagicMock]:
    """Resolve one extracted edge whose invalidation search returns one candidate."""
    monkeypatch.setattr(edge_ops, 'create_entity_edge_embeddings', AsyncMock(return_value=None))

    async def fake_search(clients, query, group_ids=None, config=None, search_filter=None, **kw):
        if getattr(search_filter, 'edge_node_uuids', None) is not None:
            return SearchResults(edges=[candidate])
        if getattr(search_filter, 'edge_source_node_uuids', None):
            return SearchResults()
        return SearchResults(edges=[candidate])

    monkeypatch.setattr(edge_ops, 'search', AsyncMock(side_effect=fake_search))

    llm_client = MagicMock()
    llm_client.generate_response = AsyncMock(
        return_value={'duplicate_facts': [], 'contradicted_facts': [0]}
    )
    episode = EpisodicNode(
        uuid='episode_1',
        name='Episode',
        group_id='group_1',
        source='message',
        source_description='',
        content='content',
        valid_at=extracted.valid_at or datetime.now(UTC),
    )
    resolved, invalidated, _ = await resolve_extracted_edges(
        _clients(llm_client),
        [extracted],
        episode,
        nodes,
        {},
        {},
    )
    return resolved, invalidated, llm_client


@pytest.mark.asyncio
async def test_invalidation_does_not_cross_entity_boundaries(monkeypatch):
    """A similar fact about another entity cannot end this entity's fact."""
    acme_entra = _edge(
        'edge_acme_entra',
        'acme',
        'entra',
        'Acme Corp uses Entra ID as its SSO provider',
        datetime(2026, 4, 15, tzinfo=UTC),
    )
    globex_okta = _edge(
        'edge_globex_okta',
        'globex',
        'okta',
        'Globex Corp requires Okta SSO',
        datetime(2026, 4, 22, tzinfo=UTC),
    )
    nodes = [
        EntityNode(uuid='acme', name='Acme Corp', group_id='group_1'),
        EntityNode(uuid='entra', name='Entra ID', group_id='group_1'),
        EntityNode(uuid='globex', name='Globex Corp', group_id='group_1'),
        EntityNode(uuid='okta', name='Okta SSO', group_id='group_1'),
    ]

    _, invalidated, llm_client = await _resolve_with_invalidation_candidate(
        monkeypatch,
        extracted=globex_okta,
        candidate=acme_entra,
        nodes=nodes,
    )

    assert invalidated == []
    assert acme_entra.invalid_at is None
    llm_client.generate_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalidation_keeps_a_candidate_that_shares_an_entity(monkeypatch):
    """A fact about the same subject can still end an earlier fact."""
    ana_acme = _edge(
        'edge_ana_acme',
        'ana',
        'acme',
        'Ana works at Acme',
        datetime(2026, 1, 1, tzinfo=UTC),
    )
    ana_bolt = _edge(
        'edge_ana_bolt',
        'ana',
        'bolt',
        'Ana works at Bolt',
        datetime(2026, 2, 1, tzinfo=UTC),
    )
    nodes = [
        EntityNode(uuid='ana', name='Ana', group_id='group_1'),
        EntityNode(uuid='acme', name='Acme', group_id='group_1'),
        EntityNode(uuid='bolt', name='Bolt', group_id='group_1'),
    ]

    _, invalidated, llm_client = await _resolve_with_invalidation_candidate(
        monkeypatch,
        extracted=ana_bolt,
        candidate=ana_acme,
        nodes=nodes,
    )

    assert [edge.uuid for edge in invalidated] == ['edge_ana_acme']
    assert ana_acme.invalid_at == ana_bolt.valid_at
    llm_client.generate_response.assert_awaited_once()
