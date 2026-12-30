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
from unittest.mock import AsyncMock

import pytest

from graphiti_core import graphiti as graphiti_module
from graphiti_core.driver.relate_driver import RelateDriver
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_config import SearchResults
from graphiti_core.utils import bulk_utils
from graphiti_core.utils.maintenance import edge_operations
from tests.graphiti_test_helpers import make_bare_graphiti
from tests.ingestion.ingestion_fixtures import (
    GROUP,
    T0,
    T1,
    T2,
    Harness,
    make_edge,
    make_episode,
    make_node,
)


def test_backdated_correction_preserves_original_expiry_and_input_copies():
    resolved = make_edge(
        'stored',
        'Pat',
        'Rome',
        'Pat lives in Rome',
        episodes=['old', 'repeat'],
        valid_at=T0,
        invalid_at=T2,
        expired_at=T2 + timedelta(days=1),
        attributes={'city': 'Rome'},
    )
    refreshed = resolved.model_copy(
        update={'episodes': ['old', 'again'], 'attributes': {'city': 'Rome', 'country': 'Italy'}}
    )
    correction = resolved.model_copy(
        update={
            'episodes': ['old'],
            'invalid_at': T1.replace(tzinfo=None),
            'expired_at': T2 + timedelta(days=2),
            'attributes': {},
        }
    )
    inputs = [resolved, refreshed, correction]
    before = [edge.model_dump() for edge in inputs]

    [saved] = bulk_utils.coalesce_bulk_edge_updates([resolved, refreshed], [correction])

    assert saved.episodes == ['old', 'repeat', 'again']
    assert saved.attributes == {'city': 'Rome', 'country': 'Italy'}
    assert saved.invalid_at == T1
    assert saved.expired_at == resolved.expired_at
    assert [edge.model_dump() for edge in inputs] == before


async def _ingest_residences(monkeypatch, facts, decision):
    """Each episode reads its own copy of the stored fact before the batch writes."""
    h = Harness(monkeypatch)
    graphiti = make_bare_graphiti()
    graphiti.tracer = h.tracer
    graphiti.max_coroutines = 2
    graphiti._resolve_request_scope = h.graphiti._resolve_request_scope
    stored = make_edge('stored', 'Pat', 'Rome', 'Pat lives in Rome', episodes=['old'], valid_at=T0)
    h.graph.add(stored)

    async def extract(episode_context, *args, **kwargs):
        nodes, edges = {}, []
        for (episode, _), (person, city, _) in zip(episode_context, facts, strict=True):
            nodes[episode.uuid] = [make_node(person, person), make_node(city, city)]
            edge = make_edge(
                episode.name,
                person,
                city,
                episode.content,
                episodes=[episode.uuid],
                valid_at=episode.valid_at,
            )
            edges.append([edge])
        return nodes, {}, edges

    async def resolve_nodes(clients, nodes, *args, **kwargs):
        aliases = {node.uuid: 'Pat' for node in nodes if node.uuid.startswith('alias-')}
        return [make_node('Pat', 'Pat') if n.uuid in aliases else n for n in nodes], aliases, []

    async def search(*args, **kwargs):
        return SearchResults(edges=await h.graph.edges_by_uuids(['stored'], GROUP))

    graphiti._extract_and_dedupe_nodes_bulk = extract
    monkeypatch.setattr(
        graphiti_module, 'add_nodes_and_edges_bulk', h.graph.add_nodes_and_edges_bulk
    )
    monkeypatch.setattr(
        graphiti_module,
        'retrieve_previous_episodes_bulk',
        AsyncMock(side_effect=lambda driver, episodes, **kw: [(ep, []) for ep in episodes]),
    )
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_nodes', resolve_nodes)
    monkeypatch.setattr(
        graphiti_module,
        'extract_attributes_from_nodes',
        AsyncMock(side_effect=lambda clients, nodes, *a: nodes),
    )
    monkeypatch.setattr(edge_operations, 'search', search)
    monkeypatch.setattr(edge_operations, 'generate_prompt_response', decision)
    batch = [
        bulk_utils.RawEpisode(
            name=person if person.startswith('alias-') else city,
            content=f'Pat lives in {city}',
            reference_time=date,
            source=EpisodeType.text,
            source_description='test',
        )
        for person, city, date in facts
    ]
    return graphiti, h, await graphiti.add_episode_bulk(batch, group_id=GROUP)


@pytest.mark.parametrize('reverse', [False, True])
async def test_bulk_restatements_keep_both_sources_after_alias_resolution(monkeypatch, reverse):
    facts = [('alias-one', 'Rome', T1), ('alias-two', 'Rome', T2)]
    if reverse:
        facts.reverse()
    decision = AsyncMock(side_effect=AssertionError('Exact matches do not need a model'))
    _, h, result = await _ingest_residences(monkeypatch, facts, decision)

    saved = h.graph.edges['stored']
    assert saved.episodes == ['old', *(ep.uuid for ep in result.episodes)]
    assert saved.invalid_at is None
    assert saved.expired_at is None
    assert [edge.uuid for edge in result.edges] == ['stored']
    assert all(h.graph.episodes[ep.uuid].entity_edges == ['stored'] for ep in result.episodes)
    decision.assert_not_awaited()


@pytest.mark.parametrize('reverse', [False, True])
async def test_bulk_restatement_survives_invalidation_of_the_same_stored_edge(monkeypatch, reverse):
    facts = [('Pat', 'Rome', T0), ('Pat', 'Paris', T1), ('Pat', 'Lima', T2)]
    if reverse:
        facts.reverse()
    decision = AsyncMock(return_value={'duplicate_facts': [], 'contradicted_facts': [0]})
    graphiti, h, result = await _ingest_residences(monkeypatch, facts, decision)

    restatement = next(ep for ep in result.episodes if ep.name == 'Rome')
    saved = h.graph.edges['stored']
    assert saved.invalid_at == T1
    assert saved.episodes == ['old', restatement.uuid]
    assert saved.expired_at is not None
    assert saved.valid_at == T0
    assert h.graph.episodes[restatement.uuid].entity_edges == ['stored']
    assert sorted(edge.uuid for edge in result.edges) == ['Lima', 'Paris', 'stored']
    assert h.tracer.named('add_episode_bulk')[0].attributes['edge.count'] == 3

    # Removing the original source must leave the restatement in the graph.
    old = make_episode('old')
    old.entity_edges = ['stored']
    driver = await RelateDriver.open(':memory:')
    try:
        for name in ('Pat', 'Rome'):
            await driver.entity_node_ops.save(driver, make_node(name, name))
        await driver.episode_node_ops.save(driver, old)
        await driver.episode_node_ops.save(driver, restatement)
        await driver.entity_edge_ops.save(driver, saved)
        graphiti._resolve_request_scope = lambda group_id: (group_id, driver, h.clients)
        await graphiti.remove_episode('old', group_id=GROUP)
        [remaining] = await driver.entity_edge_ops.get_by_uuids(driver, ['stored'], group_id=GROUP)
        assert remaining.episodes == [restatement.uuid]
        assert remaining.valid_at == T0
        assert remaining.invalid_at == T1
    finally:
        await driver.close()
