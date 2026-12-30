from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import create_model

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.utils import bulk_utils
from graphiti_core.utils.bulk_utils import extract_nodes_and_edges_bulk
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance import (
    combined_extraction,
    edge_operations,
    entity_type_hierarchy,
)
from tests.llm_runtime_helpers import make_llm_runtime


def _make_episode(uuid_suffix: str, group_id: str = 'group') -> EpisodicNode:
    return EpisodicNode(
        name=f'episode-{uuid_suffix}',
        group_id=group_id,
        labels=[],
        source=EpisodeType.message,
        content='content',
        source_description='test',
        created_at=utc_now(),
        valid_at=utc_now(),
    )


def _make_clients() -> GraphitiClients:
    driver = MagicMock()
    embedder = MagicMock()
    cross_encoder = MagicMock()
    llm_client = MagicMock()

    return GraphitiClients.model_construct(  # bypass validation to allow test doubles
        driver=driver,
        embedder=embedder,
        cross_encoder=cross_encoder,
        llm_runtime=make_llm_runtime(llm_client),
    )


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_reuses_canonical_nodes(monkeypatch):
    clients = _make_clients()

    episode_one = _make_episode('1')
    episode_two = _make_episode('2')

    extracted_one = EntityNode(name='Alice Smith', group_id='group', labels=['Entity'])
    extracted_two = EntityNode(name='Alice Smith', group_id='group', labels=['Entity'])

    canonical = extracted_one

    async def fake_resolve(
        clients_arg,
        nodes_arg,
        episode_arg,
        previous_episodes_arg,
        entity_types_arg,
    ):
        if nodes_arg == [extracted_one]:
            return [canonical], {canonical.uuid: canonical.uuid}, []

        assert nodes_arg == [extracted_two]

        return [canonical], {extracted_two.uuid: canonical.uuid}, [(extracted_two, canonical)]

    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', fake_resolve)

    nodes_by_episode, compressed_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[extracted_one], [extracted_two]],
        [(episode_one, []), (episode_two, [])],
    )

    assert nodes_by_episode[episode_one.uuid] == [canonical]
    assert nodes_by_episode[episode_two.uuid] == [canonical]
    assert compressed_map.get(extracted_two.uuid) == canonical.uuid


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_merges_identity_matches_before_name_comparison(monkeypatch):
    clients = _make_clients()
    episode_one = _make_episode('identity-1')
    episode_two = _make_episode('identity-2')
    extracted_one = EntityNode(
        name='Alice Smith',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'shared@example.com'},
    )
    extracted_two = EntityNode(
        name='Bob Jones',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': ' shared@example.com ', 'title': 'engineer'},
    )

    async def fake_resolve(
        clients_arg,
        nodes_arg,
        episode_arg,
        previous_episodes_arg,
        entity_types_arg,
        **kwargs,
    ):
        assert kwargs['identity_properties'] == {'Person': ['email']}
        return nodes_arg, {node.uuid: node.uuid for node in nodes_arg}, []

    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', fake_resolve)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[extracted_one], [extracted_two]],
        [(episode_one, []), (episode_two, [])],
        identity_properties={'Person': ['email']},
    )

    assert nodes_by_episode[episode_one.uuid] == [extracted_one]
    assert nodes_by_episode[episode_two.uuid] == [extracted_one]
    assert uuid_map[extracted_two.uuid] == extracted_one.uuid
    assert extracted_one.attributes['email'] == 'shared@example.com'
    assert extracted_one.attributes['title'] == 'engineer'


@pytest.mark.asyncio
@pytest.mark.parametrize('match_by_identity', [False, True])
async def test_dedupe_nodes_bulk_promotes_labels_for_name_and_identity_matches(
    monkeypatch,
    match_by_identity,
):
    clients = _make_clients()
    person_type = create_model('Person')
    employee_type = create_model('Employee')
    setattr(employee_type, entity_type_hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Person')
    entity_types = {'Person': person_type, 'Employee': employee_type}
    identity = {'email': 'mira@example.com'} if match_by_identity else {}
    canonical = EntityNode(
        name='Mira Silva',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes=identity,
    )
    extracted = EntityNode(
        name='Mira Silva' if not match_by_identity else 'Mira S.',
        group_id='group',
        labels=['Entity', 'Person', 'Employee'],
        attributes=identity,
    )
    episode_one = _make_episode('promote-1')
    episode_two = _make_episode('promote-2')

    async def fake_resolve(
        clients_arg,
        nodes_arg,
        episode_arg,
        previous_episodes_arg,
        entity_types_arg,
        **kwargs,
    ):
        return nodes_arg, {node.uuid: node.uuid for node in nodes_arg}, []

    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', fake_resolve)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[canonical], [extracted]],
        [(episode_one, []), (episode_two, [])],
        entity_types=entity_types,
        identity_properties={'Person': ['email']} if match_by_identity else None,
    )

    assert nodes_by_episode[episode_one.uuid] == [canonical]
    assert nodes_by_episode[episode_two.uuid] == [canonical]
    assert uuid_map[extracted.uuid] == canonical.uuid
    assert canonical.labels == ['Entity', 'Person', 'Employee']


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_matches_parent_identity_after_subtype_promotion(monkeypatch):
    clients = _make_clients()
    person_type = create_model('Person')
    employee_type = create_model('Employee')
    setattr(employee_type, entity_type_hierarchy.PARENT_ENTITY_TYPE_ATTR, 'Person')
    entity_types = {'Person': person_type, 'Employee': employee_type}
    identity_properties = {'Person': ['email'], 'Employee': ['employee_id']}
    canonical = EntityNode(
        name='Alice Smith',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'alice@example.com'},
    )
    promoted_employee = EntityNode(
        name='Alice Smith',
        group_id='group',
        labels=['Entity', 'Person', 'Employee'],
        attributes={'email': 'alice@example.com', 'employee_id': 'employee-1'},
    )
    parent_mention = EntityNode(
        name='Unrelated alternate name',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'alice@example.com'},
    )
    episodes = [_make_episode(str(index)) for index in range(3)]

    async def fake_resolve(
        clients_arg,
        nodes_arg,
        episode_arg,
        previous_episodes_arg,
        entity_types_arg,
        **kwargs,
    ):
        return nodes_arg, {node.uuid: node.uuid for node in nodes_arg}, []

    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', fake_resolve)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[canonical], [promoted_employee], [parent_mention]],
        [(episode, []) for episode in episodes],
        entity_types=entity_types,
        identity_properties=identity_properties,
    )

    assert nodes_by_episode[episodes[0].uuid] == [canonical]
    assert nodes_by_episode[episodes[1].uuid] == [canonical]
    assert nodes_by_episode[episodes[2].uuid] == [canonical]
    assert uuid_map[promoted_employee.uuid] == canonical.uuid
    assert uuid_map[parent_mention.uuid] == canonical.uuid
    assert canonical.labels == ['Entity', 'Person', 'Employee']


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_removes_stale_identity_keys(monkeypatch):
    clients = _make_clients()
    episodes = [_make_episode(str(index)) for index in range(3)]
    canonical = EntityNode(
        name='Alice Smith',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'old@example.com'},
    )
    updated_mention = EntityNode(
        name='Alice Smith, engineer',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'new@example.com'},
    )
    old_identity_mention = EntityNode(
        name='Unrelated person',
        group_id='group',
        labels=['Entity', 'Person'],
        attributes={'email': 'old@example.com'},
    )

    async def fake_resolve(
        clients_arg,
        nodes_arg,
        episode_arg,
        previous_episodes_arg,
        entity_types_arg,
        **kwargs,
    ):
        return nodes_arg, {node.uuid: node.uuid for node in nodes_arg}, []

    def fake_resolve_with_similarity(nodes_arg, indexes, state, entity_types_arg=None):
        node = nodes_arg[0]
        if node is updated_mention:
            canonical.attributes['email'] = node.attributes['email']
            state.resolved_nodes[0] = canonical
            state.uuid_map[node.uuid] = canonical.uuid
            state.duplicate_pairs.append((node, canonical))

    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', fake_resolve)
    monkeypatch.setattr(bulk_utils, '_resolve_with_similarity', fake_resolve_with_similarity)

    nodes_by_episode, uuid_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[canonical], [updated_mention], [old_identity_mention]],
        [(episode, []) for episode in episodes],
        identity_properties={'Person': ['email']},
    )

    assert canonical.attributes['email'] == 'new@example.com'
    assert nodes_by_episode[episodes[0].uuid] == [canonical]
    assert nodes_by_episode[episodes[1].uuid] == [canonical]
    assert nodes_by_episode[episodes[2].uuid] == [old_identity_mention]
    assert uuid_map[old_identity_mention.uuid] == old_identity_mention.uuid


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_handles_empty_batch(monkeypatch):
    clients = _make_clients()

    resolve_mock = AsyncMock()
    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', resolve_mock)

    nodes_by_episode, compressed_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [],
        [],
    )

    assert nodes_by_episode == {}
    assert compressed_map == {}
    resolve_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_single_episode(monkeypatch):
    clients = _make_clients()

    episode = _make_episode('solo')
    extracted = EntityNode(name='Solo', group_id='group', labels=['Entity'])

    resolve_mock = AsyncMock(return_value=([extracted], {extracted.uuid: extracted.uuid}, []))
    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', resolve_mock)

    nodes_by_episode, compressed_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[extracted]],
        [(episode, [])],
    )

    assert nodes_by_episode == {episode.uuid: [extracted]}
    assert compressed_map == {extracted.uuid: extracted.uuid}
    resolve_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_uuid_map_respects_direction(monkeypatch):
    clients = _make_clients()

    episode_one = _make_episode('one')
    episode_two = _make_episode('two')

    extracted_one = EntityNode(uuid='b-uuid', name='Edge Case', group_id='group', labels=['Entity'])
    extracted_two = EntityNode(uuid='a-uuid', name='Edge Case', group_id='group', labels=['Entity'])

    canonical = extracted_one
    alias = extracted_two

    async def fake_resolve(
        clients_arg,
        nodes_arg,
        episode_arg,
        previous_episodes_arg,
        entity_types_arg,
    ):
        if nodes_arg == [extracted_one]:
            return [canonical], {canonical.uuid: canonical.uuid}, []
        assert nodes_arg == [extracted_two]
        return [canonical], {alias.uuid: canonical.uuid}, [(alias, canonical)]

    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', fake_resolve)

    nodes_by_episode, compressed_map = await bulk_utils.dedupe_nodes_bulk(
        clients,
        [[extracted_one], [extracted_two]],
        [(episode_one, []), (episode_two, [])],
    )

    assert nodes_by_episode[episode_one.uuid] == [canonical]
    assert nodes_by_episode[episode_two.uuid] == [canonical]
    assert compressed_map.get(alias.uuid) == canonical.uuid


@pytest.mark.asyncio
async def test_dedupe_nodes_bulk_missing_canonical_falls_back(monkeypatch, caplog):
    clients = _make_clients()

    episode = _make_episode('missing')
    extracted = EntityNode(name='Fallback', group_id='group', labels=['Entity'])

    resolve_mock = AsyncMock(return_value=([extracted], {extracted.uuid: 'missing-canonical'}, []))
    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', resolve_mock)

    with caplog.at_level('WARNING'):
        nodes_by_episode, compressed_map = await bulk_utils.dedupe_nodes_bulk(
            clients,
            [[extracted]],
            [(episode, [])],
        )

    assert nodes_by_episode[episode.uuid] == [extracted]
    assert compressed_map.get(extracted.uuid) == 'missing-canonical'
    assert any('Canonical node missing' in rec.message for rec in caplog.records)


def test_build_directed_uuid_map_empty():
    assert bulk_utils._build_directed_uuid_map([]) == {}


def test_build_directed_uuid_map_chain():
    mapping = bulk_utils._build_directed_uuid_map(
        [
            ('a', 'b'),
            ('b', 'c'),
        ]
    )

    assert mapping['a'] == 'c'
    assert mapping['b'] == 'c'
    assert mapping['c'] == 'c'


def test_build_directed_uuid_map_preserves_direction():
    mapping = bulk_utils._build_directed_uuid_map(
        [
            ('alias', 'canonical'),
        ]
    )

    assert mapping['alias'] == 'canonical'
    assert mapping['canonical'] == 'canonical'


def test_resolve_edge_pointers_updates_sources():
    created_at = utc_now()
    edge = EntityEdge(
        name='knows',
        fact='fact',
        group_id='group',
        source_node_uuid='alias',
        target_node_uuid='target',
        created_at=created_at,
    )

    surviving = bulk_utils.resolve_edge_pointers([edge], {'alias': 'canonical'})

    assert edge.source_node_uuid == 'canonical'
    assert edge.target_node_uuid == 'target'
    assert surviving == [edge]


def test_resolve_edge_pointers_drops_edges_collapsed_onto_one_node():
    """Dedup can map an endpoint onto the edge's other endpoint; that edge must go."""
    created_at = utc_now()
    collapsing = EntityEdge(
        name='pinned_at',
        fact='Postgres is pinned at Postgres 16.',
        group_id='group',
        source_node_uuid='postgres',
        target_node_uuid='postgres-16',
        created_at=created_at,
    )
    surviving_edge = EntityEdge(
        name='knows',
        fact='fact',
        group_id='group',
        source_node_uuid='alias',
        target_node_uuid='target',
        created_at=created_at,
    )

    surviving = bulk_utils.resolve_edge_pointers(
        [collapsing, surviving_edge], {'postgres-16': 'postgres', 'alias': 'canonical'}
    )

    assert surviving == [surviving_edge]


def test_resolve_edge_pointers_keeps_original_self_edges():
    """Extracted self-referencing edges stay after pointer resolution."""
    created_at = utc_now()
    self_edge = EntityEdge(
        name='feels_happy',
        fact='Alice feels happy',
        group_id='group',
        source_node_uuid='alice',
        target_node_uuid='alice',
        created_at=created_at,
    )
    remapped_self_edge = EntityEdge(
        name='jogs',
        fact='Alice goes jogging every morning',
        group_id='group',
        source_node_uuid='alice-alias',
        target_node_uuid='alice-alias',
        created_at=created_at,
    )

    surviving = bulk_utils.resolve_edge_pointers(
        [self_edge, remapped_self_edge], {'alice-alias': 'alice'}
    )

    assert surviving == [self_edge, remapped_self_edge]
    assert remapped_self_edge.source_node_uuid == 'alice'
    assert remapped_self_edge.target_node_uuid == 'alice'


@pytest.mark.asyncio
async def test_dedupe_edges_bulk_deduplicates_within_episode(monkeypatch):
    """Test that dedupe_edges_bulk correctly compares edges within the same episode.

    This test verifies the fix that removed the `if i == j: continue` check,
    which was preventing edges from the same episode from being compared against each other.
    """
    clients = _make_clients()

    # Track which edges are compared
    comparisons_made = []

    # Create mock embedder that sets embedding values
    async def mock_create_embeddings(embedder, edges):
        for edge in edges:
            edge.fact_embedding = [0.1, 0.2, 0.3]

    monkeypatch.setattr(bulk_utils, 'create_entity_edge_embeddings', mock_create_embeddings)

    # Mock decide_edge_against_candidates to track comparisons and mark duplicates
    from graphiti_core.utils.maintenance.edge_operations import EdgeDecision

    async def mock_decide_edge(
        extracted_edge,
        related_edges,
        existing_edges,
        *,
        clients,
    ):
        # Track that this edge was compared against the related_edges
        comparisons_made.append((extracted_edge.uuid, [r.uuid for r in related_edges]))

        # If there are related edges with same source/target/fact, mark as duplicate
        for related in related_edges:
            if (
                related.uuid != extracted_edge.uuid  # Can't be duplicate of self
                and related.source_node_uuid == extracted_edge.source_node_uuid
                and related.target_node_uuid == extracted_edge.target_node_uuid
                and related.fact.strip().lower() == extracted_edge.fact.strip().lower()
            ):
                return EdgeDecision(duplicates=[related])
        return EdgeDecision()

    monkeypatch.setattr(bulk_utils, 'decide_edge_against_candidates', mock_decide_edge)

    episode = _make_episode('1')
    source_uuid = 'source-uuid'
    target_uuid = 'target-uuid'

    # Create 3 identical edges within the same episode
    edge1 = EntityEdge(
        name='recommends',
        fact='assistant recommends yoga poses',
        group_id='group',
        source_node_uuid=source_uuid,
        target_node_uuid=target_uuid,
        created_at=utc_now(),
        episodes=[episode.uuid],
    )
    edge2 = EntityEdge(
        name='recommends',
        fact='assistant recommends yoga poses',
        group_id='group',
        source_node_uuid=source_uuid,
        target_node_uuid=target_uuid,
        created_at=utc_now(),
        episodes=[episode.uuid],
    )
    edge3 = EntityEdge(
        name='recommends',
        fact='assistant recommends yoga poses',
        group_id='group',
        source_node_uuid=source_uuid,
        target_node_uuid=target_uuid,
        created_at=utc_now(),
        episodes=[episode.uuid],
    )

    await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge1, edge2, edge3]],
        [(episode, [])],
        {},
    )

    # Verify that edges were compared against each other (within same episode)
    # Each edge should have been compared against all 3 edges (including itself, which gets filtered)
    assert len(comparisons_made) == 3
    for _, compared_against in comparisons_made:
        # Each edge should have access to all 3 edges as candidates
        assert len(compared_against) >= 2  # At least 2 others (self is filtered out)


@pytest.mark.asyncio
async def test_dedupe_edges_bulk_keeps_contradiction_across_candidate_lists(monkeypatch):
    first = _make_episode('1')
    second = _make_episode('2')
    old = EntityEdge(
        name='WORKS_FOR',
        fact='Alex works for Acme as an engineer.',
        group_id='group',
        source_node_uuid='alex',
        target_node_uuid='acme',
        created_at=first.created_at,
        valid_at=first.valid_at,
        episodes=[first.uuid],
    )
    new = EntityEdge(
        name='WORKS_FOR',
        fact='Alex works for Acme as a manager.',
        group_id='group',
        source_node_uuid='alex',
        target_node_uuid='acme',
        created_at=second.created_at,
        valid_at=second.valid_at,
        episodes=[second.uuid],
    )

    async def respond(clients, prompt, context, **kwargs):
        if context['new_edge'] == new.fact:
            # The old edge appears at index 0 for duplicates and 1 for invalidation.
            return {'duplicate_facts': [0], 'contradicted_facts': [1]}
        return {'duplicate_facts': [], 'contradicted_facts': []}

    monkeypatch.setattr(bulk_utils, 'create_entity_edge_embeddings', AsyncMock())
    monkeypatch.setattr(edge_operations, 'generate_prompt_response', respond)
    result = await bulk_utils.dedupe_edges_bulk(
        _make_clients(), [[old], [new]], [(first, []), (second, [])], {}
    )

    assert result[first.uuid][0].uuid == old.uuid
    assert result[second.uuid][0].uuid == new.uuid
    assert old.episodes == [first.uuid]
    assert new.episodes == [second.uuid]


@pytest.mark.asyncio
async def test_dedupe_edges_bulk_merges_episode_provenance_for_duplicates(monkeypatch):
    clients = _make_clients()
    episode_one = _make_episode('1')
    episode_two = _make_episode('2')

    async def mock_create_embeddings(embedder, edges):
        for edge in edges:
            edge.fact_embedding = [0.1, 0.2, 0.3]

    from graphiti_core.utils.maintenance.edge_operations import EdgeDecision

    async def mock_decide_edge(
        extracted_edge,
        related_edges,
        existing_edges,
        *,
        clients,
    ):
        duplicates = [
            related
            for related in related_edges
            if related.uuid != extracted_edge.uuid and related.fact == extracted_edge.fact
        ]
        return EdgeDecision(duplicates=duplicates)

    monkeypatch.setattr(bulk_utils, 'create_entity_edge_embeddings', mock_create_embeddings)
    monkeypatch.setattr(bulk_utils, 'decide_edge_against_candidates', mock_decide_edge)

    edge_one = EntityEdge(
        uuid='edge-a',
        name='recommends',
        fact='Assistant recommends yoga',
        group_id='group',
        source_node_uuid='assistant',
        target_node_uuid='yoga',
        created_at=utc_now(),
        episodes=[episode_one.uuid],
    )
    edge_two = EntityEdge(
        uuid='edge-b',
        name='recommends',
        fact='Assistant recommends yoga',
        group_id='group',
        source_node_uuid='assistant',
        target_node_uuid='yoga',
        created_at=utc_now(),
        episodes=[episode_two.uuid],
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge_one], [edge_two]],
        [(episode_one, []), (episode_two, [])],
        {},
    )

    canonical_edge_one = edges_by_episode[episode_one.uuid][0]
    canonical_edge_two = edges_by_episode[episode_two.uuid][0]
    assert canonical_edge_one is canonical_edge_two
    assert canonical_edge_one.uuid == 'edge-a'
    assert canonical_edge_one.episodes == [episode_one.uuid, episode_two.uuid]


@pytest.mark.asyncio
async def test_extract_nodes_and_edges_bulk_passes_custom_instructions_to_combined_extractor(
    monkeypatch,
):
    """Test that custom_extraction_instructions is passed to combined extraction."""
    clients = _make_clients()
    episode = _make_episode('1')

    extract_combined_calls = []

    async def mock_extract_combined(
        clients,
        episode,
        previous_episodes,
        *,
        entity_types=None,
        excluded_entity_types=None,
        edge_type_map=None,
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        extract_combined_calls.append(
            {
                'entity_types': entity_types,
                'excluded_entity_types': excluded_entity_types,
                'edge_type_map': edge_type_map,
                'edge_types': edge_types,
                'strict_edge_types': strict_edge_types,
                'custom_extraction_instructions': custom_extraction_instructions,
            }
        )
        return [], [], {}

    monkeypatch.setattr(combined_extraction, 'extract_nodes_and_edges', mock_extract_combined)

    custom_instructions = 'Focus on extracting person entities and their relationships.'

    await extract_nodes_and_edges_bulk(
        clients,
        [(episode, [])],
        edge_type_map={},
        custom_extraction_instructions=custom_instructions,
        use_combined_extraction=True,
    )

    assert len(extract_combined_calls) == 1
    assert extract_combined_calls[0]['custom_extraction_instructions'] == custom_instructions


@pytest.mark.asyncio
async def test_extract_nodes_and_edges_bulk_passes_edge_ontology_to_combined_extractor(
    monkeypatch,
):
    """Test that edge ontology args are passed to combined extraction."""
    clients = _make_clients()
    episode = _make_episode('1')

    extract_combined_calls = []

    async def mock_extract_combined(
        clients,
        episode,
        previous_episodes,
        *,
        entity_types=None,
        excluded_entity_types=None,
        edge_type_map=None,
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        extract_combined_calls.append(
            {
                'edge_type_map': edge_type_map,
                'edge_types': edge_types,
                'strict_edge_types': strict_edge_types,
                'custom_extraction_instructions': custom_extraction_instructions,
            }
        )
        return [], [], {}

    monkeypatch.setattr(combined_extraction, 'extract_nodes_and_edges', mock_extract_combined)

    custom_instructions = 'Extract only professional relationships between people.'
    edge_type_map = {('Entity', 'Entity'): ['knows']}
    edge_types = {'knows': EntityNode}

    await extract_nodes_and_edges_bulk(
        clients,
        [(episode, [])],
        edge_type_map=edge_type_map,
        edge_types=edge_types,
        strict_edge_types=True,
        custom_extraction_instructions=custom_instructions,
        use_combined_extraction=True,
    )

    assert len(extract_combined_calls) == 1
    assert extract_combined_calls[0]['custom_extraction_instructions'] == custom_instructions
    assert extract_combined_calls[0]['edge_type_map'] == edge_type_map
    assert extract_combined_calls[0]['edge_types'] == edge_types
    assert extract_combined_calls[0]['strict_edge_types'] is True


@pytest.mark.asyncio
async def test_extract_nodes_and_edges_bulk_passes_custom_instructions_to_extract_nodes(
    monkeypatch,
):
    clients = _make_clients()
    episode = _make_episode('1')
    extract_nodes_calls = []

    async def mock_extract_nodes(
        clients,
        episode,
        previous_episodes,
        entity_types=None,
        excluded_entity_types=None,
        custom_extraction_instructions=None,
    ):
        extract_nodes_calls.append(custom_extraction_instructions)
        return [], {}

    async def mock_extract_edges(
        clients,
        episode,
        nodes,
        previous_episodes,
        edge_type_map,
        group_id='',
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        return [], []

    monkeypatch.setattr(bulk_utils, 'extract_nodes', mock_extract_nodes)
    monkeypatch.setattr(bulk_utils, 'extract_edges', mock_extract_edges)

    custom_instructions = 'Focus on extracting person entities and their relationships.'
    await extract_nodes_and_edges_bulk(
        clients,
        [(episode, [])],
        edge_type_map={},
        custom_extraction_instructions=custom_instructions,
        use_combined_extraction=False,
    )

    assert extract_nodes_calls == [custom_instructions]


@pytest.mark.asyncio
async def test_extract_nodes_and_edges_bulk_passes_custom_instructions_to_extract_edges(
    monkeypatch,
):
    clients = _make_clients()
    episode = _make_episode('1')
    extracted_node = EntityNode(name='Test', group_id='group', labels=['Entity'])
    extract_edges_calls = []

    async def mock_extract_nodes(
        clients,
        episode,
        previous_episodes,
        entity_types=None,
        excluded_entity_types=None,
        custom_extraction_instructions=None,
    ):
        return [extracted_node], {}

    async def mock_extract_edges(
        clients,
        episode,
        nodes,
        previous_episodes,
        edge_type_map,
        group_id='',
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        extract_edges_calls.append(
            (nodes, edge_type_map, edge_types, custom_extraction_instructions)
        )
        return [], []

    monkeypatch.setattr(bulk_utils, 'extract_nodes', mock_extract_nodes)
    monkeypatch.setattr(bulk_utils, 'extract_edges', mock_extract_edges)

    custom_instructions = 'Extract only professional relationships between people.'
    edge_type_map = {('Entity', 'Entity'): ['knows']}
    edge_types = {'knows': EntityNode}
    await extract_nodes_and_edges_bulk(
        clients,
        [(episode, [])],
        edge_type_map=edge_type_map,
        edge_types=edge_types,
        custom_extraction_instructions=custom_instructions,
        use_combined_extraction=False,
    )

    assert extract_edges_calls == [
        ([extracted_node], edge_type_map, edge_types, custom_instructions)
    ]


@pytest.mark.asyncio
async def test_extract_nodes_and_edges_bulk_defaults_to_combined_extraction(monkeypatch):
    clients = _make_clients()
    episode = _make_episode('1')

    extract_combined_calls = []

    async def mock_extract_combined(
        clients,
        episode,
        previous_episodes,
        *,
        entity_types=None,
        excluded_entity_types=None,
        edge_type_map=None,
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        extract_combined_calls.append(
            {'custom_extraction_instructions': custom_extraction_instructions}
        )
        return [], [], {}

    monkeypatch.setattr(combined_extraction, 'extract_nodes_and_edges', mock_extract_combined)

    await extract_nodes_and_edges_bulk(
        clients,
        [(episode, [])],
        edge_type_map={},
    )

    assert len(extract_combined_calls) == 1
    assert extract_combined_calls[0]['custom_extraction_instructions'] is None


@pytest.mark.asyncio
async def test_extract_nodes_and_edges_bulk_custom_instructions_multiple_episodes(monkeypatch):
    """Test that custom_extraction_instructions is passed for all episodes in bulk."""
    clients = _make_clients()
    episode1 = _make_episode('1')
    episode2 = _make_episode('2')
    episode3 = _make_episode('3')

    extract_combined_calls = []

    async def mock_extract_combined(
        clients,
        episode,
        previous_episodes,
        *,
        entity_types=None,
        excluded_entity_types=None,
        edge_type_map=None,
        edge_types=None,
        strict_edge_types=False,
        custom_extraction_instructions=None,
    ):
        extract_combined_calls.append(
            {
                'episode_name': episode.name,
                'custom_extraction_instructions': custom_extraction_instructions,
            }
        )
        return [], [], {}

    monkeypatch.setattr(combined_extraction, 'extract_nodes_and_edges', mock_extract_combined)

    custom_instructions = 'Extract entities related to financial transactions.'

    await extract_nodes_and_edges_bulk(
        clients,
        [(episode1, []), (episode2, []), (episode3, [])],
        edge_type_map={},
        custom_extraction_instructions=custom_instructions,
        use_combined_extraction=True,
    )

    assert len(extract_combined_calls) == 3

    for call in extract_combined_calls:
        assert call['custom_extraction_instructions'] == custom_instructions


@pytest.mark.asyncio
async def test_dedupe_edges_bulk_skips_llm_when_no_candidates(monkeypatch):
    """Edges with no in-batch candidates should not trigger any LLM calls."""
    clients = _make_clients()
    episode = _make_episode('1')

    async def mock_create_embeddings(embedder, edges):
        for edge in edges:
            edge.fact_embedding = [0.1, 0.2, 0.3]

    monkeypatch.setattr(bulk_utils, 'create_entity_edge_embeddings', mock_create_embeddings)

    edge_model = create_model('Recommends', reason=(str, ...))
    llm_calls = []

    async def fail_llm(*args, **kwargs):
        llm_calls.append((args, kwargs))
        raise AssertionError('LLM should not be called when there are no candidates')

    from graphiti_core.utils.maintenance import edge_operations

    monkeypatch.setattr(edge_operations, 'generate_prompt_response', fail_llm)

    edge1 = EntityEdge(
        name='Recommends',
        fact='Alice recommends yoga',
        group_id='group',
        source_node_uuid='n1',
        target_node_uuid='n2',
        created_at=utc_now(),
        episodes=[episode.uuid],
    )
    edge2 = EntityEdge(
        name='Recommends',
        fact='Bob recommends running',
        group_id='group',
        source_node_uuid='n3',
        target_node_uuid='n4',
        created_at=utc_now(),
        episodes=[episode.uuid],
    )

    result = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge1, edge2]],
        [(episode, [])],
        {'Recommends': edge_model},
    )

    assert len(result[episode.uuid]) == 2
    assert llm_calls == []


@pytest.mark.asyncio
async def test_dedupe_edges_bulk_skips_enrichment_when_candidates_exist(monkeypatch):
    """In-batch edge dedup should not extract attributes or timestamps (done later in resolve_extracted_edges)."""
    clients = _make_clients()
    episode1 = _make_episode('1')
    episode2 = _make_episode('2')

    async def mock_create_embeddings(embedder, edges):
        for edge in edges:
            edge.fact_embedding = [0.1, 0.2, 0.3]

    monkeypatch.setattr(bulk_utils, 'create_entity_edge_embeddings', mock_create_embeddings)

    from graphiti_core.utils.maintenance import edge_operations

    enrichment_calls = []

    async def fail_extract_attributes(*args, **kwargs):
        enrichment_calls.append('attributes')
        raise AssertionError('_extract_edge_attributes should not be called in dedupe_edges_bulk')

    async def fail_extract_timestamps(*args, **kwargs):
        enrichment_calls.append('timestamps')
        raise AssertionError('_extract_edge_timestamps should not be called in dedupe_edges_bulk')

    monkeypatch.setattr(edge_operations, '_extract_edge_attributes', fail_extract_attributes)
    monkeypatch.setattr(edge_operations, '_extract_edge_timestamps', fail_extract_timestamps)
    monkeypatch.setattr(
        edge_operations,
        'generate_prompt_response',
        AsyncMock(return_value={'duplicate_facts': [], 'contradicted_facts': []}),
    )

    edge_model = create_model('Recommends', reason=(str, ...))
    edge1 = EntityEdge(
        name='Recommends',
        fact='Alice recommends yoga poses',
        group_id='group',
        source_node_uuid='n1',
        target_node_uuid='n2',
        created_at=utc_now(),
        episodes=[episode1.uuid],
    )
    edge2 = EntityEdge(
        name='Recommends',
        fact='Alice suggests yoga exercises',
        group_id='group',
        source_node_uuid='n1',
        target_node_uuid='n2',
        created_at=utc_now(),
        episodes=[episode2.uuid],
    )

    await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge1], [edge2]],
        [(episode1, []), (episode2, [])],
        {'Recommends': edge_model},
    )

    assert enrichment_calls == []


@pytest.mark.asyncio
async def test_dedupe_edges_bulk_collapses_exact_match_without_llm(monkeypatch):
    """Exact-match edges in a batch should collapse to one canonical edge with 0 LLM calls."""
    clients = _make_clients()
    episode1 = _make_episode('1')
    episode2 = _make_episode('2')

    async def mock_create_embeddings(embedder, edges):
        for edge in edges:
            edge.fact_embedding = [0.1, 0.2, 0.3]

    monkeypatch.setattr(bulk_utils, 'create_entity_edge_embeddings', mock_create_embeddings)

    from graphiti_core.utils.maintenance import edge_operations

    monkeypatch.setattr(
        edge_operations,
        'generate_prompt_response',
        AsyncMock(side_effect=AssertionError('LLM should not be called for exact match')),
    )

    edge1 = EntityEdge(
        uuid='edge-1',
        name='Recommends',
        fact='Alice recommends yoga',
        group_id='group',
        source_node_uuid='n1',
        target_node_uuid='n2',
        created_at=utc_now(),
        episodes=[episode1.uuid],
    )
    edge2 = EntityEdge(
        uuid='edge-2',
        name='Recommends',
        fact='Alice recommends yoga',
        group_id='group',
        source_node_uuid='n1',
        target_node_uuid='n2',
        created_at=utc_now(),
        episodes=[episode2.uuid],
    )

    edges_by_episode = await bulk_utils.dedupe_edges_bulk(
        clients,
        [[edge1], [edge2]],
        [(episode1, []), (episode2, [])],
        {},
    )

    assert edges_by_episode[episode1.uuid][0] is edges_by_episode[episode2.uuid][0]
    assert set(edges_by_episode[episode1.uuid][0].episodes) == {episode1.uuid, episode2.uuid}


@pytest.mark.asyncio
async def test_analyze_bulk_does_not_resolve_nodes_twice(monkeypatch):
    """_resolve_nodes_and_edges_bulk should not re-run resolve_extracted_nodes after dedupe_nodes_bulk."""
    from graphiti_core import graphiti as graphiti_module
    from graphiti_core.graphiti import Graphiti
    from graphiti_core.ingestion import phases
    from tests.ingestion.ingestion_fixtures import GROUP, Harness, X
    from tests.ingestion.test_analyze_bulk import admit_bulk_unit

    h = Harness(monkeypatch)
    h.graphiti._extract_and_dedupe_nodes_bulk = Graphiti._extract_and_dedupe_nodes_bulk.__get__(
        h.graphiti
    )
    h.graphiti._resolve_nodes_and_edges_bulk = Graphiti._resolve_nodes_and_edges_bulk.__get__(
        h.graphiti
    )

    extracted = [
        [EntityNode(uuid='x1', name='Acme', group_id=GROUP, labels=['Entity'])],
        [EntityNode(uuid='x2', name='Beta', group_id=GROUP, labels=['Entity'])],
    ]
    monkeypatch.setattr(
        graphiti_module,
        'extract_nodes_and_edges_bulk',
        AsyncMock(return_value=(extracted, [[], []])),
    )

    resolve_calls = []

    async def spy_resolve_extracted_nodes(*args, **kwargs):
        resolve_calls.append(args[1])
        nodes = args[1]
        return nodes, {n.uuid: n.uuid for n in nodes}, []

    monkeypatch.setattr(bulk_utils, 'resolve_extracted_nodes', spy_resolve_extracted_nodes)
    monkeypatch.setattr(graphiti_module, 'resolve_extracted_nodes', spy_resolve_extracted_nodes)
    monkeypatch.setattr(phases, 'dedupe_edges_bulk', AsyncMock(return_value={'ep1': [], 'ep2': []}))
    monkeypatch.setattr(
        graphiti_module, 'resolve_extracted_edges', AsyncMock(return_value=([], [], []))
    )
    h.clients.embedder.create = AsyncMock(return_value=X)
    unit = await admit_bulk_unit(h, ['ep1', 'ep2'])

    await phases.analyze_bulk(h.graphiti, h.store, unit)

    # Should be 2 calls (1 per episode in dedupe_nodes_bulk), NOT 4 calls.
    assert len(resolve_calls) == 2
