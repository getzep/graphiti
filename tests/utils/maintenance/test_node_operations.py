import logging
from collections import defaultdict
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, model_validator

from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode, get_entity_node_from_record
from graphiti_core.prompts import (
    ChatPrompt,
    SystemMessage,
    UserMessage,
    default_chat_prompt_library,
)
from graphiti_core.prompts.extract_nodes import ExtractedEntity
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupCandidateIndexes,
    DedupResolutionState,
    _hash_shingle,
    _name_entropy,
    _resolve_with_similarity,
    _shingles,
    build_candidate_indexes,
    cached_shingles,
    has_high_entropy,
    identity_type_for_node,
    jaccard_similarity,
    lsh_bands,
    minhash_signature,
    normalize_name_for_fuzzy,
    normalize_string_exact,
)
from graphiti_core.utils.maintenance.node_operations import (
    _collect_exact_name_candidate_nodes,
    _create_entity_nodes,
    _extract_entity_attributes,
    _extract_entity_summaries_batch,
    _resolve_with_llm,
    _semantic_candidate_search,
    collect_candidate_nodes,
    extract_attributes_from_nodes,
    resolve_extracted_nodes,
)
from tests.llm_runtime_helpers import make_clients_for, make_llm_runtime


def _make_clients():
    driver = MagicMock()
    driver.execute_query = AsyncMock(return_value=([], None, None))
    driver.entity_node_ops = MagicMock()
    driver.entity_node_ops.get_by_attribute_values = AsyncMock(return_value=[])
    driver.entity_node_ops.get_by_names = AsyncMock(return_value=[])
    embedder = MagicMock()
    cross_encoder = MagicMock()
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_generate = AsyncMock()
    llm_client.generate_response = llm_generate

    clients = GraphitiClients.model_construct(  # bypass validation to allow test doubles
        driver=driver,
        embedder=embedder,
        cross_encoder=cross_encoder,
        llm_runtime=make_llm_runtime(llm_client, library=default_chat_prompt_library),
    )

    return clients, llm_generate


_clients_for = partial(make_clients_for, library=default_chat_prompt_library)


def _make_episode(group_id: str = 'group'):
    return EpisodicNode(
        name='episode',
        group_id=group_id,
        source=EpisodeType.message,
        source_description='test',
        content='content',
        valid_at=utc_now(),
    )


def _semantic_candidates(candidate_groups: list[list[EntityNode]]):
    async def fake_search(*_, **__):
        return candidate_groups

    return fake_search


@pytest.mark.asyncio
async def test_semantic_candidate_search_skips_blank_names(monkeypatch):
    clients, _ = _make_clients()
    queries = []

    async def create_batch(input_data):
        queries.extend(input_data)
        return [[0.1, 0.2, 0.3] for _ in input_data]

    clients.embedder.create_batch = create_batch
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations.node_similarity_search',
        AsyncMock(return_value=[object()]),
    )
    nodes = [
        EntityNode(name='Alice', group_id='group', labels=['Entity']),
        EntityNode(name='', group_id='group', labels=['Entity']),
        EntityNode(name='Bob', group_id='group', labels=['Entity']),
    ]

    result = await _semantic_candidate_search(clients, nodes)

    assert len(result) == 3
    assert result[1] == []
    assert queries == ['Alice', 'Bob']


@pytest.mark.asyncio
async def test_semantic_candidate_search_raises_on_vector_count_mismatch():
    clients, _ = _make_clients()
    clients.embedder.create_batch = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    nodes = [
        EntityNode(name='Alice', group_id='group', labels=['Entity']),
        EntityNode(name='Bob', group_id='group', labels=['Entity']),
    ]

    with pytest.raises(ValueError, match='vectors'):
        await _semantic_candidate_search(clients, nodes)


@pytest.mark.asyncio
async def test_resolve_nodes_exact_match_skips_llm(monkeypatch):
    clients, llm_generate = _make_clients()

    candidate = EntityNode(name='Joe Michaels', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Joe Michaels', group_id='group', labels=['Entity'])
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == candidate.uuid
    assert uuid_map[extracted.uuid] == candidate.uuid
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_nodes_exact_match_promotes_generic_candidate_type(monkeypatch):
    clients, llm_generate = _make_clients()

    candidate = EntityNode(name='Audrey', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Audrey', group_id='group', labels=['Entity', 'Person'])
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == candidate.uuid
    assert set(resolved[0].labels) == {'Entity', 'Person'}
    assert set(candidate.labels) == {'Entity', 'Person'}
    assert uuid_map[extracted.uuid] == candidate.uuid
    llm_generate.assert_not_awaited()


def test_identity_type_for_node_uses_label_with_identity_properties():
    node = EntityNode(name='Acme', group_id='group', labels=['Entity', 'Party', 'Company'])
    identity_properties = {'Party': ['party_id'], 'Company': ['company_id']}

    assert identity_type_for_node(node, identity_properties) == 'Company'


def test_identity_type_for_node_uses_matching_label_when_other_labels_do_not_match():
    node = EntityNode(name='Acme', group_id='group', labels=['Entity', 'Party', 'Company'])

    assert identity_type_for_node(node, {'Party': ['party_id']}) == 'Party'


@pytest.mark.asyncio
async def test_resolve_nodes_identity_properties_match_before_llm(monkeypatch):
    clients, llm_generate = _make_clients()

    candidate = EntityNode(
        name='ACME',
        group_id='group',
        labels=['Entity', 'Company'],
        attributes={'domain': 'acme.example', 'size': 'enterprise'},
    )
    clients.driver.entity_node_ops.get_by_attribute_values = AsyncMock(return_value=[candidate])
    extracted = EntityNode(
        name='ACME Incorporated',
        group_id='group',
        labels=['Entity', 'Company'],
        attributes={'domain': 'acme.example', 'size': None, 'region': 'us-west'},
    )
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[]]),
    )

    resolved, uuid_map, duplicates = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
        identity_properties={'Company': ['domain']},
    )

    assert resolved[0].uuid == candidate.uuid
    assert resolved[0].attributes == {
        'domain': 'acme.example',
        'size': 'enterprise',
        'region': 'us-west',
    }
    assert uuid_map[extracted.uuid] == candidate.uuid
    assert duplicates == [(extracted, candidate)]
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_nodes_low_entropy_uses_llm(monkeypatch):
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'entity_resolutions': [
            {
                'id': 0,
                'name': 'Joe',
                'duplicate_candidate_id': -1,
            }
        ]
    }

    candidate = EntityNode(name='Joseph', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Joe', group_id='group', labels=['Entity'])
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == extracted.uuid
    assert uuid_map[extracted.uuid] == extracted.uuid
    llm_generate.assert_awaited()


@pytest.mark.asyncio
async def test_resolve_nodes_short_name_exact_match_skips_llm(monkeypatch):
    """Short names with a unique exact candidate match should resolve deterministically."""
    clients, llm_generate = _make_clients()

    candidate = EntityNode(name='Java', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Java', group_id='group', labels=['Entity'])
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == candidate.uuid
    assert uuid_map[extracted.uuid] == candidate.uuid
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_nodes_fuzzy_match(monkeypatch):
    clients, llm_generate = _make_clients()

    candidate = EntityNode(name='Joe-Michaels', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Joe Michaels', group_id='group', labels=['Entity'])
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == candidate.uuid
    assert uuid_map[extracted.uuid] == candidate.uuid
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_collect_candidate_nodes_prepends_exact_name_candidates(monkeypatch):
    clients, _ = _make_clients()

    exact_candidate = EntityNode(name='Alice', group_id='group', labels=['Entity'])
    semantic_candidate = EntityNode(name='Alice Smith', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Alice', group_id='group', labels=['Entity'])

    exact_lookup_mock = AsyncMock(return_value=[[exact_candidate]])
    semantic_search_mock = AsyncMock(return_value=[[semantic_candidate]])
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._collect_exact_name_candidate_nodes',
        exact_lookup_mock,
    )
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        semantic_search_mock,
    )

    result = await collect_candidate_nodes(
        clients,
        [extracted],
    )

    assert len(result) == 1
    assert [node.uuid for node in result[0]] == [exact_candidate.uuid, semantic_candidate.uuid]
    exact_lookup_mock.assert_awaited_once()
    semantic_search_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_collect_candidate_nodes_dedupes_and_merges_override(monkeypatch):
    clients, _ = _make_clients()

    candidate = EntityNode(name='Alice', group_id='group', labels=['Entity'])
    override_duplicate = EntityNode(
        uuid=candidate.uuid,
        name='Alice Alt',
        group_id='group',
        labels=['Entity'],
    )
    extracted = EntityNode(name='Alice', group_id='group', labels=['Entity'])

    semantic_search_mock = AsyncMock(return_value=[[candidate]])
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        semantic_search_mock,
    )

    result = await collect_candidate_nodes(
        clients,
        [extracted],
        existing_nodes_override=[override_duplicate],
    )

    assert len(result) == 1
    assert len(result[0]) == 1
    assert result[0][0].uuid == candidate.uuid
    semantic_search_mock.assert_awaited()


@pytest.mark.asyncio
async def test_collect_exact_name_candidate_nodes_scopes_by_group(monkeypatch):
    clients, _ = _make_clients()

    group_a_candidate = EntityNode(name='Alice', group_id='group-a', labels=['Entity'])
    group_b_candidate = EntityNode(name='Alice', group_id='group-b', labels=['Entity'])
    extracted_nodes = [
        EntityNode(name='Alice', group_id='group-a', labels=['Entity']),
        EntityNode(name='Alice', group_id='group-b', labels=['Entity']),
    ]

    get_by_names_mock = AsyncMock(return_value=[group_a_candidate, group_b_candidate])
    monkeypatch.setattr(clients.driver.entity_node_ops, 'get_by_names', get_by_names_mock)

    result = await _collect_exact_name_candidate_nodes(clients, extracted_nodes)

    assert result == [[group_a_candidate], [group_b_candidate]]
    get_by_names_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_resolve_nodes_exact_name_lookup_handles_semantic_miss(monkeypatch):
    clients, llm_generate = _make_clients()

    candidate = EntityNode(name='Audrey', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Audrey', group_id='group', labels=['Entity', 'Person'])

    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._collect_exact_name_candidate_nodes',
        AsyncMock(return_value=[[candidate]]),
    )
    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == candidate.uuid
    assert set(candidate.labels) == {'Entity', 'Person'}
    assert uuid_map[extracted.uuid] == candidate.uuid
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_nodes_semantic_miss_keeps_node_without_llm(monkeypatch):
    clients, llm_generate = _make_clients()
    extracted = EntityNode(name='Completely New Thing', group_id='group', labels=['Entity'])

    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[]]),
    )

    resolved, uuid_map, duplicates = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == extracted.uuid
    assert uuid_map[extracted.uuid] == extracted.uuid
    assert duplicates == []
    llm_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_nodes_multiple_exact_matches_use_llm(monkeypatch):
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'entity_resolutions': [
            {
                'id': 0,
                'name': 'Java',
                'duplicate_candidate_id': 0,
            }
        ]
    }
    candidate1 = EntityNode(name='Java', group_id='group', labels=['Entity'])
    candidate2 = EntityNode(name='Java', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Java', group_id='group', labels=['Entity'])

    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[candidate1, candidate2]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        [extracted],
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == candidate1.uuid
    assert uuid_map[extracted.uuid] == candidate1.uuid
    llm_generate.assert_awaited()


@pytest.mark.asyncio
async def test_resolve_nodes_batches_unresolved_nodes_into_one_llm_call(monkeypatch):
    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'entity_resolutions': [
            {
                'id': 0,
                'name': 'Joe',
                'duplicate_candidate_id': -1,
            },
            {
                'id': 1,
                'name': 'Java',
                'duplicate_candidate_id': 1,
            },
        ]
    }

    low_entropy_candidate = EntityNode(name='Joseph', group_id='group', labels=['Entity'])
    java_candidate_1 = EntityNode(name='Java', group_id='group', labels=['Entity'])
    java_candidate_2 = EntityNode(name='Java', group_id='group', labels=['Entity'])
    extracted_nodes = [
        EntityNode(name='Joe', group_id='group', labels=['Entity']),
        EntityNode(name='Java', group_id='group', labels=['Entity']),
    ]

    monkeypatch.setattr(
        'graphiti_core.utils.maintenance.node_operations._semantic_candidate_search',
        _semantic_candidates([[low_entropy_candidate], [java_candidate_1, java_candidate_2]]),
    )

    resolved, uuid_map, _ = await resolve_extracted_nodes(
        clients,
        extracted_nodes,
        episode=_make_episode(),
        previous_episodes=[],
    )

    assert resolved[0].uuid == extracted_nodes[0].uuid
    assert resolved[1].uuid == java_candidate_1.uuid
    assert uuid_map[extracted_nodes[0].uuid] == extracted_nodes[0].uuid
    assert uuid_map[extracted_nodes[1].uuid] == java_candidate_1.uuid
    assert llm_generate.await_count == 1


def test_build_candidate_indexes_populates_structures():
    candidate = EntityNode(name='Bob Dylan', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate])

    normalized_key = candidate.name.lower()
    assert indexes.normalized_existing[normalized_key][0].uuid == candidate.uuid
    assert indexes.nodes_by_uuid[candidate.uuid] is candidate
    assert candidate.uuid in indexes.shingles_by_candidate
    assert any(candidate.uuid in bucket for bucket in indexes.lsh_buckets.values())


def test_normalize_helpers():
    assert normalize_string_exact('  Alice   Smith ') == 'alice smith'
    assert normalize_name_for_fuzzy('Alice-Smith!') == 'alice smith'
    assert normalize_name_for_fuzzy('foo_bar') == 'foo bar'
    assert normalize_name_for_fuzzy("O'Connor's Café") == "o'connor's café"
    assert normalize_name_for_fuzzy('北京大学') == '北京大学'
    assert normalize_name_for_fuzzy('北京大学（海淀）') == '北京大学 海淀'
    assert normalize_name_for_fuzzy('Université de Montréal') == 'université de montréal'
    assert (
        normalize_name_for_fuzzy('Universite\u0301 de Montre\u0301al') == 'université de montréal'
    )
    assert normalize_name_for_fuzzy('कृष्ण') == 'कृष्ण'
    assert normalize_name_for_fuzzy('हिन्दी-भाषा!') == 'हिन्दी भाषा'


def test_resolve_with_similarity_fuzzy_matches_non_ascii_names():
    chinese_candidate = EntityNode(
        name='北京大学人工智能研究院', group_id='group', labels=['Entity']
    )
    chinese_extracted = EntityNode(
        name='北京大学-人工智能研究院', group_id='group', labels=['Entity']
    )
    french_candidate = EntityNode(
        name='Université de Montréal', group_id='group', labels=['Entity']
    )
    french_extracted = EntityNode(
        name='Universite\u0301 de Montre\u0301al!', group_id='group', labels=['Entity']
    )
    devanagari_candidate = EntityNode(name='कृष्ण कुमार', group_id='group', labels=['Entity'])
    devanagari_extracted = EntityNode(name='कृष्ण-कुमार!', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([chinese_candidate, french_candidate, devanagari_candidate])
    state = DedupResolutionState(
        resolved_nodes=[None, None, None], uuid_map={}, unresolved_indices=[]
    )

    _resolve_with_similarity(
        [chinese_extracted, french_extracted, devanagari_extracted], indexes, state
    )

    assert state.resolved_nodes[0] is not None
    assert state.resolved_nodes[0].uuid == chinese_candidate.uuid
    assert state.resolved_nodes[1] is not None
    assert state.resolved_nodes[1].uuid == french_candidate.uuid
    assert state.resolved_nodes[2] is not None
    assert state.resolved_nodes[2].uuid == devanagari_candidate.uuid
    assert state.unresolved_indices == []


def test_name_entropy_variants():
    assert _name_entropy('alice') > _name_entropy('aaaaa')
    assert _name_entropy('') == 0.0


def test_has_high_entropy_rules():
    assert has_high_entropy('meaningful name') is True
    assert has_high_entropy('aa') is False


def test_shingles_and_cache():
    raw = 'alice'
    shingle_set = _shingles(raw)
    assert shingle_set == {'ali', 'lic', 'ice'}
    assert cached_shingles(raw) == shingle_set
    assert cached_shingles(raw) is cached_shingles(raw)


def test_shingles_short_names():
    assert _shingles('') == set()
    assert _shingles('   ') == set()
    assert _shingles('a') == {'a'}
    assert _shingles('ai') == {'ai'}
    assert _shingles('a b') == {'ab'}
    assert _shingles('abc') == {'abc'}
    assert jaccard_similarity(_shingles('ai'), _shingles('go')) == 0.0
    assert jaccard_similarity(_shingles('ai'), _shingles('ai')) == 1.0
    assert len(minhash_signature(_shingles('ai'))) == 32

    ai_node = EntityNode(name='AI', group_id='group', labels=['Entity'])
    indexes = build_candidate_indexes([ai_node])
    assert indexes.shingles_by_candidate[ai_node.uuid] == {'ai'}
    assert len(indexes.lsh_buckets) > 0


def test_hash_minhash_and_lsh():
    shingles = {'abc', 'bcd', 'cde'}
    signature = minhash_signature(shingles)
    assert len(signature) == 32
    bands = lsh_bands(signature)
    assert all(len(band) == 4 for band in bands)
    hashed = {_hash_shingle(s, 0) for s in shingles}
    assert len(hashed) == len(shingles)


def test_jaccard_similarity_edges():
    a = {'a', 'b'}
    b = {'a', 'c'}
    assert jaccard_similarity(a, b) == pytest.approx(1 / 3)
    assert jaccard_similarity(set(), set()) == 1.0
    assert jaccard_similarity(a, set()) == 0.0


def test_resolve_with_similarity_exact_match_updates_state():
    candidate = EntityNode(name='Charlie Parker', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Charlie Parker', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_similarity([extracted], indexes, state)

    assert state.resolved_nodes[0].uuid == candidate.uuid
    assert state.uuid_map[extracted.uuid] == candidate.uuid
    assert state.unresolved_indices == []
    assert state.duplicate_pairs == [(extracted, candidate)]


def test_resolve_with_similarity_short_name_exact_match_resolves_deterministically():
    """Short names like 'Nate' should resolve via exact match without hitting the LLM."""
    candidate = EntityNode(name='Nate', group_id='group', labels=['Entity', 'Person'])
    extracted = EntityNode(name='Nate', group_id='group', labels=['Entity', 'Person'])

    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_similarity([extracted], indexes, state)

    assert state.resolved_nodes[0].uuid == candidate.uuid
    assert state.uuid_map[extracted.uuid] == candidate.uuid
    assert state.unresolved_indices == []
    assert state.duplicate_pairs == [(extracted, candidate)]


def test_resolve_with_similarity_short_name_no_candidate_defers_to_llm():
    """Short names with no exact match should still reach the LLM for resolution."""
    extracted = EntityNode(name='Nate', group_id='group', labels=['Entity', 'Person'])

    indexes = build_candidate_indexes([])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_similarity([extracted], indexes, state)

    assert state.resolved_nodes[0] is None
    assert state.uuid_map == {}
    assert state.unresolved_indices == [0]
    assert state.duplicate_pairs == []


def test_resolve_with_similarity_short_name_multiple_candidates_defers_to_llm():
    """Short names with multiple exact matches should escalate to LLM."""
    candidate1 = EntityNode(name='Java', group_id='group', labels=['Entity'])
    candidate2 = EntityNode(name='Java', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Java', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate1, candidate2])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_similarity([extracted], indexes, state)

    assert state.resolved_nodes[0] is None
    assert state.uuid_map == {}
    assert state.unresolved_indices == [0]
    assert state.duplicate_pairs == []


def test_resolve_with_similarity_low_entropy_defers_resolution():
    extracted = EntityNode(name='Bob', group_id='group', labels=['Entity'])
    indexes = DedupCandidateIndexes(
        existing_nodes=[],
        nodes_by_uuid={},
        normalized_existing=defaultdict(list),
        shingles_by_candidate={},
        lsh_buckets=defaultdict(list),
    )
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_similarity([extracted], indexes, state)

    assert state.resolved_nodes[0] is None
    assert state.unresolved_indices == [0]
    assert state.duplicate_pairs == []


def test_resolve_with_similarity_multiple_exact_matches_defers_to_llm():
    candidate1 = EntityNode(name='Johnny Appleseed', group_id='group', labels=['Entity'])
    candidate2 = EntityNode(name='Johnny Appleseed', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Johnny Appleseed', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate1, candidate2])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_similarity([extracted], indexes, state)

    assert state.resolved_nodes[0] is None
    assert state.unresolved_indices == [0]
    assert state.duplicate_pairs == []


@pytest.mark.asyncio
async def test_resolve_with_llm_candidate_attributes_cannot_overwrite_candidate_id(monkeypatch):
    """Ensure candidate.attributes with a 'candidate_id' key cannot corrupt the LLM context."""
    candidate = EntityNode(name='Dizzy Gillespie', group_id='group', labels=['Entity'])
    candidate.attributes = {'candidate_id': 999, 'genre': 'jazz'}

    extracted = EntityNode(name='Dizzy', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    captured_context = {}

    def fake_prompt_nodes(context):
        captured_context.update(context)
        return ChatPrompt(system=SystemMessage(content='s'), user=UserMessage(content='u'))

    monkeypatch.setattr(default_chat_prompt_library.dedupe_nodes, 'nodes', fake_prompt_nodes)

    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [
                {'id': 0, 'name': 'Dizzy Gillespie', 'duplicate_candidate_id': 0}
            ]
        }
    )

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients_for(llm_client),
    )

    # candidate_id must be the positional index (0), not the adversarial attribute (999)
    assert captured_context['existing_nodes'][0]['candidate_id'] == 0
    # non-colliding attributes should still be present
    assert captured_context['existing_nodes'][0]['genre'] == 'jazz'
    assert state.resolved_nodes[0].uuid == candidate.uuid


@pytest.mark.asyncio
async def test_resolve_with_llm_updates_unresolved(monkeypatch):
    extracted = EntityNode(name='Dizzy', group_id='group', labels=['Entity'])
    candidate = EntityNode(name='Dizzy Gillespie', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    captured_context = {}

    def fake_prompt_nodes(context):
        captured_context.update(context)
        return ChatPrompt(system=SystemMessage(content='s'), user=UserMessage(content='u'))

    monkeypatch.setattr(default_chat_prompt_library.dedupe_nodes, 'nodes', fake_prompt_nodes)

    async def fake_generate_response(*_, **__):
        return {
            'entity_resolutions': [
                {
                    'id': 0,
                    'name': 'Dizzy Gillespie',
                    'duplicate_candidate_id': 0,
                }
            ]
        }

    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(side_effect=fake_generate_response)

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients_for(llm_client),
    )

    assert state.resolved_nodes[0].uuid == candidate.uuid
    assert state.uuid_map[extracted.uuid] == candidate.uuid
    assert isinstance(captured_context['existing_nodes'], list)
    assert captured_context['existing_nodes'][0]['candidate_id'] == 0
    assert (
        captured_context['extracted_nodes'][0]['entity_type_description'] == 'Default Entity Type'
    )
    assert state.duplicate_pairs == [(extracted, candidate)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'client_max_tokens, expected_max_tokens',
    [(32768, 16384), (4096, 4096), (None, 16384)],
)
async def test_resolve_with_llm_caps_completion_budget(
    monkeypatch, client_max_tokens, expected_max_tokens
):
    extracted = EntityNode(name='Dizzy', group_id='group', labels=['Entity'])
    candidate = EntityNode(name='Dizzy Gillespie', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    monkeypatch.setattr(
        default_chat_prompt_library.dedupe_nodes,
        'nodes',
        lambda context: ChatPrompt(
            system=SystemMessage(content='s'), user=UserMessage(content='u')
        ),
    )

    llm_client = MagicMock()
    llm_client.max_tokens = client_max_tokens
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [
                {'id': 0, 'name': 'Dizzy Gillespie', 'duplicate_candidate_id': 0}
            ]
        }
    )

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients_for(llm_client),
    )

    assert llm_client.generate_response.await_args.kwargs['max_tokens'] == expected_max_tokens


@pytest.mark.asyncio
async def test_resolve_with_llm_promotes_generic_candidate_type(monkeypatch):
    extracted = EntityNode(name='Audrey', group_id='group', labels=['Entity', 'Person'])
    candidate = EntityNode(name='Audrey', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    monkeypatch.setattr(
        default_chat_prompt_library.dedupe_nodes,
        'nodes',
        lambda context: ChatPrompt(
            system=SystemMessage(content='s'), user=UserMessage(content='u')
        ),
    )

    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [
                {
                    'id': 0,
                    'name': 'Audrey',
                    'duplicate_candidate_id': 0,
                }
            ]
        }
    )

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients_for(llm_client),
    )

    assert state.resolved_nodes[0].uuid == candidate.uuid
    assert set(state.resolved_nodes[0].labels) == {'Entity', 'Person'}
    assert set(candidate.labels) == {'Entity', 'Person'}
    assert state.uuid_map[extracted.uuid] == candidate.uuid
    assert state.duplicate_pairs == [(extracted, candidate)]


@pytest.mark.asyncio
async def test_resolve_with_llm_ignores_out_of_range_relative_ids(monkeypatch, caplog):
    extracted = EntityNode(name='Dexter', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    monkeypatch.setattr(
        default_chat_prompt_library.dedupe_nodes,
        'nodes',
        lambda context: ChatPrompt(
            system=SystemMessage(content='s'), user=UserMessage(content='u')
        ),
    )

    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [
                {
                    'id': 5,
                    'name': 'Dexter',
                    'duplicate_candidate_id': -1,
                }
            ]
        }
    )

    with caplog.at_level(logging.WARNING):
        await _resolve_with_llm(
            [extracted],
            indexes,
            state,
            episode=_make_episode(),
            previous_episodes=[],
            entity_types=None,
            clients=_clients_for(llm_client),
        )

    assert state.resolved_nodes[0] is None
    assert 'Skipping invalid LLM dedupe id 5' in caplog.text


@pytest.mark.asyncio
async def test_resolve_with_llm_ignores_duplicate_relative_ids(monkeypatch):
    extracted = EntityNode(name='Dizzy', group_id='group', labels=['Entity'])
    candidate = EntityNode(name='Dizzy Gillespie', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    monkeypatch.setattr(
        default_chat_prompt_library.dedupe_nodes,
        'nodes',
        lambda context: ChatPrompt(
            system=SystemMessage(content='s'), user=UserMessage(content='u')
        ),
    )

    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [
                {
                    'id': 0,
                    'name': 'Dizzy Gillespie',
                    'duplicate_candidate_id': 0,
                },
                {
                    'id': 0,
                    'name': 'Dizzy',
                    'duplicate_candidate_id': -1,
                },
            ]
        }
    )

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients_for(llm_client),
    )

    assert state.resolved_nodes[0].uuid == candidate.uuid
    assert state.uuid_map[extracted.uuid] == candidate.uuid
    assert state.duplicate_pairs == [(extracted, candidate)]


@pytest.mark.asyncio
async def test_resolve_with_llm_invalid_candidate_id_defaults_to_extracted(monkeypatch):
    extracted = EntityNode(name='Dexter', group_id='group', labels=['Entity'])

    indexes = build_candidate_indexes([])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])

    monkeypatch.setattr(
        default_chat_prompt_library.dedupe_nodes,
        'nodes',
        lambda context: ChatPrompt(
            system=SystemMessage(content='s'), user=UserMessage(content='u')
        ),
    )

    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [
                {
                    'id': 0,
                    'name': 'Dexter',
                    'duplicate_candidate_id': 999,
                }
            ]
        }
    )

    await _resolve_with_llm(
        [extracted],
        indexes,
        state,
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients_for(llm_client),
    )

    assert state.resolved_nodes[0] == extracted
    assert state.uuid_map[extracted.uuid] == extracted.uuid
    assert state.duplicate_pairs == []


@pytest.mark.asyncio
async def test_batch_summaries_short_summary_no_llm():
    """Test that short summaries are kept as-is without LLM call (optimization)."""
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={'summaries': [{'name': 'Test Node', 'summary': 'Generated summary'}]}
    )

    node = EntityNode(name='Test Node', group_id='group', labels=['Entity'], summary='Old summary')
    episode = _make_episode()

    await _extract_entity_summaries_batch(
        _clients_for(llm_client),
        [node],
        episode=episode,
        previous_episodes=[],
        edges_by_node={},
    )

    # Short summary should be kept as-is without LLM call
    assert node.summary == 'Old summary'
    # LLM should NOT have been called (summary is short enough)
    llm_client.generate_response.assert_not_awaited()


@pytest.mark.asyncio
async def test_extract_attributes_from_nodes_keeps_initial_nulls_from_response():
    class Patient(BaseModel):
        first_name: str | None = None
        last_name: str | None = None
        favorite_color: str | None = None

    clients, llm_generate = _make_clients()
    llm_generate.return_value = {
        'first_name': 'John',
        'last_name': None,
        'favorite_color': None,
    }
    clients.embedder.create = AsyncMock(return_value=[0.1, 0.2, 0.3])
    clients.embedder.create_batch = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    node = EntityNode(
        name='John Smith',
        group_id='group',
        labels=['Entity', 'Patient'],
        attributes={'last_name': 'Smith'},
        summary='Existing summary',
    )

    results = await extract_attributes_from_nodes(
        clients,
        [node],
        episode=_make_episode(),
        previous_episodes=[],
        entity_types={'Patient': Patient},
    )

    assert results[0].attributes == {
        'first_name': 'John',
        'last_name': 'Smith',
        'favorite_color': None,
    }


@pytest.mark.asyncio
async def test_extract_entity_attributes_decodes_prior_nested_attributes():
    class Address(BaseModel):
        city: str

    class Contact(BaseModel):
        address: Address | None = None
        nickname: str | None = None

    clients, llm_generate = _make_clients()
    llm_generate.return_value = {'nickname': 'Rae'}
    node = EntityNode(
        name='Rae',
        group_id='group',
        labels=['Entity', 'Contact'],
        attributes={'address': '{"city": "X"}'},
    )

    attributes = await _extract_entity_attributes(
        node,
        _make_episode(),
        [],
        Contact,
        clients=clients,
        validate_shape=True,
    )

    assert attributes == {'address': {'city': 'X'}, 'nickname': 'Rae'}


@pytest.mark.asyncio
async def test_extract_entity_attributes_decodes_nested_attributes_with_before_validator():
    class Address(BaseModel):
        city: str

        @model_validator(mode='before')
        @classmethod
        def validate_city(cls, data: Any) -> Any:
            data.get('city')
            return data

    class Contact(BaseModel):
        address: Address | None = None
        nickname: str | None = None

    clients, llm_generate = _make_clients()
    llm_generate.return_value = {'nickname': 'Rae'}
    node = EntityNode(
        name='Rae',
        group_id='group',
        labels=['Entity', 'Contact'],
        attributes={'address': '{"city": "X"}'},
    )

    attributes = await _extract_entity_attributes(
        node,
        _make_episode(),
        [],
        Contact,
        clients=clients,
        validate_shape=True,
    )

    assert attributes == {'address': {'city': 'X'}, 'nickname': 'Rae'}


@pytest.mark.asyncio
async def test_batch_summaries_calls_llm_for_long_summary():
    """Test that LLM is called when summary exceeds character limit."""
    from graphiti_core.edges import EntityEdge
    from graphiti_core.utils.text_utils import MAX_SUMMARY_CHARS

    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={'summaries': [{'name': 'Test Node', 'summary': 'Condensed summary'}]}
    )

    node = EntityNode(name='Test Node', group_id='group', labels=['Entity'], summary='Short')
    episode = _make_episode()

    # Create edges with long facts that exceed the threshold
    long_fact = 'x' * (MAX_SUMMARY_CHARS * 2)
    edge = EntityEdge(
        uuid='edge1',
        group_id='group',
        source_node_uuid=node.uuid,
        target_node_uuid='other-uuid',
        name='test_edge',
        fact=long_fact,
        created_at=utc_now(),
    )

    edges_by_node = {node.uuid: [edge, edge]}  # Multiple long edges

    await _extract_entity_summaries_batch(
        _clients_for(llm_client),
        [node],
        episode=episode,
        previous_episodes=[],
        edges_by_node=edges_by_node,
    )

    # LLM should have been called to condense the long summary
    llm_client.generate_response.assert_awaited_once()
    assert node.summary == 'Condensed summary'


@pytest.mark.asyncio
async def test_extract_attributes_preserves_prior_attributes_when_entity_types_none():
    clients, _ = _make_clients()
    clients.llm_client.generate_response = AsyncMock(return_value={'summaries': []})
    clients.embedder.create = AsyncMock(return_value=[0.1, 0.2, 0.3])
    clients.embedder.create_batch = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    node = EntityNode(
        name='Alice',
        group_id='group',
        labels=['Entity', 'Person'],
        summary='Existing summary',
        attributes={'age': 30, 'city': 'New York'},
    )

    results = await extract_attributes_from_nodes(
        clients,
        [node],
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
    )

    assert results[0].attributes == {'age': 30, 'city': 'New York'}


@pytest.mark.asyncio
async def test_extract_attributes_preserves_prior_attributes_when_label_not_in_entity_types():
    class Organization(BaseModel):
        industry: str | None = None

    clients, _ = _make_clients()
    clients.llm_client.generate_response = AsyncMock(return_value={'summaries': []})
    clients.embedder.create = AsyncMock(return_value=[0.1, 0.2, 0.3])
    clients.embedder.create_batch = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    node = EntityNode(
        name='Alice',
        group_id='group',
        labels=['Entity', 'Person'],
        summary='Existing summary',
        attributes={'age': 30, 'city': 'New York'},
    )

    results = await extract_attributes_from_nodes(
        clients,
        [node],
        episode=_make_episode(),
        previous_episodes=[],
        entity_types={'Organization': Organization},
    )

    assert results[0].attributes == {'age': 30, 'city': 'New York'}


async def _llm_verdict(monkeypatch, existing_name: str, extracted_name: str):
    candidate = EntityNode(name=existing_name, group_id='group', labels=['Entity'])
    extracted = EntityNode(name=extracted_name, group_id='group', labels=['Entity'])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[0])
    monkeypatch.setattr(
        default_chat_prompt_library.dedupe_nodes,
        'nodes',
        lambda context: ChatPrompt(
            system=SystemMessage(content='s'), user=UserMessage(content='u')
        ),
    )
    llm_client = MagicMock()
    llm_client.max_tokens = 32768
    llm_client.generate_response = AsyncMock(
        return_value={
            'entity_resolutions': [{'id': 0, 'name': existing_name, 'duplicate_candidate_id': 0}]
        }
    )
    await _resolve_with_llm(
        [extracted],
        build_candidate_indexes([candidate]),
        state,
        episode=_make_episode(),
        previous_episodes=[],
        entity_types=None,
        clients=_clients_for(llm_client),
    )
    return candidate, extracted, state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('existing_name', 'extracted_name'),
    [('AD 2025-0125', 'AD 2025-0124'), ('SR-2023-008', 'SR-2023-004')],
)
async def test_resolve_with_llm_vetoes_merge_when_numbers_contradict(
    monkeypatch, existing_name, extracted_name, caplog
):
    _, extracted, state = await _llm_verdict(monkeypatch, existing_name, extracted_name)

    assert state.resolved_nodes[0].uuid == extracted.uuid
    assert state.duplicate_pairs == []
    assert existing_name not in caplog.text
    assert extracted_name not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('existing_name', 'extracted_name'),
    [('Boeing 737-800', 'Boeing 737'), ('Juan Perez (DNI 12345678)', 'Juan Perez')],
)
async def test_resolve_with_llm_keeps_merge_when_numbers_do_not_contradict(
    monkeypatch, existing_name, extracted_name
):
    candidate, _, state = await _llm_verdict(monkeypatch, existing_name, extracted_name)

    assert state.resolved_nodes[0].uuid == candidate.uuid


def test_create_entity_nodes_sorts_labels():
    extracted = ExtractedEntity(name='Paris', entity_type_id=0, episode_indices=[0])
    nodes, _ = _create_entity_nodes(
        [extracted],
        [{'entity_type_name': 'Place'}],
        None,
        [_make_episode()],
    )

    assert nodes[0].labels == ['Entity', 'Place']


def test_get_entity_node_from_record_sorts_labels():
    record = {
        'uuid': 'node-1',
        'name': 'Paris',
        'group_id': 'group',
        'summary': '',
        'created_at': '2024-01-01T00:00:00+00:00',
        'attributes': {},
        'labels': ['Place', 'Entity'],
        'name_embedding': None,
    }

    node = get_entity_node_from_record(record)

    assert node.labels == ['Entity', 'Place']
