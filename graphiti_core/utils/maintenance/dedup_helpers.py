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

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import blake2b
from itertools import accumulate
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from graphiti_core.nodes import EntityNode

from graphiti_core.utils.maintenance.entity_type_hierarchy import entity_type_depth

_NAME_ENTROPY_THRESHOLD = 1.5
_MIN_NAME_LENGTH = 6
_MIN_TOKEN_COUNT = 2
FUZZY_JACCARD_THRESHOLD = 0.9
_MINHASH_PERMUTATIONS = 32
_MINHASH_BAND_SIZE = 4
ENTITY_BASE_LABEL = 'Entity'


def normalize_string_exact(name: str) -> str:
    """Lowercase text and collapse whitespace so equal names map to the same key."""
    normalized = re.sub(r'[\s]+', ' ', name.lower())
    return normalized.strip()


def _is_fuzzy_token_char(ch: str) -> bool:
    if ch == "'":
        return True
    category = unicodedata.category(ch)
    return category[0] in ('L', 'N') or category in ('Mn', 'Mc')


def normalize_name_for_fuzzy(name: str) -> str:
    """Produce a fuzzier form that keeps Unicode alphanumerics, combining marks, and apostrophes for n-gram shingles."""
    normalized = unicodedata.normalize('NFC', normalize_string_exact(name))
    normalized = ''.join(ch if _is_fuzzy_token_char(ch) else ' ' for ch in normalized)
    return ' '.join(normalized.split())


def _name_entropy(normalized_name: str) -> float:
    """Approximate text specificity using Shannon entropy over characters.

    We strip spaces, count how often each character appears, and sum
    probability * -log2(probability). Short or repetitive names yield low
    entropy, which signals we should defer resolution to the LLM instead of
    trusting fuzzy similarity.
    """
    if not normalized_name:
        return 0.0

    counts: dict[str, int] = {}
    for char in normalized_name.replace(' ', ''):
        counts[char] = counts.get(char, 0) + 1

    total = sum(counts.values())
    if total == 0:
        return 0.0

    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)

    return entropy


def numeric_tokens(normalized_name: str) -> tuple[str, ...]:
    """The digit runs of a name, in order: identifiers, amendment and revision numbers."""
    return tuple(
        ''.join(str(unicodedata.decimal(ch)) for ch in run)
        for run in re.findall(r'\d+', normalized_name)
    )


def _compatible_grouping(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    """Allow digit separators to disappear, but not to move between digits."""
    left_breaks = set(accumulate(map(len, left)))
    right_breaks = set(accumulate(map(len, right)))
    # A shared boundary ends a field. Either side can group the next field.
    previous = 0
    for boundary in sorted(left_breaks | right_breaks):
        side = int(boundary in left_breaks) - int(boundary in right_breaks)
        if previous and side and previous != side:
            return False
        previous = side
    return True


def _compact_identifier(name: str) -> str:
    """Ignore whitespace and Unicode dashes but preserve version punctuation."""
    return ''.join(ch for ch in name if not ch.isspace() and unicodedata.category(ch) != 'Pd')


def _same_identifier(left: str, right: str) -> bool:
    left = unicodedata.normalize('NFC', left)
    right = unicodedata.normalize('NFC', right)
    a, b = _compact_identifier(left), _compact_identifier(right)
    if a.lower() == b.lower():
        return True
    # Allow an uppercase spelling (Straße / STRASSE) without folding Maße into Masse.
    if a.casefold() != b.casefold():
        return False
    words_a = re.findall(r'[^\W\d_]+', left)
    words_b = re.findall(r'[^\W\d_]+', right)
    return len(words_a) == len(words_b) and all(
        x.lower() == y.lower() or x.upper() == y or y.upper() == x
        for x, y in zip(words_a, words_b, strict=True)
    )


def numbers_conflict(name_a: str, name_b: str) -> bool:
    """The two names' numbers contradict each other: two records, not one entity.

    ``AD 2025-0124`` vs ``AD 2025-0125``. Not a conflict: a name with no number, the
    same digits grouped differently (``AD 2025-0124`` vs ``AD 20250124``), or one name's
    digit runs sitting, in order, inside the other's (``Boeing 737`` vs ``Boeing 737-800``,
    ``A-012`` vs ``A-012/2023``).
    """
    runs_a = numeric_tokens(normalize_name_for_fuzzy(name_a))
    runs_b = numeric_tokens(normalize_name_for_fuzzy(name_b))
    if not runs_a or not runs_b:
        return False
    # A model can recognize a year placed before or after a form number.
    if sorted(runs_a) == sorted(runs_b):
        return False
    if ''.join(runs_a) == ''.join(runs_b):
        return not _compatible_grouping(runs_a, runs_b)
    shorter, longer = sorted((runs_a, runs_b), key=len)
    width = len(shorter)
    contained = any(longer[i : i + width] == shorter for i in range(len(longer) - width + 1))
    return not contained


def has_high_entropy(normalized_name: str) -> bool:
    """Filter out very short or low-entropy names that are unreliable for fuzzy matching."""
    token_count = len(normalized_name.split())
    if len(normalized_name) < _MIN_NAME_LENGTH and token_count < _MIN_TOKEN_COUNT:
        return False

    return _name_entropy(normalized_name) >= _NAME_ENTROPY_THRESHOLD


def _shingles(normalized_name: str) -> set[str]:
    """Create 3-gram shingles from the normalized name for MinHash calculations."""
    cleaned = normalized_name.replace(' ', '')
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()

    return {cleaned[i : i + 3] for i in range(len(cleaned) - 2)}


def _hash_shingle(shingle: str, seed: int) -> int:
    """Generate a deterministic 64-bit hash for a shingle given the permutation seed."""
    digest = blake2b(f'{seed}:{shingle}'.encode(), digest_size=8)
    return int.from_bytes(digest.digest(), 'big')


def minhash_signature(shingles: Iterable[str]) -> tuple[int, ...]:
    """Compute the MinHash signature for the shingle set across predefined permutations."""
    if not shingles:
        return tuple()

    seeds = range(_MINHASH_PERMUTATIONS)
    signature: list[int] = []
    for seed in seeds:
        min_hash = min(_hash_shingle(shingle, seed) for shingle in shingles)
        signature.append(min_hash)

    return tuple(signature)


def lsh_bands(signature: Iterable[int]) -> list[tuple[int, ...]]:
    """Split the MinHash signature into fixed-size bands for locality-sensitive hashing."""
    signature_list = list(signature)
    if not signature_list:
        return []

    bands: list[tuple[int, ...]] = []
    for start in range(0, len(signature_list), _MINHASH_BAND_SIZE):
        band = tuple(signature_list[start : start + _MINHASH_BAND_SIZE])
        if len(band) == _MINHASH_BAND_SIZE:
            bands.append(band)
    return bands


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Return the Jaccard similarity between two shingle sets, handling empty edge cases."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    intersection = len(a.intersection(b))
    union = len(a.union(b))
    return intersection / union if union else 0.0


@lru_cache(maxsize=512)
def cached_shingles(name: str) -> set[str]:
    """Cache shingle sets per normalized name to avoid recomputation within a worker."""
    return _shingles(name)


@dataclass
class DedupCandidateIndexes:
    """Precomputed lookup structures that drive entity deduplication heuristics."""

    existing_nodes: list[EntityNode]
    nodes_by_uuid: dict[str, EntityNode]
    normalized_existing: defaultdict[str, list[EntityNode]]
    shingles_by_candidate: dict[str, set[str]]
    lsh_buckets: defaultdict[tuple[int, tuple[int, ...]], list[str]]


@dataclass
class DedupResolutionState:
    """Mutable resolution bookkeeping shared across deterministic and LLM passes."""

    resolved_nodes: list[EntityNode | None]
    uuid_map: dict[str, str]
    unresolved_indices: list[int]
    duplicate_pairs: list[tuple[EntityNode, EntityNode]] = field(default_factory=list)


def promote_resolved_node(
    extracted_node: EntityNode,
    resolved_node: EntityNode,
    entity_types: dict[str, type[BaseModel]] | None = None,
    *,
    merge_attributes: bool = True,
) -> EntityNode:
    """Merge useful extracted data into the canonical node and promote its type if needed."""
    if merge_attributes:
        _merge_non_empty_attributes(resolved_node, extracted_node)

    resolved_specific_labels = [label for label in resolved_node.labels if label != 'Entity']
    extracted_specific_labels = [label for label in extracted_node.labels if label != 'Entity']
    if not set(resolved_specific_labels) < set(extracted_specific_labels):
        return resolved_node
    if entity_types is not None:
        resolved_depth = max(
            (entity_type_depth(label, entity_types) for label in resolved_specific_labels),
            default=0,
        )
        extracted_depth = max(
            (entity_type_depth(label, entity_types) for label in extracted_specific_labels),
            default=0,
        )
        if extracted_depth < resolved_depth:
            return resolved_node
    elif len(extracted_specific_labels) <= len(resolved_specific_labels):
        return resolved_node

    promoted_labels: list[str] = []
    for label in ['Entity', *resolved_specific_labels, *extracted_specific_labels]:
        if label not in promoted_labels:
            promoted_labels.append(label)

    resolved_node.labels = promoted_labels
    return resolved_node


def _merge_non_empty_attributes(resolved_node: EntityNode, extracted_node: EntityNode) -> None:
    """Overlay extracted attributes without letting null/empty values erase existing data."""
    if not extracted_node.attributes:
        return

    merged = dict(resolved_node.attributes or {})
    for key, value in extracted_node.attributes.items():
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        merged[key] = value
    resolved_node.attributes = merged


def identity_type_for_node(
    node: EntityNode,
    identity_properties: dict[str, list[str]] | None,
    entity_types: dict[str, type[BaseModel]] | None = None,
) -> str | None:
    if not identity_properties:
        return None

    candidates = [
        label
        for label in node.labels
        if label != ENTITY_BASE_LABEL and label in identity_properties
    ]
    return max(
        reversed(candidates),
        key=lambda label: entity_type_depth(label, entity_types),
        default=None,
    )


def _normalize_identity_value(value: object) -> object | None:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip()
        return normalized if normalized else None
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        if isinstance(value, float) and math.isnan(value):
            return None
        return value
    return None


def identity_key_for_node(
    node: EntityNode,
    identity_properties: dict[str, list[str]] | None,
    entity_types: dict[str, type[BaseModel]] | None = None,
    identity_type: str | None = None,
) -> tuple[str, tuple[tuple[str, object], ...]] | None:
    identity_type = identity_type or identity_type_for_node(node, identity_properties, entity_types)
    if identity_type is None or identity_properties is None:
        return None
    if identity_type not in node.labels:
        return None

    property_names = identity_properties.get(identity_type) or []
    if not property_names:
        return None

    attributes = node.attributes or {}
    values: list[tuple[str, object]] = []
    for property_name in property_names:
        value = _normalize_identity_value(attributes.get(property_name))
        if value is None:
            return None
        values.append((property_name, value))

    return identity_type, tuple(values)


def _resolve_with_identity_properties(
    extracted_nodes: list[EntityNode],
    indexes: DedupCandidateIndexes,
    state: DedupResolutionState,
    identity_properties: dict[str, list[str]] | None,
    entity_types: dict[str, type[BaseModel]] | None = None,
) -> None:
    """Resolve nodes whose configured identity properties exactly match a candidate."""
    if not identity_properties:
        return

    for idx, node in enumerate(extracted_nodes):
        if state.resolved_nodes[idx] is not None:
            continue

        identity_key = identity_key_for_node(node, identity_properties, entity_types)
        if identity_key is None:
            continue

        matches = [
            candidate
            for candidate in indexes.existing_nodes
            if candidate.uuid != node.uuid
            and identity_key_for_node(candidate, identity_properties, entity_types) == identity_key
        ]
        if not matches:
            continue

        matches.sort(key=lambda candidate: (candidate.created_at, candidate.uuid))
        match = promote_resolved_node(node, matches[0], entity_types)
        state.resolved_nodes[idx] = match
        state.uuid_map[node.uuid] = match.uuid
        state.duplicate_pairs.append((node, match))


def build_candidate_indexes(existing_nodes: list[EntityNode]) -> DedupCandidateIndexes:
    """Precompute exact and fuzzy lookup structures once per dedupe run."""
    normalized_existing: defaultdict[str, list[EntityNode]] = defaultdict(list)
    nodes_by_uuid: dict[str, EntityNode] = {}
    shingles_by_candidate: dict[str, set[str]] = {}
    lsh_buckets: defaultdict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)

    for candidate in existing_nodes:
        normalized = normalize_string_exact(candidate.name)
        normalized_existing[normalized].append(candidate)
        nodes_by_uuid[candidate.uuid] = candidate

        shingles = cached_shingles(normalize_name_for_fuzzy(candidate.name))
        shingles_by_candidate[candidate.uuid] = shingles

        signature = minhash_signature(shingles)
        for band_index, band in enumerate(lsh_bands(signature)):
            lsh_buckets[(band_index, band)].append(candidate.uuid)

    return DedupCandidateIndexes(
        existing_nodes=existing_nodes,
        nodes_by_uuid=nodes_by_uuid,
        normalized_existing=normalized_existing,
        shingles_by_candidate=shingles_by_candidate,
        lsh_buckets=lsh_buckets,
    )


def _resolve_with_similarity(
    extracted_nodes: list[EntityNode],
    indexes: DedupCandidateIndexes,
    state: DedupResolutionState,
    entity_types: dict[str, type[BaseModel]] | None = None,
) -> None:
    """Attempt deterministic resolution using exact name hits and fuzzy MinHash comparisons.

    Exact normalized-name matching runs first for *all* names regardless of
    length or entropy.  The entropy gate only guards the fuzzy (MinHash/LSH)
    path where short or low-entropy names produce unreliable shingle sets.
    """
    for idx, node in enumerate(extracted_nodes):
        normalized_exact = normalize_string_exact(node.name)
        normalized_fuzzy = normalize_name_for_fuzzy(node.name)

        # --- exact-name matching (always attempted) ---
        existing_matches = indexes.normalized_existing.get(normalized_exact, [])
        if len(existing_matches) == 1:
            match = promote_resolved_node(node, existing_matches[0], entity_types)
            state.resolved_nodes[idx] = match
            state.uuid_map[node.uuid] = match.uuid
            if match.uuid != node.uuid:
                state.duplicate_pairs.append((node, match))
            continue
        if len(existing_matches) > 1:
            # Ambiguous: multiple candidates share the same normalized name.
            # Escalate to LLM so it can pick the best match.
            state.unresolved_indices.append(idx)
            continue

        # --- entropy gate (protects fuzzy matching only) ---
        if not has_high_entropy(normalized_fuzzy):
            state.unresolved_indices.append(idx)
            continue

        # --- fuzzy matching via MinHash/LSH ---
        shingles = cached_shingles(normalized_fuzzy)
        signature = minhash_signature(shingles)
        candidate_ids: set[str] = set()
        for band_index, band in enumerate(lsh_bands(signature)):
            candidate_ids.update(indexes.lsh_buckets.get((band_index, band), []))

        best_candidate: EntityNode | None = None
        best_score = 0.0
        for candidate_id in candidate_ids:
            candidate_shingles = indexes.shingles_by_candidate.get(candidate_id, set())
            score = jaccard_similarity(shingles, candidate_shingles)
            if score > best_score:
                best_score = score
                best_candidate = indexes.nodes_by_uuid.get(candidate_id)

        if best_candidate is not None and best_score >= FUZZY_JACCARD_THRESHOLD:
            # Allow an identifier split by hyphens or spaces, but preserve
            # decimal boundaries so 1.23 and 12.3 remain distinct versions.
            candidate_name = normalize_name_for_fuzzy(best_candidate.name)
            runs = numeric_tokens(normalized_fuzzy)
            candidate_runs = numeric_tokens(candidate_name)
            if runs != candidate_runs and (
                not _compatible_grouping(runs, candidate_runs)
                or not _same_identifier(node.name, best_candidate.name)
            ):
                state.unresolved_indices.append(idx)
                continue
            best_candidate = promote_resolved_node(node, best_candidate, entity_types)
            state.resolved_nodes[idx] = best_candidate
            state.uuid_map[node.uuid] = best_candidate.uuid
            if best_candidate.uuid != node.uuid:
                state.duplicate_pairs.append((node, best_candidate))
            continue

        state.unresolved_indices.append(idx)


__all__ = [
    'DedupCandidateIndexes',
    'DedupResolutionState',
    'normalize_string_exact',
    'normalize_name_for_fuzzy',
    'has_high_entropy',
    'minhash_signature',
    'lsh_bands',
    'jaccard_similarity',
    'numeric_tokens',
    'numbers_conflict',
    'cached_shingles',
    'FUZZY_JACCARD_THRESHOLD',
    'build_candidate_indexes',
    'promote_resolved_node',
    'identity_key_for_node',
    'identity_type_for_node',
    '_resolve_with_identity_properties',
    '_resolve_with_similarity',
]
