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

# Entities whose names differ only in a number are usually different records:
# SR-2023-052 and SR-2023-053, AD 2025-0124 and AD 2025-0125. A shared prefix keeps
# their 3-gram Jaccard high, so the deterministic fuzzy path must not merge them,
# and the LLM's duplicate verdict is vetoed when the numbers contradict.

import pytest

from graphiti_core.nodes import EntityNode
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupResolutionState,
    _resolve_with_similarity,
    build_candidate_indexes,
    numbers_conflict,
)

_LONG_NAME = (
    'Safety Recommendation {} issued by the Comision de Investigacion de '
    'Accidentes e Incidentes de Aviacion Civil regarding runway excursion '
    'prevention at Madrid Barajas'
)


def _fuzzy(existing_name: str, extracted_name: str) -> DedupResolutionState:
    existing = EntityNode(name=existing_name, group_id='g', labels=['Entity'])
    extracted = EntityNode(name=extracted_name, group_id='g', labels=['Entity'])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])
    _resolve_with_similarity([extracted], build_candidate_indexes([existing]), state)
    return state


@pytest.mark.parametrize(
    ('existing_name', 'extracted_name'),
    [
        ('SafetyRecommendation SR-2023-052', 'SafetyRecommendation SR-2023-053'),
        ('ICAO Annex 13 Amendment 16', 'ICAO Annex 13 Amendment 17'),
        ('Service Bulletin SB-2024-001 Rev 1', 'Service Bulletin SB-2024-001 Rev 2'),
        ('Safety Directive SD-2024-0031', 'Safety Directive SD-2024-0032'),
        (_LONG_NAME.format('SR-2023-052'), _LONG_NAME.format('SR-2023-053')),
        (_LONG_NAME.format('Firmware 1.23'), _LONG_NAME.format('Firmware 12.3')),
        (_LONG_NAME.format('Pages 1–234'), _LONG_NAME.format('Pages 12–34')),
        (_LONG_NAME.format('Maße 12-34'), _LONG_NAME.format('Masse 1234')),
    ],
)
def test_fuzzy_path_defers_differently_numbered_names_to_llm(existing_name, extracted_name):
    state = _fuzzy(existing_name, extracted_name)

    assert state.resolved_nodes[0] is None, f'{extracted_name!r} was auto-merged'
    assert state.unresolved_indices == [0]


def test_fuzzy_path_still_merges_a_same_number_variant():
    name = _LONG_NAME.format('SR-2023-052')

    state = _fuzzy(name, name.replace('Investigacion', 'Investigation'))

    assert state.resolved_nodes[0] is not None
    assert state.unresolved_indices == []


@pytest.mark.parametrize(
    ('name_a', 'name_b', 'conflict'),
    [
        ('AD 2025-0125', 'AD 2025-0124', True),
        ('AD 2023-0154', 'AD 2024-0154', True),
        ('Calle Mayor 5', 'Calle Mayor 7', True),
        ('Pages 1–234', 'Pages 12–34', True),
        ('Pages 1–234 Rev 2', 'Pages 1234 Rev 2', False),
        ('Boeing 737-800', 'Boeing 737-700', True),
        # formatting only
        ('AD 2025-0124', 'AD 20250124', False),
        # one name's numbers inside the other's: granularity or an extra date
        ('Boeing 737-800', 'Boeing 737', False),
        ('B737', 'Boeing 737', False),
        ('Informe CIAIAC A-012/2023', 'A-012', False),
        # no number on one side
        ('Juan Perez (DNI 12345678)', 'Juan Perez', False),
        ('Acme Corp', 'Acme Corporation', False),
    ],
)
def test_numbers_conflict(name_a, name_b, conflict):
    assert numbers_conflict(name_a, name_b) is conflict
    assert numbers_conflict(name_b, name_a) is conflict


def test_unicode_decimal_identifiers():
    assert numbers_conflict('Form １２', 'Form １３')
    assert not numbers_conflict('Form １２', 'Form 12')
    assert _fuzzy(_LONG_NAME.format('１２'), _LONG_NAME.format('１３')).unresolved_indices == [0]


@pytest.mark.parametrize('separator', ['-', '‑', '–', ' '])
def test_reformatted_identifier_keeps_fuzzy_match(separator):
    assert _fuzzy(
        _LONG_NAME.format(f'AD 2025{separator}0124'), _LONG_NAME.format('AD 20250124')
    ).resolved_nodes[0]


def test_reordered_numbers_permit_model_match():
    assert not numbers_conflict('2024 Form 1040', 'Form 1040 (2024)')


def test_independent_identifier_fields():
    left = _LONG_NAME.format('AD 12-34 Rev 5678')
    right = _LONG_NAME.format('AD 1234 Rev 56-78')
    assert not numbers_conflict(left, right)
    assert _fuzzy(left, right).resolved_nodes[0]


def test_unicode_case_and_digit_grouping():
    assert _fuzzy(
        _LONG_NAME.format('Café Straße 2024‑0031'), _LONG_NAME.format('Cafe\u0301 STRASSE 20240031')
    ).resolved_nodes[0]
