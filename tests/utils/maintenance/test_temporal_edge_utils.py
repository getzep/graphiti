from datetime import UTC, datetime

import pytest

from graphiti_core.utils.maintenance.temporal_edge_utils import normalize_future_temporal_bounds


def _dt(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


@pytest.mark.parametrize(
    ('fact', 'valid_at', 'invalid_at'),
    [
        (
            'Emma will relocate to Tokyo on December 25, 2022',
            _dt(2022, 12, 25),
            None,
        ),
        (
            'David will launch the TechNova mobile app on September 1, 2026',
            _dt(2026, 9, 1),
            None,
        ),
        (
            'The team will ship version 2.0 by the end of Q3 2025',
            _dt(2025, 9, 30),
            None,
        ),
        (
            'Maria will pay back the loan by March 2026',
            None,
            None,
        ),
    ],
)
def test_future_assertions_are_valid_at_reference_time(
    fact: str,
    valid_at: datetime | None,
    invalid_at: datetime | None,
):
    reference_time = _dt(2020, 1, 1)

    normalized_valid_at, normalized_invalid_at = normalize_future_temporal_bounds(
        fact,
        reference_time,
        valid_at,
        invalid_at,
    )

    assert normalized_valid_at == reference_time
    assert normalized_invalid_at == invalid_at


def test_future_soft_deadline_is_not_invalid_at():
    reference_time = _dt(2020, 1, 1)

    normalized_valid_at, normalized_invalid_at = normalize_future_temporal_bounds(
        'Alice will complete the project by July 30, 2024',
        reference_time,
        _dt(2024, 7, 30),
        _dt(2024, 7, 30),
    )

    assert normalized_valid_at == reference_time
    assert normalized_invalid_at is None


@pytest.mark.parametrize(
    'deadline_phrase',
    ['by the end of', 'by end of', 'before the end of', 'no later than the end of'],
)
def test_end_of_quarter_deadline_is_not_invalid_at(deadline_phrase: str):
    reference_time = _dt(2025, 1, 1)
    deadline = _dt(2025, 9, 30)

    assert normalize_future_temporal_bounds(
        f'The team will ship version 2.0 {deadline_phrase} Q3 2025',
        reference_time,
        deadline,
        deadline,
    ) == (reference_time, None)


def test_end_of_quarter_deadline_keeps_separate_state_end():
    reference_time = _dt(2025, 1, 1)
    invalid_at = _dt(2025, 12, 31)

    assert normalize_future_temporal_bounds(
        'Support will start by the end of Q3 2025 and end on December 31, 2025',
        reference_time,
        None,
        invalid_at,
    ) == (reference_time, invalid_at)


def test_future_ongoing_state_end_keeps_invalid_at():
    reference_time = _dt(2020, 1, 1)
    invalid_at = _dt(2024, 12, 25)

    normalized_valid_at, normalized_invalid_at = normalize_future_temporal_bounds(
        'TinyBirds styles will be unavailable until December 25, 2024',
        reference_time,
        None,
        invalid_at,
    )

    assert normalized_valid_at == reference_time
    assert normalized_invalid_at == invalid_at


def test_completed_event_date_is_unchanged():
    valid_at = _dt(2024, 9, 1)

    normalized_valid_at, normalized_invalid_at = normalize_future_temporal_bounds(
        'David launched the TechNova mobile app on September 1, 2024',
        _dt(2020, 1, 1),
        valid_at,
        None,
    )

    assert normalized_valid_at == valid_at
    assert normalized_invalid_at is None


@pytest.mark.parametrize(
    (
        'fact',
        'valid_at',
        'invalid_at',
        'expected_valid_at',
        'expected_invalid_at',
    ),
    [
        ('Will Smith works at Acme', None, None, None, None),
        ('The thermostat is set to 70 degrees', None, None, None, None),
        (
            'Will Smith is banned from the Oscars before 2032',
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
        ),
        (
            'WILL SMITH is banned from the Oscars before 2032',
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
        ),
        (
            'WILL Smith is banned from the Oscars before 2032',
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
        ),
        (
            'will Smith is banned from the Oscars before 2032',
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
            _dt(2022, 4, 8),
            _dt(2032, 4, 8),
        ),
        ('Alice works at Acme', None, None, None, None),
        ('the will to succeed is strong', None, None, None, None),
        ('His will to win is clear', None, None, None, None),
        ('His will win is clear', None, None, None, None),
        (
            'The team is set to launch on December 1, 2026',
            None,
            None,
            _dt(2026, 11, 25),
            None,
        ),
        (
            'Will you attend the meeting?',
            None,
            None,
            _dt(2026, 11, 25),
            None,
        ),
        (
            'Emma will complete the project by December 1, 2026',
            _dt(2026, 12, 1),
            _dt(2026, 12, 2),
            _dt(2026, 11, 25),
            None,
        ),
        (
            'The team is committed to launch by December 1, 2026',
            None,
            None,
            _dt(2026, 11, 25),
            None,
        ),
        # A soft deadline must be dropped even when valid_at was not extracted
        # as a future date: both a missing valid_at and one equal to the
        # reference time are genuine future assertions.
        (
            'Mira will submit the report by December 1, 2026',
            None,
            _dt(2026, 12, 1),
            _dt(2026, 11, 25),
            None,
        ),
        (
            'Mira will submit the report by December 1, 2026',
            _dt(2026, 11, 25),
            _dt(2026, 12, 1),
            _dt(2026, 11, 25),
            None,
        ),
        # A modal may be upper-case for emphasis, and a bare infinitive may
        # be an acronym. These valid future facts must keep deadline handling.
        (
            'The team will RSVP by December 1, 2026',
            _dt(2026, 12, 1),
            _dt(2026, 12, 1),
            _dt(2026, 11, 25),
            None,
        ),
        (
            'THE TEAM WILL RSVP BY DECEMBER 1',
            _dt(2026, 12, 1),
            _dt(2026, 12, 1),
            _dt(2026, 11, 25),
            None,
        ),
        (
            'The company will IPO by December 1, 2026',
            _dt(2026, 12, 1),
            _dt(2026, 12, 1),
            _dt(2026, 11, 25),
            None,
        ),
        (
            'The team WILL submit the report by December 1, 2026',
            _dt(2026, 12, 1),
            _dt(2026, 12, 1),
            _dt(2026, 11, 25),
            None,
        ),
        ('Will I attend the meeting?', None, None, _dt(2026, 11, 25), None),
        # A digit-prefixed verb ("3D-print") after "will" is still a genuine
        # future assertion; the soft deadline must not become invalid_at.
        (
            'The lab will 3D-print the prototype by December 1',
            None,
            _dt(2026, 12, 1),
            _dt(2026, 11, 25),
            None,
        ),
    ],
)
def test_temporal_bounds_match_only_real_future_assertions(
    fact: str,
    valid_at: datetime | None,
    invalid_at: datetime | None,
    expected_valid_at: datetime | None,
    expected_invalid_at: datetime | None,
):
    normalized_valid_at, normalized_invalid_at = normalize_future_temporal_bounds(
        fact,
        _dt(2026, 11, 25),
        valid_at,
        invalid_at,
    )

    assert normalized_valid_at == expected_valid_at
    assert normalized_invalid_at == expected_invalid_at
