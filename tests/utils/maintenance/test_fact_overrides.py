from datetime import UTC, datetime

from graphiti_core.edges import EntityEdge
from graphiti_core.utils.maintenance import edge_operations as edge_ops


def _contradiction_edge(fact, valid_at, invalid_at=None, reference_time=None):
    return EntityEdge(
        source_node_uuid='alice',
        target_node_uuid='office',
        name='WORKS_FROM',
        group_id='group_1',
        fact=fact,
        created_at=valid_at,
        reference_time=reference_time if reference_time is not None else valid_at,
        valid_at=valid_at,
        invalid_at=invalid_at,
    )


def test_temporary_fact_keeps_older_open_ended_fact_open():
    old = _contradiction_edge('Alice works from Berlin.', datetime(2026, 6, 1, tzinfo=UTC))
    new = _contradiction_edge(
        'Alice works from Lisbon until March 31, 2027.',
        datetime(2026, 12, 1, tzinfo=UTC),
        invalid_at=datetime(2027, 3, 31, tzinfo=UTC),
    )

    invalidated = edge_ops.resolve_edge_contradictions(new, [old])

    assert invalidated == []
    assert old.invalid_at is None


def test_permanent_fact_still_closes_older_fact():
    old = _contradiction_edge('Alice works from Berlin.', datetime(2026, 6, 1, tzinfo=UTC))
    new = _contradiction_edge('Alice works from Lisbon.', datetime(2026, 12, 1, tzinfo=UTC))

    invalidated = edge_ops.resolve_edge_contradictions(new, [old])

    assert invalidated == [old]
    assert old.invalid_at == new.valid_at


def test_withdrawal_at_reference_time_still_closes_older_fact():
    said = datetime(2026, 12, 1, tzinfo=UTC)
    old = _contradiction_edge('Alice works from Berlin.', datetime(2026, 6, 1, tzinfo=UTC))
    new = _contradiction_edge(
        'Alice no longer works from Berlin.', said, invalid_at=said, reference_time=said
    )

    invalidated = edge_ops.resolve_edge_contradictions(new, [old])

    assert invalidated == [old]
    assert old.invalid_at == said


def test_fact_ending_before_reference_time_still_closes_older_fact():
    old = _contradiction_edge('Alice works from Berlin.', datetime(2026, 6, 1, tzinfo=UTC))
    new = _contradiction_edge(
        'Alice worked from Lisbon until March 31, 2027.',
        datetime(2026, 12, 1, tzinfo=UTC),
        invalid_at=datetime(2027, 3, 31, tzinfo=UTC),
        reference_time=datetime(2027, 4, 1, tzinfo=UTC),
    )

    invalidated = edge_ops.resolve_edge_contradictions(new, [old])

    assert invalidated == [old]
    assert old.invalid_at == new.valid_at


def test_temporary_fact_preserves_older_facts_own_end_date():
    old_end = datetime(2027, 6, 1, tzinfo=UTC)
    old = _contradiction_edge(
        'Alice works from Berlin.', datetime(2026, 6, 1, tzinfo=UTC), invalid_at=old_end
    )
    new = _contradiction_edge(
        'Alice works from Lisbon until March 31, 2027.',
        datetime(2026, 12, 1, tzinfo=UTC),
        invalid_at=datetime(2027, 3, 31, tzinfo=UTC),
    )

    invalidated = edge_ops.resolve_edge_contradictions(new, [old])

    assert invalidated == []
    assert old.invalid_at == old_end


def test_withdrawal_ending_at_reference_time_still_closes_older_fact():
    said = datetime(2026, 12, 1, tzinfo=UTC)
    old = _contradiction_edge('Alice works from Berlin.', datetime(2026, 6, 1, tzinfo=UTC))
    new = _contradiction_edge(
        'Alice no longer works from Berlin.',
        datetime(2026, 11, 1, tzinfo=UTC),
        invalid_at=said,
        reference_time=said,
    )

    invalidated = edge_ops.resolve_edge_contradictions(new, [old])

    assert invalidated == [old]
    assert old.invalid_at == new.valid_at


def test_temporary_fact_without_reference_time_still_closes_older_fact():
    old = _contradiction_edge('Alice works from Berlin.', datetime(2026, 6, 1, tzinfo=UTC))
    new = _contradiction_edge(
        'Alice works from Lisbon until March 31, 2027.',
        datetime(2026, 12, 1, tzinfo=UTC),
        invalid_at=datetime(2027, 3, 31, tzinfo=UTC),
    )
    new.reference_time = None

    invalidated = edge_ops.resolve_edge_contradictions(new, [old])

    assert invalidated == [old]
    assert old.invalid_at == new.valid_at


def test_permanent_backfill_closes_older_fact_before_later_fact_caps_it():
    old = _contradiction_edge('Berlin', datetime(2026, 1, 1, tzinfo=UTC))
    backfill = _contradiction_edge('Lisbon', datetime(2026, 2, 1, tzinfo=UTC))
    later = _contradiction_edge('Paris', datetime(2026, 3, 1, tzinfo=UTC))

    invalidated = edge_ops.apply_temporal_invalidation(backfill, [later, old])

    assert invalidated == [old]
    assert old.invalid_at == backfill.valid_at
    assert backfill.invalid_at == later.valid_at
    assert later.invalid_at is None
