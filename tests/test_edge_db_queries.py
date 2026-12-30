"""Edge return queries return the stored endpoint UUIDs and edge properties."""

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.models.edges.edge_db_queries import get_entity_edge_return_query


def test_neo4j_uses_start_end_node():
    query = get_entity_edge_return_query(GraphProvider.NEO4J)
    assert 'startNode(e).uuid AS source_node_uuid' in query
    assert 'endNode(e).uuid AS target_node_uuid' in query
    assert 'n.uuid AS source_node_uuid' not in query
    assert 'm.uuid AS target_node_uuid' not in query


def test_falkordb_uses_start_end_node():
    query = get_entity_edge_return_query(GraphProvider.FALKORDB)
    assert 'startNode(e).uuid AS source_node_uuid' in query
    assert 'endNode(e).uuid AS target_node_uuid' in query


def test_neptune_uses_start_end_node_with_split_episodes():
    query = get_entity_edge_return_query(GraphProvider.NEPTUNE)
    assert 'startNode(e).uuid AS source_node_uuid' in query
    assert 'endNode(e).uuid AS target_node_uuid' in query
    assert "split(e.episodes, ',') AS episodes" in query


def test_default_branch_returns_edge_attributes():
    """Neo4j, FalkorDB, and Relate return edge properties."""
    for provider in (GraphProvider.NEO4J, GraphProvider.FALKORDB, GraphProvider.RELATE):
        query = get_entity_edge_return_query(provider)
        assert 'properties(e) AS attributes' in query


@pytest.mark.parametrize('provider', list(GraphProvider))
def test_entity_edge_return_query_selects_reference_time(provider):
    """The entity-edge operations save reference_time on every provider and the
    record parser reads it from the top-level record. If the read query does not
    alias it, reference_time is silently dropped on every read-back, so the
    return query must select it alongside the other temporal fields."""
    query = get_entity_edge_return_query(provider)

    assert 'reference_time AS reference_time' in query
    # It should be returned just like its sibling temporal fields.
    for field in (
        'created_at AS created_at',
        'expired_at AS expired_at',
        'valid_at AS valid_at',
        'invalid_at AS invalid_at',
    ):
        assert field in query
