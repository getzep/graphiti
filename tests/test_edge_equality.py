from datetime import UTC, datetime

from graphiti_core.edges import EntityEdge, EpisodicEdge
from graphiti_core.nodes import EntityNode

CREATED_AT = datetime(2025, 1, 1, tzinfo=UTC)


def _entity_edge(uuid: str) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        group_id='g1',
        source_node_uuid='n1',
        target_node_uuid='n2',
        created_at=CREATED_AT,
        name='KNOWS',
        fact='Alice knows Bob',
    )


def test_edges_with_the_same_uuid_are_equal():
    edge = _entity_edge('e1')

    assert edge == edge
    assert edge == _entity_edge('e1')
    assert edge != _entity_edge('e2')
    assert len({edge, _entity_edge('e1')}) == 1
    assert edge in [_entity_edge('e1')]
    assert EntityEdge.model_validate(edge.model_dump()) == edge


def test_edge_is_not_equal_to_a_node_with_the_same_uuid():
    node = EntityNode(uuid='e1', name='Alice', group_id='g1', created_at=CREATED_AT)

    assert _entity_edge('e1') != node
    assert (
        EpisodicEdge(
            uuid='e1',
            group_id='g1',
            source_node_uuid='n1',
            target_node_uuid='n2',
            created_at=CREATED_AT,
        )
        != node
    )
