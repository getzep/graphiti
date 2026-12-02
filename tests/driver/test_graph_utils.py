from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation


def test_label_propagation_terminates_for_two_node_cycle():
    projection = {
        'node-a': [Neighbor(node_uuid='node-b', edge_count=2)],
        'node-b': [Neighbor(node_uuid='node-a', edge_count=2)],
    }

    clusters = label_propagation(projection)

    assert len(clusters) == 2
    assert {node_uuid for cluster in clusters for node_uuid in cluster} == {'node-a', 'node-b'}
