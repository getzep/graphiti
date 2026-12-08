import json
import logging
import subprocess
import sys
import textwrap

from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation


def _chain_projection(node_count: int) -> dict[str, list[Neighbor]]:
    uuids = [f'node-{index}' for index in range(node_count)]
    projection = {}

    for index, uuid in enumerate(uuids):
        neighbors = []
        if index > 0:
            neighbors.append(Neighbor(node_uuid=uuids[index - 1], edge_count=2))
        if index + 1 < node_count:
            neighbors.append(Neighbor(node_uuid=uuids[index + 1], edge_count=2))
        projection[uuid] = neighbors

    return projection


def test_label_propagation_merges_two_nodes_with_repeated_edges():
    script = textwrap.dedent(
        """
        import json

        from graphiti_core.driver.operations.graph_utils import Neighbor, label_propagation

        projection = {
            'A': [Neighbor(node_uuid='B', edge_count=2)],
            'B': [Neighbor(node_uuid='A', edge_count=2)],
        }
        print(json.dumps(label_propagation(projection)))
        """
    )

    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    )

    assert json.loads(result.stdout) == [['A', 'B']]


def test_label_propagation_stops_at_sweep_cap_and_logs_warning(caplog):
    with caplog.at_level(logging.WARNING, logger='graphiti_core.driver.operations.graph_utils'):
        communities = label_propagation(_chain_projection(4), max_sweeps=1)

    assert len(communities) > 1
    assert 'did not converge' in caplog.text.lower()


def test_label_propagation_default_cap_converges_for_150_node_chain():
    projection = _chain_projection(150)

    communities = label_propagation(projection)

    assert len(communities) == 1
    assert set(communities[0]) == set(projection)
