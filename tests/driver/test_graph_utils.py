import json
import subprocess
import sys
import textwrap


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
