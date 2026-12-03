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

from graphiti_core.driver.operation_utils import (
    require_entity_edge_ops,
    require_entity_node_ops,
    require_episode_node_ops,
)
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError, EdgesNotFoundError, NodeNotFoundError
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode, EpisodicNode
from graphiti_core.utils.maintenance.edge_operations import gather_edge_candidates
from graphiti_core.utils.maintenance.node_operations import collect_candidate_nodes


class GraphReader:
    """The graph reads of the commit and of the enrichment.

    The commit reads the graph only through this class, so a test can replace the
    class with an in-memory object. Each search uses the stored embedding of the
    record and does not call the embedder.
    """

    def __init__(self, clients: GraphitiClients):
        self.clients = clients

    async def node_candidates(
        self,
        nodes: list[EntityNode],
        identity_properties: dict[str, list[str]] | None = None,
    ) -> list[list[EntityNode]]:
        """Return the dedupe candidates of each node, with the searches of serial ingestion."""
        if not nodes:
            return []
        return await collect_candidate_nodes(
            self.clients,
            nodes,
            identity_properties=identity_properties,
            reuse_name_embeddings=True,
        )

    async def edge_duplicate_candidates(self, edges: list[EntityEdge]) -> list[list[EntityEdge]]:
        """Return the stored edges between the endpoints of each edge, in either direction."""
        candidates = await gather_edge_candidates(
            self.clients,
            edges,
            include_invalidation=False,
            max_coroutines=self.clients.max_coroutines,
        )
        return [related for related, _ in candidates]

    async def edge_invalidation_candidates(self, edges: list[EntityEdge]) -> list[list[EntityEdge]]:
        """Return the graph-wide contradiction candidates of each edge, with no endpoint filter."""
        candidates = await gather_edge_candidates(
            self.clients,
            edges,
            include_related=False,
            max_coroutines=self.clients.max_coroutines,
        )
        return [invalidation for _, invalidation in candidates]

    async def nodes_by_uuids(self, uuids: list[str], group_id: str) -> list[EntityNode]:
        """Return the current state of the nodes that exist."""
        if not uuids:
            return []
        try:
            return await require_entity_node_ops(self.clients.driver).get_by_uuids(
                self.clients.driver, uuids, group_id=group_id
            )
        except NodeNotFoundError:
            return []

    async def episodes_by_uuids(self, uuids: list[str], group_id: str) -> list[EpisodicNode]:
        """Return the current state of the episode nodes that exist."""
        if not uuids:
            return []
        return await require_episode_node_ops(self.clients.driver).get_by_uuids(
            self.clients.driver, uuids, group_id=group_id
        )

    async def edges_by_uuids(self, uuids: list[str], group_id: str) -> list[EntityEdge]:
        """Return the current state of the edges that exist."""
        if not uuids:
            return []
        try:
            return await require_entity_edge_ops(self.clients.driver).get_by_uuids(
                self.clients.driver, uuids, group_id=group_id
            )
        except (EdgeNotFoundError, EdgesNotFoundError):
            return []
