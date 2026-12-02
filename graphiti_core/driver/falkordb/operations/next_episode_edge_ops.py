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

from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations
from graphiti_core.driver.operations.simple_edge_ops import NextEpisodeEdgeOperationsBase
from graphiti_core.models.edges.edge_db_queries import NEXT_EPISODE_EDGE_SAVE


class FalkorNextEpisodeEdgeOperations(
    NextEpisodeEdgeOperationsBase, NextEpisodeEdgeOperations
):
    save_query = NEXT_EPISODE_EDGE_SAVE
    route_falkordb_groups = True
