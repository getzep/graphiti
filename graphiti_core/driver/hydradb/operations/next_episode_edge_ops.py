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

from graphiti_core.driver.hydradb.cypher import SIMPLE_EDGE_FIELDS
from graphiti_core.driver.hydradb.operations.relationship import HydraDBRelationshipOperations
from graphiti_core.driver.hydradb.store import next_episode_edge_from_record
from graphiti_core.driver.operations.next_episode_edge_ops import NextEpisodeEdgeOperations


class HydraDBNextEpisodeEdgeOperations(HydraDBRelationshipOperations, NextEpisodeEdgeOperations):
    rel_type = 'NEXT_EPISODE'
    fields = SIMPLE_EDGE_FIELDS
    source_label = 'Episodic'
    target_label = 'Episodic'
    parse = staticmethod(next_episode_edge_from_record)
