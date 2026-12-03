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

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.operations.episodic_edge_ops_base import (
    EpisodicEdgeOperationsBase,
)
from graphiti_core.models.edges.edge_db_queries import EPISODIC_EDGE_RETURN


class RelateEpisodicEdgeOperations(EpisodicEdgeOperationsBase):
    def __init__(self):
        super().__init__(
            GraphProvider.RELATE,
            EPISODIC_EDGE_RETURN,
            skip_empty_bulk_save=True,
            skip_empty_uuids=True,
        )
