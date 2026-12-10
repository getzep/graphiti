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

from graphiti_core.search.search_config import (
    CommunitySearchConfig,
    EdgeSearchConfig,
    EpisodeSearchConfig,
    NodeSearchConfig,
    Reranker,
    SearchConfig,
    SearchMethod,
)

# Performs a hybrid search with rrf reranking over edges, nodes, and communities
COMBINED_HYBRID_SEARCH_RRF = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.rrf,
    ),
    node_config=NodeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.rrf,
    ),
    episode_config=EpisodeSearchConfig(
        search_methods=[
            SearchMethod.bm25,
        ],
        reranker=Reranker.rrf,
    ),
    community_config=CommunitySearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.rrf,
    ),
)

# Performs a hybrid search with mmr reranking over edges, nodes, and communities
COMBINED_HYBRID_SEARCH_MMR = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.mmr,
        mmr_lambda=1,
    ),
    node_config=NodeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.mmr,
        mmr_lambda=1,
    ),
    episode_config=EpisodeSearchConfig(
        search_methods=[
            SearchMethod.bm25,
        ],
        reranker=Reranker.rrf,
    ),
    community_config=CommunitySearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.mmr,
        mmr_lambda=1,
    ),
)

# Performs a full-text search, similarity search, and bfs with cross_encoder reranking over edges, nodes, and communities
COMBINED_HYBRID_SEARCH_CROSS_ENCODER = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[
            SearchMethod.bm25,
            SearchMethod.cosine_similarity,
            SearchMethod.bfs,
        ],
        reranker=Reranker.cross_encoder,
    ),
    node_config=NodeSearchConfig(
        search_methods=[
            SearchMethod.bm25,
            SearchMethod.cosine_similarity,
            SearchMethod.bfs,
        ],
        reranker=Reranker.cross_encoder,
    ),
    episode_config=EpisodeSearchConfig(
        search_methods=[
            SearchMethod.bm25,
        ],
        reranker=Reranker.cross_encoder,
    ),
    community_config=CommunitySearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.cross_encoder,
    ),
)

# performs a hybrid search over edges with rrf reranking
EDGE_HYBRID_SEARCH_RRF = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.rrf,
    )
)

# performs a hybrid search over edges with mmr reranking
EDGE_HYBRID_SEARCH_MMR = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.mmr,
    )
)

# performs a hybrid search over edges with node distance reranking
EDGE_HYBRID_SEARCH_NODE_DISTANCE = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.node_distance,
    ),
)

# performs a hybrid search over edges with episode mention reranking
EDGE_HYBRID_SEARCH_EPISODE_MENTIONS = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.episode_mentions,
    )
)

# performs a hybrid search over edges with cross encoder reranking
EDGE_HYBRID_SEARCH_CROSS_ENCODER = SearchConfig(
    edge_config=EdgeSearchConfig(
        search_methods=[
            SearchMethod.bm25,
            SearchMethod.cosine_similarity,
            SearchMethod.bfs,
        ],
        reranker=Reranker.cross_encoder,
    ),
    limit=10,
)

# performs a hybrid search over nodes with rrf reranking
NODE_HYBRID_SEARCH_RRF = SearchConfig(
    node_config=NodeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.rrf,
    )
)

# performs a hybrid search over nodes with mmr reranking
NODE_HYBRID_SEARCH_MMR = SearchConfig(
    node_config=NodeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.mmr,
    )
)

# performs a hybrid search over nodes with node distance reranking
NODE_HYBRID_SEARCH_NODE_DISTANCE = SearchConfig(
    node_config=NodeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.node_distance,
    )
)

# performs a hybrid search over nodes with episode mentions reranking
NODE_HYBRID_SEARCH_EPISODE_MENTIONS = SearchConfig(
    node_config=NodeSearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.episode_mentions,
    )
)

# performs a hybrid search over nodes with episode mentions reranking
NODE_HYBRID_SEARCH_CROSS_ENCODER = SearchConfig(
    node_config=NodeSearchConfig(
        search_methods=[
            SearchMethod.bm25,
            SearchMethod.cosine_similarity,
            SearchMethod.bfs,
        ],
        reranker=Reranker.cross_encoder,
    ),
    limit=10,
)

# performs a hybrid search over communities with rrf reranking
COMMUNITY_HYBRID_SEARCH_RRF = SearchConfig(
    community_config=CommunitySearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.rrf,
    )
)

# performs a hybrid search over communities with mmr reranking
COMMUNITY_HYBRID_SEARCH_MMR = SearchConfig(
    community_config=CommunitySearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.mmr,
    )
)

# performs a hybrid search over communities with mmr reranking
COMMUNITY_HYBRID_SEARCH_CROSS_ENCODER = SearchConfig(
    community_config=CommunitySearchConfig(
        search_methods=[SearchMethod.bm25, SearchMethod.cosine_similarity],
        reranker=Reranker.cross_encoder,
    ),
    limit=3,
)
