# Graphiti 1.0 migration

Applications that use `graphiti-core` 0.x must update their code before they use 1.0. Graphiti 1.0 requires Python 3.11 or later. Pin `graphiti-core>=1.0.0,<2` to stay on the 1.x API. Use [MIGRATION_PROMPT.md](MIGRATION_PROMPT.md) to ask a coding agent to migrate a repository.

## Versioning and maintenance

Graphiti uses semantic versioning from 1.0.0. Breaking changes will only appear in a new major version. Minor versions add features and internal changes without breaking the public API.

The `0.32.x` line receives CVE security patches only. Earlier 0.x versions do not receive patches. You can stay on 0.x. Graphiti does not force a migration or a service cutoff. This policy covers Graphiti only, not the Zep SDKs.

Read the [versioning policy](README.md#versioning-and-maintenance), the [supported versions](SECURITY.md#supported-versions), and the [security policy scope](SECURITY.md#scope).

## Table of contents

- [Required group IDs](#required-group-ids)
- [Node and edge database methods](#node-and-edge-database-methods)
- [Search](#search)
- [Removed drivers and legacy interfaces](#removed-drivers-and-legacy-interfaces)
- [Removed deprecated methods and parameters](#removed-deprecated-methods-and-parameters)
- [New in 1.0](#new-in-10)
- [Driver database selection](#driver-database-selection)
- [Driver operations](#driver-operations)
- [Community updates during ingestion](#community-updates-during-ingestion)
- [Environment files](#environment-files)
- [Removed search helpers](#removed-search-helpers)
- [LLM and embedder defaults](#llm-and-embedder-defaults)
- [Prompt libraries and maintenance clients](#prompt-libraries-and-maintenance-clients)
- [MCP transport](#mcp-transport)
- [Removed helpers and parameters](#removed-helpers-and-parameters)
- [MCP server and REST server groups](#mcp-server-and-rest-server-groups)

## Required group IDs

Graphiti 1.0 requires an explicit group ID for every read, write, and delete. UUID reads, updates, and deletes require a non-empty `group_id: str`. List and search reads require a non-empty `group_ids: list[str]`.

Group IDs can contain only ASCII letters, digits, dashes (`-`), and underscores (`_`). Graphiti raises `GroupIdValidationError` when a group ID is missing, empty, or contains another character. Graphiti has no default group for public calls. The public `get_default_group_id` helper is removed.

Each call to `add_triplet` must use the same non-empty `group_id` on the source node, target node, and edge. FalkorDB stores each group in a separate graph. The explicit group ID `_` routes to the `default_db` graph.

| Method | Before | In 1.0 |
| --- | --- | --- |
| `Graphiti.add_episode` | Optional `group_id: str \| None = None` in the positional parameter list | Required keyword-only `group_id: str` |
| `Graphiti.add_episode_bulk` | Optional `group_id: str \| None = None` | Required keyword-only `group_id: str` |
| `Graphiti.retrieve_episodes` | Optional `group_ids: list[str] \| None = None` in the positional parameter list | Required keyword-only `group_ids: list[str]` |
| `Graphiti.build_communities` | Optional `group_ids: list[str] \| None = None` | Required `group_ids: list[str]` |
| `Graphiti.remove_episode` | Optional `group_id: str \| None = None` | Required `group_id: str` |
| `Graphiti.get_nodes_and_edges_by_episode` | Optional `group_id: str \| None = None` | Required `group_id: str` |
| `Graphiti.summarize_saga` | Optional `group_id: str \| None = None` | Required `group_id: str` |
| `Graphiti.search` | Optional `group_ids: list[str] \| None = None` in the positional parameter list | Required keyword-only `group_ids: list[str]` |
| `NodeNamespace.get_by_uuid`, `EdgeNamespace.get_by_uuid` | `uuid: str` | `uuid: str, group_id: str` |
| `NodeNamespace.get_by_uuids`, `EdgeNamespace.get_by_uuids` | `uuids: list[str]` | `uuids: list[str], group_id: str` |
| `NodeNamespace.delete_by_uuids`, `EdgeNamespace.delete_by_uuids` | `uuids: list[str]` | `uuids: list[str], group_id: str` |
| `EntityNodeNamespace.get_by_uuid`, `EpisodeNodeNamespace.get_by_uuid`, `CommunityNodeNamespace.get_by_uuid`, `SagaNodeNamespace.get_by_uuid` | `uuid: str`; entity and episode methods also had optional `group_id` | `uuid: str, group_id: str` |
| `EntityNodeNamespace.get_by_uuids`, `EpisodeNodeNamespace.get_by_uuids`, `CommunityNodeNamespace.get_by_uuids`, `SagaNodeNamespace.get_by_uuids` | `uuids: list[str]`; entity and episode methods also had optional `group_id` | `uuids: list[str], group_id: str` |
| `EntityNodeNamespace.delete_by_uuids`, `EpisodeNodeNamespace.delete_by_uuids`, `CommunityNodeNamespace.delete_by_uuids`, `SagaNodeNamespace.delete_by_uuids` | `uuids: list[str]` | `uuids: list[str], group_id: str` |
| `EpisodeNodeNamespace.get_by_entity_node_uuid` | `entity_node_uuid: str` | `entity_node_uuid: str, group_id: str` |
| `EpisodeNodeNamespace.retrieve_episodes` | Optional `group_ids: list[str] \| None = None` in the positional parameter list | Required keyword-only `group_ids: list[str]` |
| `EntityNodeNamespace.load_name_embedding`, `load_embeddings`, `CommunityNodeNamespace.load_name_embedding` | A node argument only | The same node argument and required `group_id: str` |
| `EntityNodeNamespace.load_embeddings_bulk` | `nodes: list[EntityNode], batch_size: int = 100` | `nodes: list[EntityNode], group_id: str, batch_size: int = 100` |
| `EntityEdgeNamespace.get_by_uuid`, `EpisodicEdgeNamespace.get_by_uuid`, `CommunityEdgeNamespace.get_by_uuid`, `HasEpisodeEdgeNamespace.get_by_uuid`, `NextEpisodeEdgeNamespace.get_by_uuid` | `uuid: str`; entity edge also had optional `group_id` | `uuid: str, group_id: str` |
| `EntityEdgeNamespace.get_by_uuids`, `EpisodicEdgeNamespace.get_by_uuids`, `CommunityEdgeNamespace.get_by_uuids`, `HasEpisodeEdgeNamespace.get_by_uuids`, `NextEpisodeEdgeNamespace.get_by_uuids` | `uuids: list[str]`; entity edge also had optional `group_id` | `uuids: list[str], group_id: str` |
| `EntityEdgeNamespace.delete_by_uuids`, `EpisodicEdgeNamespace.delete_by_uuids`, `CommunityEdgeNamespace.delete_by_uuids`, `HasEpisodeEdgeNamespace.delete_by_uuids`, `NextEpisodeEdgeNamespace.delete_by_uuids` | `uuids: list[str]` | `uuids: list[str], group_id: str` |
| `EntityEdgeNamespace.get_between_nodes` | `source_node_uuid: str, target_node_uuid: str` | The same parameters and required `group_id: str` |
| `EntityEdgeNamespace.get_by_node_uuid` | `node_uuid: str` | `node_uuid: str, group_id: str` |
| `EntityEdgeNamespace.load_fact_embedding`, `load_embeddings` | `edge: EntityEdge` | `edge: EntityEdge, group_id: str` |
| `EntityEdgeNamespace.load_embeddings_bulk` | `edges: list[EntityEdge], batch_size: int = 100` | `edges: list[EntityEdge], group_id: str, batch_size: int = 100` |

Calls that use a node or edge object take the group from its `group_id` field. Calls that use a UUID take `group_id`. Calls that list or search graph records take `group_ids`.

### Records with an empty group ID

Graphiti 1.0 does not accept an empty group ID. In 0.x, a call without `group_id` saved the records with the default group of the provider:

| Provider | 0.x default group | Action for 1.0 |
|---|---|---|
| Neo4j | `''` (empty string) | Move the records to a named group. Use the query below. |
| Neptune | `''` (empty string) | Move the records to a named group. Use the query below. |
| FalkorDB | `'_'` | If the 0.x driver used the `default_db` graph, no data change is necessary. Pass `group_id='_'` or `group_ids=['_']`. Graphiti 1.0 sends the `'_'` group to the `default_db` graph, as 0.x did. If the 0.x driver used a different `database`, use the FalkorDB procedure below. |

Before you run the query, make a backup of the database. Select a group ID that contains only letters, digits, dashes (`-`), and underscores (`_`).

Select a group ID that no records use. If the group already has records, the query merges the two sets of records into one group.

This query changes the group of all nodes and relationships that have an empty group ID. Replace `$group_id` with the new group, or pass it as a query parameter:

```cypher
MATCH (n) WHERE n.group_id = ''
SET n.group_id = $group_id;

MATCH ()-[r]->() WHERE r.group_id = ''
SET r.group_id = $group_id;
```

On a large Neo4j database, run each statement in batches:

```cypher
:auto MATCH (n) WHERE n.group_id = ''
CALL (n) { SET n.group_id = $group_id } IN TRANSACTIONS OF 10000 ROWS;

:auto MATCH ()-[r]->() WHERE r.group_id = ''
CALL (r) { SET r.group_id = $group_id } IN TRANSACTIONS OF 10000 ROWS;
```

Neo4j updates its full-text and vector indexes automatically. On Neptune, the OpenSearch documents keep the old group ID. Graphiti applies the group filter to the graph records that the OpenSearch results identify, so the OpenSearch documents do not need a change.

After the migration, use the new group ID in each call:

```python
results = await graphiti.search('query', group_ids=['my-group'])
```

#### FalkorDB graphs other than `default_db`

In 0.x, a `FalkorDriver` with a `database` other than `default_db` saved records without a group ID to that graph, with the group `'_'`. Graphiti 1.0 reads the `'_'` group only from the `default_db` graph. Move these records to a group with the same name as the graph. The graph name must contain only letters, digits, dashes (`-`), and underscores (`_`). In that graph, run these two queries, one at a time, with `$group_id` set to the graph name.

Select a group ID that no records use. If the graph already has records with that group, the query merges the two sets of records into one group.

```cypher
MATCH (n) WHERE n.group_id = '_'
SET n.group_id = $group_id
```

```cypher
MATCH ()-[r]->() WHERE r.group_id = '_'
SET r.group_id = $group_id
```

After the move, pass the graph name as the group ID, for example `group_ids=['customer_graph']`.

## Node and edge database methods

Node and edge model classes keep data and pure helper methods. Use the `graphiti.nodes` and `graphiti.edges` namespaces for database operations. The group ID is a field on an object passed to `save` or `delete`. UUID methods require `group_id`, and list methods require `group_ids`.

| Old model method | New namespace call |
| --- | --- |
| `Node.save(driver)` | `await graphiti.nodes.save(node)` |
| `Node.delete(driver)` | `await graphiti.nodes.delete(node)` |
| `Node.delete_by_group_id(driver, group_id, batch_size)` | `await graphiti.nodes.delete_by_group_id('g', batch_size=100)` |
| `Node.delete_by_uuids(driver, uuids, batch_size)` | `await graphiti.nodes.delete_by_uuids(uuids, group_id='g', batch_size=100)` |
| `Node.get_by_uuid(driver, uuid)` | `await graphiti.nodes.get_by_uuid(uuid, group_id='g')` |
| `Node.get_by_uuids(driver, uuids)` | `await graphiti.nodes.get_by_uuids(uuids, group_id='g')` |
| `EpisodicNode.save(driver)` | `await graphiti.nodes.episode.save(episode)` |
| `EpisodicNode.get_by_uuid(driver, uuid, group_id)` | `await graphiti.nodes.episode.get_by_uuid(uuid, group_id='g')` |
| `EpisodicNode.get_by_uuids(driver, uuids, group_id, require_all)` | `await graphiti.nodes.episode.get_by_uuids(uuids, group_id='g', require_all=True)` |
| `EpisodicNode.get_by_group_ids(driver, group_ids, limit, uuid_cursor)` | `await graphiti.nodes.episode.get_by_group_ids(group_ids=['g'])` |
| `EpisodicNode.get_by_entity_node_uuid(driver, entity_node_uuid)` | `await graphiti.nodes.episode.get_by_entity_node_uuid(entity_uuid, group_id='g')` |
| `EntityNode.load_name_embedding(driver)` | `await graphiti.nodes.entity.load_name_embedding(node, group_id='g')` |
| `EntityNode.save(driver)` | `await graphiti.nodes.entity.save(node)` |
| `EntityNode.get_by_uuid(driver, uuid)` | `await graphiti.nodes.entity.get_by_uuid(uuid, group_id='g')` |
| `EntityNode.get_by_uuids(driver, uuids, group_id)` | `await graphiti.nodes.entity.get_by_uuids(uuids, group_id='g')` |
| `EntityNode.get_by_names(driver, names, group_ids)` | `await graphiti.nodes.entity.get_by_names(names, group_ids=['g'])` |
| `EntityNode.get_by_attribute_values(driver, group_id, attributes, labels, limit)` | `await graphiti.nodes.entity.get_by_attribute_values('g', attributes, labels=labels, limit=10)` |
| `EntityNode.get_by_group_ids(driver, group_ids, limit, uuid_cursor, with_embeddings)` | `await graphiti.nodes.entity.get_by_group_ids(group_ids=['g'])` |
| `CommunityNode.save(driver)` | `await graphiti.nodes.community.save(node)` |
| `CommunityNode.load_name_embedding(driver)` | `await graphiti.nodes.community.load_name_embedding(node, group_id='g')` |
| `CommunityNode.get_by_uuid(driver, uuid)` | `await graphiti.nodes.community.get_by_uuid(uuid, group_id='g')` |
| `CommunityNode.get_by_uuids(driver, uuids)` | `await graphiti.nodes.community.get_by_uuids(uuids, group_id='g')` |
| `CommunityNode.get_by_group_ids(driver, group_ids, limit, uuid_cursor)` | `await graphiti.nodes.community.get_by_group_ids(group_ids=['g'])` |
| `SagaNode.save(driver)` | `await graphiti.nodes.saga.save(node)` |
| `SagaNode.delete(driver)` | `await graphiti.nodes.saga.delete(node)` |
| `SagaNode.get_by_uuid(driver, uuid)` | `await graphiti.nodes.saga.get_by_uuid(uuid, group_id='g')` |
| `SagaNode.get_by_uuids(driver, uuids)` | `await graphiti.nodes.saga.get_by_uuids(uuids, group_id='g')` |
| `SagaNode.get_by_group_ids(driver, group_ids, limit, uuid_cursor)` | `await graphiti.nodes.saga.get_by_group_ids(group_ids=['g'])` |
| `Edge.save(driver)` | `await graphiti.edges.save(edge)` |
| `Edge.delete(driver)` | `await graphiti.edges.delete(edge)` |
| `Edge.delete_by_uuids(driver, uuids)` | `await graphiti.edges.delete_by_uuids(uuids, group_id='g')` |
| `Edge.get_by_uuid(driver, uuid)` | `await graphiti.edges.get_by_uuid(uuid, group_id='g')` |
| `EpisodicEdge.save(driver)` | `await graphiti.edges.episodic.save(edge)` |
| `EpisodicEdge.get_by_uuid(driver, uuid)` | `await graphiti.edges.episodic.get_by_uuid(uuid, group_id='g')` |
| `EpisodicEdge.get_by_uuids(driver, uuids)` | `await graphiti.edges.episodic.get_by_uuids(uuids, group_id='g')` |
| `EpisodicEdge.get_by_group_ids(driver, group_ids, limit, uuid_cursor)` | `await graphiti.edges.episodic.get_by_group_ids(group_ids=['g'])` |
| `EntityEdge.load_fact_embedding(driver)` | `await graphiti.edges.entity.load_fact_embedding(edge, group_id='g')` |
| `EntityEdge.save(driver)` | `await graphiti.edges.entity.save(edge)` |
| `EntityEdge.get_by_uuid(driver, uuid, group_id)` | `await graphiti.edges.entity.get_by_uuid(uuid, group_id='g')` |
| `EntityEdge.get_between_nodes(driver, source_node_uuid, target_node_uuid)` | `await graphiti.edges.entity.get_between_nodes(source_uuid, target_uuid, group_id='g')` |
| `EntityEdge.get_by_uuids(driver, uuids, group_id)` | `await graphiti.edges.entity.get_by_uuids(uuids, group_id='g')` |
| `EntityEdge.get_by_group_ids(driver, group_ids, limit, uuid_cursor, with_embeddings)` | `await graphiti.edges.entity.get_by_group_ids(group_ids=['g'])` |
| `EntityEdge.get_by_node_uuid(driver, node_uuid)` | `await graphiti.edges.entity.get_by_node_uuid(node_uuid, group_id='g')` |
| `CommunityEdge.save(driver)` | `await graphiti.edges.community.save(edge)` |
| `CommunityEdge.get_by_uuid(driver, uuid)` | `await graphiti.edges.community.get_by_uuid(uuid, group_id='g')` |
| `CommunityEdge.get_by_uuids(driver, uuids)` | `await graphiti.edges.community.get_by_uuids(uuids, group_id='g')` |
| `CommunityEdge.get_by_group_ids(driver, group_ids, limit, uuid_cursor)` | `await graphiti.edges.community.get_by_group_ids(group_ids=['g'])` |
| `HasEpisodeEdge.save(driver)` | `await graphiti.edges.has_episode.save(edge)` |
| `HasEpisodeEdge.delete(driver)` | `await graphiti.edges.has_episode.delete(edge)` |
| `HasEpisodeEdge.get_by_uuid(driver, uuid)` | `await graphiti.edges.has_episode.get_by_uuid(uuid, group_id='g')` |
| `HasEpisodeEdge.get_by_uuids(driver, uuids)` | `await graphiti.edges.has_episode.get_by_uuids(uuids, group_id='g')` |
| `HasEpisodeEdge.get_by_group_ids(driver, group_ids, limit, uuid_cursor)` | `await graphiti.edges.has_episode.get_by_group_ids(group_ids=['g'])` |
| `NextEpisodeEdge.save(driver)` | `await graphiti.edges.next_episode.save(edge)` |
| `NextEpisodeEdge.delete(driver)` | `await graphiti.edges.next_episode.delete(edge)` |
| `NextEpisodeEdge.get_by_uuid(driver, uuid)` | `await graphiti.edges.next_episode.get_by_uuid(uuid, group_id='g')` |
| `NextEpisodeEdge.get_by_uuids(driver, uuids)` | `await graphiti.edges.next_episode.get_by_uuids(uuids, group_id='g')` |
| `NextEpisodeEdge.get_by_group_ids(driver, group_ids, limit, uuid_cursor)` | `await graphiti.edges.next_episode.get_by_group_ids(group_ids=['g'])` |

The `save` methods of `graphiti.nodes.entity`, `graphiti.nodes.community`, and `graphiti.edges.entity` generate the embedding again with the configured embedder before they write the record. In 0.x, the model `save` methods wrote the embedding that the object had. To keep an embedding that you supply, call `save_bulk` with a list that contains only that object, for example `await graphiti.nodes.entity.save_bulk([node])`. `save_bulk` writes the embeddings that the objects have. On Neptune, a `save_bulk` call with entity nodes that have different labels adds all of the labels to each node.

If a caller has only a driver, use the matching `driver.<x>_ops` methods. The [Driver operations](#driver-operations) section describes the driver interface.

## Search

`Graphiti.search` replaces `search`, `search_`, and `_search`. The method takes a keyword-only `group_ids` list and returns `SearchResults`.

The current high-level signature is:

```text
async def search(
    self,
    query: str,
    *,
    group_ids: list[str],
    scope: SearchScope | str | Sequence[SearchScope | str] = SearchScope.edges,
    search_methods: Sequence[SearchMethod | str] | None = None,
    reranker: Reranker | str = Reranker.rrf,
    limit: int = DEFAULT_SEARCH_LIMIT,
    search_filters: SearchFilters | None = None,
    center_node_uuid: str | None = None,
    bfs_origin_node_uuids: list[str] | None = None,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    bfs_max_depth: int = MAX_SEARCH_DEPTH,
    sim_min_score: float = DEFAULT_MIN_SCORE,
    reranker_min_score: float = 0,
    query_vector: list[float] | None = None,
    driver: GraphDriver | None = None,
) -> SearchResults
```

| Before | In 1.0 |
| --- | --- |
| `graphiti.search(query)` returns `list[EntityEdge]` | `(await graphiti.search(query, group_ids=['g'])).edges` |
| `num_results=5` | `limit=5` |
| `search_filter=...` | `search_filters=...` |
| `center_node_uuid=uuid` selects the reranker | `center_node_uuid=uuid, reranker='node_distance'` |
| `graphiti.search_(query, config=NODE_HYBRID_SEARCH_RRF)` | `graphiti.search(query, group_ids=['g'], scope='nodes')` |
| `graphiti._search(...)` | Use `graphiti.search(...)` |
| `EdgeSearchMethod`, `NodeSearchMethod`, `EpisodeSearchMethod`, `CommunitySearchMethod` | Use `SearchMethod` |
| `EdgeReranker`, `NodeReranker`, `EpisodeReranker`, `CommunityReranker` | Use `Reranker`; the reciprocal-rank value is `'rrf'`, not `'reciprocal_rank_fusion'` |
| `EpisodeSearchConfig(sim_min_score=..., mmr_lambda=..., bfs_max_depth=...)` | Remove the unsupported fields |
| `CommunitySearchConfig(bfs_max_depth=...)` | Remove the unsupported field |
| `EDGE_HYBRID_SEARCH_RRF.limit = 5` | `EDGE_HYBRID_SEARCH_RRF.model_copy(update={'limit': 5})` |
| `search(clients, query, group_ids, config, search_filter)` | `search(clients, query, group_ids=['g'], config=config)` |

Pass `group_ids`, a scope, methods, and a reranker to `Graphiti.search`:

```python
from graphiti_core import Graphiti


async def search_graph(graphiti: Graphiti) -> None:
    results = await graphiti.search(
        'Which worker repaired the north roof?',
        group_ids=['migration-guide-example'],
        scope=['edges', 'nodes'],
        search_methods=['bm25', 'cosine_similarity'],
        reranker='rrf',
        limit=10,
    )
    _ = results.edges
```

`SearchResults` contains lists of records and reranker scores for each scope:

| Scope | Result records | Reranker scores |
| --- | --- | --- |
| Edges | `edges` | `edge_reranker_scores` |
| Nodes | `nodes` | `node_reranker_scores` |
| Episodes | `episodes` | `episode_reranker_scores` |
| Communities | `communities` | `community_reranker_scores` |

The supported methods and rerankers depend on the selected scope:

| Scope | Search methods | Rerankers |
| --- | --- | --- |
| Edges | `bm25`, `cosine_similarity`, `breadth_first_search` (`SearchMethod.bfs`) | `rrf`, `mmr`, `node_distance`, `episode_mentions`, `cross_encoder` |
| Nodes | `bm25`, `cosine_similarity`, `breadth_first_search` (`SearchMethod.bfs`) | `rrf`, `mmr`, `node_distance`, `episode_mentions`, `cross_encoder` |
| Episodes | `bm25` | `rrf`, `cross_encoder` |
| Communities | `bm25`, `cosine_similarity` | `rrf`, `mmr`, `cross_encoder` |

`SearchConfig` and its recipes remain available for per-layer settings. Recipes are frozen. Use `model_copy(update=...)` to change a recipe:

```python
from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF

search_config = EDGE_HYBRID_SEARCH_RRF.model_copy(update={'limit': 5})
```

The low-level `graphiti_core.search.search.search()` function remains available. Its parameters after `query` are keyword-only, including the required `group_ids` and `config`.

## Removed drivers and legacy interfaces

Graphiti 0.32.0 removed the Kuzu driver. If you migrate from an earlier version, use Neo4j, FalkorDB, Neptune, or Relate.

### Legacy driver interfaces

Graphiti 1.0 removes the legacy driver interfaces. These items are removed:

- `GraphDriver.search_interface`, `SearchInterface`, and `RelateSearchInterface`.
- `Neo4jSearchOperations`, `FalkorSearchOperations`, and `NeptuneSearchOperations`. Use `SearchOperations`.
- `GraphDriver.graph_operations_interface`, `GraphOperationsInterface` in `graphiti_core.driver.graph_operations.graph_operations`, and `RelateGraphOperationsInterface`.

A custom driver must implement the operations properties of `GraphDriver`, for example `entity_node_ops`, `search_ops`, and `graph_ops`. Graphiti calls these operations directly.

The `node_distance_reranker` and `episode_mentions_reranker` methods have been removed from driver operation classes. Import the functions from `graphiti_core.search.search_utils`.

The `build_node_search_filters` and `build_edge_search_filters` methods have been removed from driver operation classes. Pass `SearchFilters` to a search method.

The Relate driver now uses the arguments that the caller gives for these operations:

- `entity_node_ops.get_by_attribute_values` uses the labels that the caller gives. Before 1.0, Relate ignored the labels. Thus the identity-property lookup during ingestion found nodes of all entity types.
- `entity_node_ops.load_embeddings`, `community_node_ops.load_name_embedding`, and `entity_edge_ops.load_embeddings` use the `group_id` that the caller gives. Before 1.0, Relate used the `group_id` of the node or the edge.

## Removed deprecated methods and parameters

Graphiti 1.0 requires a driver at construction. The old `Graphiti(uri, user, password)` form is removed. Create a driver and pass it as `graph_driver`. Only `graph_driver` is positional. All other constructor parameters are keyword-only.

`llm_runtime` is the only LLM configuration parameter on `Graphiti`. The `llm_client` and `prompt_library` constructor parameters are removed. Graphiti creates a default `LLMRuntime` when you do not pass one. The `graphiti.llm_client` property remains a read-only alias of the runtime client.

The Graphiti core `SEMAPHORE_LIMIT` environment variable is removed. Set `max_coroutines` on `Graphiti` instead. The MCP server keeps its own `SEMAPHORE_LIMIT` setting and passes it to `Graphiti` as `max_coroutines`.

Graphiti no longer reads these environment variables:

- `USE_PARALLEL_RUNTIME`
- `ENTITY_INDEX_NAME`
- `EPISODE_INDEX_NAME`
- `COMMUNITY_INDEX_NAME`
- `ENTITY_EDGE_INDEX_NAME`
- The MCP `use_parallel_runtime` setting

`graphiti_core.utils.content_chunking` and its `CHUNK_*` variables are removed. Remove imports and settings for this module.

`LLMCache`, the `cache` argument on LLM clients, `_get_cache_key`, and cache span attributes are removed. Custom LLM clients must accept the keyword-only `model` argument on `_generate_response`. Custom `EmbedderClient` subclasses must implement `create_batch`. Neptune operation classes require a `NeptuneDriver`.

`GraphitiClients.llm_runtime` is required, and `GraphitiClients.prompt_library` is removed. `complete_prompt` always uses `LLMRuntime`.

`GroqClient` and the `graphiti-core[groq]` extra are removed. If your Groq endpoint supports the OpenAI API, use `OpenAIGenericClient`. Set its base URL, API key, and model in `LLMConfig`. Set `structured_output_mode='json_object'` when the endpoint requires JSON object output.

### Removed prompt APIs

These prompt API names are removed:

- `prompt_library`
- `PromptLibrary`
- `PromptLibraryImpl`
- `PROMPT_LIBRARY_IMPL`
- `VersionWrapper`
- `PromptTypeWrapper`
- `PromptLibraryWrapper`
- `PromptFunction`
- `PromptVersion`
- The per-module `Prompt`, `Versions`, and `versions` registries

These prompt functions are removed:

- `extract_nodes.classify_nodes`
- `extract_nodes.extract_summary`
- `dedupe_nodes.node`
- `dedupe_nodes.node_list`
- `summarize_nodes.summarize_context`
- Four `eval.*` prompts

Their fields in `LLMPromptOverrides` and `PromptRoutes` are also removed. The eval prompt now lives in `tests/evals/`.

`_build_falkor_fulltext_query` is removed. Use `build_falkor_fulltext_query`.

`summarize_saga` reads `saga_name`, `existing_summary`, and `episodes` directly. A missing key raises `KeyError`.

See [Removed helpers and parameters](#removed-helpers-and-parameters) for more removed names.

## New in 1.0

### CRUD updates and edge operations

`EntityNodeNamespace.update`, `EntityEdgeNamespace.update`, and `EpisodeNodeNamespace.update` update existing records by UUID and group ID. An `attributes` update replaces the full dictionary. An entity-node name change or an entity-edge fact change regenerates its embedding. Graphiti also regenerates an embedding when the stored embedding is missing.

`CommunityEdgeNamespace.save_bulk` saves multiple community edges. Every edge type has a `delete_by_group_id` method.

Each `delete_by_group_id` call deletes every edge of its type in the group. Call it only when you want to remove all of these edges.

```python
from graphiti_core import Graphiti
from graphiti_core.edges import CommunityEdge

GROUP_ID = 'migration-guide-example'


async def update_records(
    graphiti: Graphiti,
    entity_uuid: str,
    edge_uuid: str,
    episode_uuid: str,
    community_edges: list[CommunityEdge],
) -> None:
    await graphiti.nodes.entity.update(
        entity_uuid,
        group_id=GROUP_ID,
        name='Rin, certified roofer',
        attributes={'status': 'ready'},
    )
    await graphiti.edges.entity.update(
        edge_uuid,
        group_id=GROUP_ID,
        fact='Rin repaired the north roof.',
        attributes={'inspection': 'passed'},
    )
    await graphiti.nodes.episode.update(
        episode_uuid,
        group_id=GROUP_ID,
        metadata={'source': 'maintenance note'},
    )
    await graphiti.edges.community.save_bulk(community_edges)


async def delete_group_edges(graphiti: Graphiti) -> None:
    await graphiti.edges.entity.delete_by_group_id(GROUP_ID)
    await graphiti.edges.episodic.delete_by_group_id(GROUP_ID)
    await graphiti.edges.community.delete_by_group_id(GROUP_ID)
    await graphiti.edges.has_episode.delete_by_group_id(GROUP_ID)
    await graphiti.edges.next_episode.delete_by_group_id(GROUP_ID)
```

### Entity and edge type hierarchies

Declare a parent with `__parent_entity_type__` or `__parent_edge_type__`. Add every parent and child type to the corresponding type dictionary. Each hierarchy supports a maximum depth of four. Graphiti stores the full entity parent chain in the node labels, for example `['Entity', 'Person', 'Employee']`. Graphiti makes no subtype-classifier LLM calls when no type declares a parent.

```python
from datetime import datetime
from typing import ClassVar

from pydantic import BaseModel, Field

from graphiti_core import Graphiti


class Person(BaseModel):
    nickname: str | None = Field(default=None, description='Short name of the person')


class Employee(Person):
    __parent_entity_type__: ClassVar[str] = 'Person'
    role: str | None = Field(default=None, description='Role of the employee')


class Organization(BaseModel):
    industry: str | None = Field(default=None, description='Industry of the organization')


class Company(Organization):
    __parent_entity_type__: ClassVar[str] = 'Organization'


class RelatedTo(BaseModel):
    pass


class WorksFor(BaseModel):
    __parent_edge_type__: ClassVar[str] = 'RELATED_TO'


async def add_hierarchical_episode(graphiti: Graphiti, reference_time: datetime) -> None:
    entity_types: dict[str, type[BaseModel]] = {
        'Person': Person,
        'Employee': Employee,
        'Organization': Organization,
        'Company': Company,
    }
    edge_types: dict[str, type[BaseModel]] = {
        'RELATED_TO': RelatedTo,
        'WORKS_FOR': WorksFor,
    }
    await graphiti.add_episode(
        name='maintenance-note',
        episode_body='Rin works for Northstar Works.',
        source_description='maintenance note',
        reference_time=reference_time,
        entity_types=entity_types,
        edge_types=edge_types,
        edge_type_map={('Person', 'Organization'): ['RELATED_TO']},
        group_id='migration-guide-example',
    )
```

## Driver database selection

`GraphDriver.with_database()` has been removed. To use a different Neo4j database, pass `database=`
to the `Neo4jDriver` constructor.

`NeptuneDriver.session()` no longer accepts a `database` argument. Remove the argument from calls to this method.

## Driver operations

`GraphDriver` now requires all node, edge, search, and graph operation properties. A custom driver must implement each property.

The `graphiti_core.driver.operation_utils` module and these functions have been removed:

- `require_entity_node_ops`
- `require_community_node_ops`
- `require_entity_edge_ops`
- `require_episodic_edge_ops`
- `require_community_edge_ops`
- `require_episode_node_ops`
- `require_has_episode_edge_ops`
- `require_next_episode_edge_ops`
- `require_saga_node_ops`

Use the matching property on the driver, such as `driver.entity_node_ops`.

The `DEFAULT_SEARCH_OPERATIONS` and `DEFAULT_GRAPH_OPERATIONS` objects have been removed. Each driver must provide its own `search_ops` and `graph_ops` properties.

`GraphDriver.RELATE` is removed. Use `GraphProvider.RELATE`. Import `STOPWORDS` from `graphiti_core.driver.falkordb.fulltext`.

The `GraphDriver.build_fulltext_query` method replaces the methods on driver search-operation classes. Move custom implementations to the driver.

The `execute_query`, `close`, and `delete_all_indexes` methods of a custom driver must be asynchronous.

`INGESTION_INTERFACE_OPERATIONS` and `missing_ingestion_interface_operations` have been removed from `graphiti_core.utils.bulk_utils`.

`execute_write_with_timeout` has been removed. Call `await driver.execute_write(func, *args, timeout=...)` to set a write timeout.

## Community updates during ingestion

`Graphiti.add_episode` no longer accepts `update_communities`. The `update_community`, `determine_entity_community`, `label_propagation`, and `Neighbor` names in `graphiti_core.utils.maintenance.community_operations` have been removed. `label_propagation` and `Neighbor` are still available in `graphiti_core.driver.operations.graph_utils`. To update the communities, call `build_communities` after the ingestion:

```python
from graphiti_core import Graphiti


async def update_communities(graphiti: Graphiti) -> None:
    await graphiti.build_communities(group_ids=['my-group'])
```

`AddEpisodeResults.communities` and `AddEpisodeResults.community_edges` are always empty lists. The `add_memory` tool of the MCP server no longer accepts `update_communities`.

The parameters of `add_episode` after `uuid` move one position to the left. If you give these parameters by position, give them by keyword.

## Environment files

Graphiti does not load a `.env` file when you import `graphiti_core`. Before 1.0, the import loaded the `.env` file in the current directory into the process environment. If your application uses a `.env` file, load it before you create the Graphiti clients:

```python
from dotenv import load_dotenv

load_dotenv()
```

Graphiti continues to read its environment variables, for example `OPENAI_API_KEY`.

The `graphiti-core[neo4j-opensearch]` extra has been removed. Remove it from your dependency declaration.

## Removed search helpers

`graphiti_core.search.search_utils.get_episodes_by_mentions` has been removed. No Graphiti code called it.

## LLM and embedder defaults

`OpenAIGenericClient` and `OpenAIRerankerClient` use `gpt-6-luna` as their default model. Set `LLMConfig(model=...)` to use another model.

`GeminiClient` uses `gemini-3.6-flash` by default. `GeminiEmbedder` uses `gemini-embedding-001` by default. If you keep this new embedding default, embed your existing data again.

The OpenAI clients no longer classify model names that start with `o1` as reasoning models.

## Prompt libraries and maintenance clients

`ensure_prompt_library_wrapped` and `CHAT_PROMPT_MIGRATION_NOTE` have been removed. Pass a complete prompt library to `LLMRuntime`. Include `specs` and every required group. The required groups include `classify_entity_subtype` and `classify_edge_subtype`. Prompt functions must return `ChatPrompt(system=..., user=...)`. Do not return `list[Message]`.

These maintenance functions require `GraphitiClients` as the first argument:

- `summarize_pair`
- `generate_summary_description`
- `build_community`
- `build_communities`
- `resolve_extracted_edge`
- `_extract_entity_summaries_batch`

Use `clients.llm_client` in place of each separate `llm_client` argument. Use `clients.driver` in place of the separate `driver` argument to `build_communities`.

`get_extraction_language_instruction` no longer accepts `group_id`. Call it without arguments.

`ConcurrentIngestor.add_episode` and `add_episode_bulk` now require `identity_properties`. Pass `None` when you do not use identity properties.

`analyze_episode` and `analyze_bulk` no longer accept `config`.

## MCP transport

The MCP `sse` transport has been removed. Use `http` or `stdio`. The server validates the transport value when it loads the configuration. If the YAML file or an environment variable sets `transport` to `sse`, the server stops at startup, also when you give a `--transport` option. Change the value in the configuration to `http` or `stdio`.

## Removed helpers and parameters

Graphiti 1.0 removes these helpers and constants:

- `DEFAULT_PAGE_LIMIT`, `get_default_group_id`, and `SAGA_SUMMARY_MAX_EPISODE_BYTES`.
- `EdgesNotFoundError`, `GroupsEdgesNotFoundError`, and `GroupsNodesNotFoundError`.
- `ChangeSetRejected` and `GraphMaintenanceOperations.determine_entity_community`.
- `get_saga_node_save_bulk_query`, `get_episodic_edge_save_bulk_query`, `filter_existing_duplicate_of_edges`, and `concatenate_timeline`.
- `hybrid_node_search`, `get_relevant_nodes`, `get_relevant_edges`, and `get_edge_invalidation_candidates`.
- `get_episodic_edge_from_record`, `get_community_edge_from_record`, `get_has_episode_edge_from_record`, and `get_next_episode_edge_from_record`.
- `HAS_EPISODE_EDGE_SAVE_BULK`, `NEXT_EPISODE_EDGE_SAVE_BULK`, and `graphiti_core.driver.fulltext.build_fulltext_query`.
- `PropertyFilter`, `SearchFilters.property_filters`, and `cypher_to_opensearch_operator`. Use the supported `SearchFilters` fields.
- `format_edge_date_range` in `graphiti_core.search.search_helpers` and `generate_embedding` in `graphiti_core.llm_client.utils`.
- `FalkorDriver.sanitize`. Use `sanitize_falkor_fulltext_query` from `graphiti_core.driver.falkordb.fulltext` for full-text queries.
- `FalkorDriver.convert_datetimes_to_strings`. Import `convert_datetimes_to_strings` from `graphiti_core.utils.datetime_utils`.
- The `has_aoss` argument of node query builders in `graphiti_core.models.nodes.node_db_queries`.
- The `has_aoss` argument of edge query builders in `graphiti_core.models.edges.edge_db_queries`.
- The `graphiti_core.migrations` package.
- `AnthropicModel`. The `AnthropicClient.model` field now uses `str`.
- The decision helpers and rule constants moved to `graphiti_core.llm_client.decision_prompts`. Do not import them from `graphiti_core.llm_client.jev_client`.
  - The names include `CON_RULES`, `DUP_RULES`, `NODE_NONE`, `NODE_RULES`, and `RULES_HEADER`.
  - The names also include `assemble_edge_answers`, `assemble_node_answers`, `edge_e2`, `jev_prompt_overrides`, `node_n6`, `parse_list`, `shrink_state`, and `tag`.
- The `calculate_cosine_similarity` re-export from `graphiti_core.search.search_utils`. Import it from `graphiti_core.search.search_utils_helpers`.
- The `batch_size` argument of `RelateSearchOperations.get_embeddings_for_nodes` and `RelateSearchOperations.get_embeddings_for_edges`.
- The `limit` argument of `get_nodes_query` and `get_relationships_query`.
- The `existing_edges_override` argument of `resolve_extracted_edges`.
- The first parameter of each `SearchOperations` method is now named `driver`. Change keyword calls from `executor=` to `driver=`.
- The BFS parameters of `RelateSearchOperations` are now named `bfs_origin_node_uuids` and `bfs_max_depth`.

`LLMClient.generate_response` and its overrides no longer take `group_id`. Remove the argument from custom clients and calls.

`GraphitiClients.complete_prompt` and `generate_prompt_response` no longer take `group_id`. Remove the argument from calls.

`GLiNER2Client` always passes `model` to the wrapped client. The `generate_response` method of a wrapped custom client must accept a `model` argument.

`GLiNER2Client` now requires the `llm_client` keyword argument.

Pass `GraphitiClients` to `generate_prompt_response` and `resolve_prompt_messages`. The prompt helpers no longer use a default prompt library. `GeneratePromptResponseKwargs` has been removed.

Remove imports and calls to these names. Use explicit group IDs instead of `get_default_group_id`. A change-set hook can raise any exception. The graph maintenance API has no replacement for `determine_entity_community`.

No driver defines `fulltext_syntax`. `GraphDriverSession.provider` is removed.

Neptune no longer defines `_delete_all_data`. Call `driver.graph_ops.clear_data(driver)` to clear data.

The Relate driver accepts one query string in `RelateDriverSession.run` and `RelateDriver.execute_query`. The Relate session no longer defines `query_timeout_ms`. Remove `provider` from calls to `get_entity_node_from_record` and `get_entity_edge_from_record`.

Remove `batch_size` from `save_bulk` and `load_embeddings_bulk`. Keep `batch_size` on delete methods. Remove `search_filter` from `episode_fulltext_search`. Remove `wait` from `admit_episode` and `admit_bulk`.

`extract_nodes_and_edges` no longer accepts `timeline`. Remove `default_max_length` from `cap_string_attributes` and `apply_capped_attributes`. The public `extract_attributes_from_nodes` function no longer accepts `should_summarize_node`, `skip_fact_appending`, `include_type_descriptions`, or `skip_attribute_extraction`. Call `to_prompt_json(data)` with one argument.

`resolve_nodes_with_candidates`, `extract_attributes_only_from_nodes`, and `extract_attributes_from_nodes` now require the `episode` and `previous_episodes` arguments. Pass `None` when no episode context is available.

`edge_similarity_search` no longer accepts `source_node_uuid` or `target_node_uuid`. Set `SearchFilters.edge_source_node_uuids` and `SearchFilters.edge_target_node_uuids` instead.

## MCP server and REST server groups

The MCP server and the REST server do not use a default group. Each tool and each route that reads or changes graph data needs an explicit group.

### Removed MCP settings

The MCP config no longer reads these fields:

- `llm.providers.openai.organization_id`
- `llm.providers.azure_openai.api_version`, `deployment_name`, and `use_azure_ad`
- `llm.providers.anthropic.api_url` and `max_retries`
- `llm.providers.gemini.project_id` and `location`
- `embedder.providers.voyage.api_url` and `model`
- `graphiti.episode_id_prefix` and `user_id`

Remove these fields from YAML and environment-based configuration.

The `--user-id` and `--small-model` options, the `mcp-server[azure]` extra, and the `create_azure_credential_token_provider` helper have been removed.

MCP server:

- The `graphiti.group_id` config key, the `--group-id` option, and the `GRAPHITI_GROUP_ID` environment variable have been removed. Put the group in each tool call.
- `add_memory`, `add_triplet`, `get_entity_edge`, `delete_entity_edge`, `delete_episode`, `get_episode_entities`, and `summarize_saga` need `group_id`.
- `search_nodes`, `search_memory_facts`, `get_episodes`, `build_communities`, and `clear_graph` need `group_ids`. A single string is accepted as one group.
- A call without the group fails validation. An empty group or an empty list returns an error.

REST server:

- `GET /entity-edge/{uuid}`, `DELETE /entity-edge/{uuid}`, and `DELETE /episode/{uuid}` need the `group_id` query parameter, for example `DELETE /episode/<uuid>?group_id=my-group`.
- `POST /search` needs a `group_ids` list with at least one group ID.
- `POST /clear` continues to clear the whole database on Neo4j. On FalkorDB, `POST /clear` clears only the configured graph (`FALKORDB_DATABASE`). Each group has a separate FalkorDB graph, so use `DELETE /group/{group_id}` to delete the data of a group.
- `DELETE /group/{group_id}` deletes only the data that has this group ID. On FalkorDB, it does not delete data from Graphiti 0.x that is still in the configured graph. Move that data to its group graph before you upgrade.
