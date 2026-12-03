# Graphiti 1.0 migration

## Driver database selection

`GraphDriver.with_database()` has been removed. To use a different Neo4j database, pass `database=`
to the `Neo4jDriver` constructor.

## Legacy driver interfaces

Graphiti 1.0 removes the legacy driver interfaces. These items are removed:

- `GraphDriver.search_interface` and the `SearchInterface` classes.
- `GraphDriver.graph_operations_interface`, `GraphOperationsInterface` in `graphiti_core.driver.graph_operations.graph_operations`, and `RelateGraphOperationsInterface`.

A custom driver must implement the operations properties of `GraphDriver`, for example `entity_node_ops`, `search_ops`, and `graph_ops`. Graphiti calls these operations directly.

The Relate driver now uses the arguments that the caller gives for these operations:

- `entity_node_ops.get_by_attribute_values` uses the labels that the caller gives. Before 1.0, Relate ignored the labels. Thus the identity-property lookup during ingestion found nodes of all entity types.
- `entity_node_ops.load_embeddings`, `community_node_ops.load_name_embedding`, and `entity_edge_ops.load_embeddings` use the `group_id` that the caller gives. Before 1.0, Relate used the `group_id` of the node or the edge.

## Community updates during ingestion

`Graphiti.add_episode` no longer accepts `update_communities`. The `update_community`, `determine_entity_community`, `label_propagation`, and `Neighbor` names in `graphiti_core.utils.maintenance.community_operations` have been removed. `label_propagation` and `Neighbor` are still available in `graphiti_core.driver.operations.graph_utils`. To update the communities, call `build_communities` after the ingestion:

```python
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

## Removed search helpers

`graphiti_core.search.search_utils.get_episodes_by_mentions` has been removed. No Graphiti code called it.

## OpenAI client defaults

`OpenAIGenericClient` and `OpenAIRerankerClient` use `gpt-6-luna` as their default model. Set `LLMConfig(model=...)` to use another model.
