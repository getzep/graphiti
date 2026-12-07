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

`execute_write_with_timeout` has been removed. Call `await driver.execute_write(func, *args, timeout=...)` to set a write timeout.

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
- The `calculate_cosine_similarity` re-export from `graphiti_core.search.search_utils`. Import it from `graphiti_core.search.search_utils_helpers`.
- The `batch_size` argument of `RelateSearchOperations.get_embeddings_for_nodes` and `RelateSearchOperations.get_embeddings_for_edges`.
- The `executor` parameter of `SearchOperations.get_node_distance_records`, `get_episode_mention_counts`, and `get_embeddings_for_communities` is now named `driver`. Update keyword calls to use `driver`.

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

`extract_nodes_and_edges` no longer accepts `timeline`. Remove `default_max_length` from `cap_string_attributes` and `apply_capped_attributes`. The public `extract_attributes_from_nodes` function no longer accepts `should_summarize_node`, `skip_fact_appending`, or `include_type_descriptions`. Call `to_prompt_json(data)` with one argument.

`resolve_nodes_with_candidates`, `extract_attributes_only_from_nodes`, and `extract_attributes_from_nodes` now require the `episode` and `previous_episodes` arguments. Pass `None` when no episode context is available.

`edge_similarity_search` no longer accepts `source_node_uuid` or `target_node_uuid`. Set `SearchFilters.edge_source_node_uuids` and `SearchFilters.edge_target_node_uuids` instead.

## MCP server and REST server groups

The MCP server and the REST server do not use a default group. Each tool and each route that reads or changes graph data needs an explicit group.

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
