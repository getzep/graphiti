# LLM prompt for a Graphiti 1.0 migration

Give this prompt to a coding agent that can read and change your repository and run commands in it. The agent will move your code from `graphiti-core` 0.x to 1.0. Paste the full prompt. Do not remove steps.

````text
You are a coding agent. Migrate the code in this repository from graphiti-core 0.x to graphiti-core 1.0.

Use MIGRATION.md from the graphiti-core 1.0 release as the only reference for the API changes:
https://github.com/getzep/graphiti/blob/main/MIGRATION.md
If you cannot open the URL, find MIGRATION.md in the installed graphiti-core source, or ask the user for the file. Do not guess an API change from memory.

Rules:
- Change only the calls that MIGRATION.md describes. Do not refactor other code.
- Do not change the behavior of the application. If a 1.0 change forces a behavior change, stop and report it to the user before you change the code.
- Do not invent a group ID. When code used the 0.x default group (no group_id, group_id=None, or group_id=''), ask the user which group ID to use. Use one constant for that value, not a string literal at each call.
- Do not delete data and do not run a data migration query. Report the query from MIGRATION.md to the user instead.

Steps:
1. Find the graphiti-core version requirement (pyproject.toml, requirements*.txt, setup.cfg, setup.py, Pipfile, or a lock file). Change it to graphiti-core>=1.0.0,<2. Install the dependencies again.
2. Make an inventory. Search the code, the tests, the notebooks, and the documentation for each of these:
   - `.search(`, `.search_(`, `._search(`, `SearchConfig`, the search config recipes (names such as `EDGE_HYBRID_SEARCH_RRF` or `NODE_HYBRID_SEARCH_RRF`), and the enums `EdgeSearchMethod`, `NodeSearchMethod`, `EpisodeSearchMethod`, `CommunitySearchMethod`, `EdgeReranker`, `NodeReranker`, `EpisodeReranker`, and `CommunityReranker`.
   - The database methods on model classes: `.save(driver`, `.delete(driver`, `.get_by_uuid(`, `.get_by_uuids(`, `.get_by_group_ids(`, `.get_by_names(`, `.get_by_node_uuid(`, `.get_between_nodes(`, `.get_by_entity_node_uuid(`, `.get_by_attribute_values(`, `.delete_by_group_id(`, `.delete_by_uuids(`, `.load_name_embedding(`, and `.load_fact_embedding(`, on `EntityNode`, `EpisodicNode`, `CommunityNode`, `SagaNode`, `EntityEdge`, `EpisodicEdge`, `CommunityEdge`, `HasEpisodeEdge`, and `NextEpisodeEdge`.
   - Each call to `add_episode`, `add_episode_bulk`, `retrieve_episodes`, `build_communities`, `remove_episode`, `get_nodes_and_edges_by_episode`, `summarize_saga`, and `add_triplet`.
   - Each other name that MIGRATION.md lists as removed or renamed.
   Write the inventory as a list of file:line entries before you change code.
3. For each entry, find the matching section in MIGRATION.md and make the change in that section. Examples:
   - `results = await graphiti.search(query)` becomes `results = (await graphiti.search(query, group_ids=[GROUP_ID])).edges`.
   - `await graphiti.search_(query, config=NODE_HYBRID_SEARCH_RRF)` becomes `await graphiti.search(query, group_ids=[GROUP_ID], scope='nodes')`.
   - `await EntityNode.get_by_uuid(driver, uuid)` becomes `await graphiti.nodes.entity.get_by_uuid(uuid, group_id=GROUP_ID)`.
   - `await edge.save(driver)` becomes `await graphiti.edges.entity.save(edge)`.
   - `RECIPE.limit = 5` becomes `RECIPE.model_copy(update={'limit': 5})`.
   If code has no `Graphiti` instance where it calls a model database method, pass the instance in or use the driver operations that MIGRATION.md names. Do not create a second `Graphiti` instance for this.
4. Give each call that reads or writes graph data the group that the 0.x code used. Pass group arguments by keyword.
5. If the code defines a custom driver, a custom LLM client, or a custom prompt library, apply the MIGRATION.md sections for these.
6. Verify:
   - Run the type checker of the project (for example pyright or mypy), the linter, and the tests. Fix each failure that the migration caused.
   - Search again for each pattern from step 2. Each remaining match must be a 1.0 call.
   - If the project has examples or scripts, run the type checker on them to find import errors. Import a module (`python -c "import <module>"`) only if the module runs no program code at import time. Do not run a script, and do not start a script with `--help`. A script can connect to a database and delete data.
7. Report to the user:
   - The files that you changed, with one line for each change type.
   - The group ID decisions that you need from the user, or that the user gave.
   - Each data migration that MIGRATION.md gives for the database of the project, for example the query for records with an empty group ID. Do not run it.
   - Each check from step 6 and its result.
   - Each item that you did not migrate, and the reason.
````
