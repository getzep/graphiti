# graph-service

Graph service is a fast api server implementing the [graphiti](https://github.com/getzep/graphiti) package.

> **Security:** This server is a reference implementation. Do not use the server as a production deployment. The server has no authentication, no authorization, and no prompt-injection protection. These omissions are intentional. Any caller can read, change, or delete all graph data. Do not expose the server to an untrusted network. For production options, see [Reference MCP and REST servers](../README.md#reference-mcp-and-rest-servers). For the security scope, see the [security policy scope](../SECURITY.md#scope).

To expose the server on all interfaces, run Uvicorn with `--host 0.0.0.0` or change the host-side port mapping in
Docker Compose; the server has no authentication.

## Container Releases

The FastAPI server container is automatically built and published to Docker Hub when a `v*.*.*` tag is pushed (the same tags that publish `graphiti-core` to PyPI).

**Image:** `zepai/graphiti`

**Available tags:**
- `latest` - Latest stable release
- `0.30.2` - Specific version (matches graphiti-core version)

**Platforms:** linux/amd64, linux/arm64

The automated release workflow:
1. Triggers on `v*.*.*` tag pushes (and can be run manually via `workflow_dispatch`)
2. Waits for that `graphiti-core` version to be available on PyPI
3. Builds multi-platform Docker image
4. Tags with version number and `latest`
5. Pushes to Docker Hub

Only stable releases are built automatically (pre-release versions are skipped).

## Running Instructions

1. Ensure you have Docker and Docker Compose installed on your system.

2. Add `zepai/graphiti:latest` to your service setup

3. Set these environment variables in `.env` or in the service environment:

   - `OPENAI_API_KEY`: Required API key.
   - `OPENAI_BASE_URL`: Optional OpenAI-compatible API URL.
   - `MODEL_NAME`: Optional LLM model name.
   - `NEO4J_URI`: Optional Neo4j connection URI.
   - `NEO4J_USER`: Optional Neo4j username.
   - `NEO4J_PASSWORD`: Optional Neo4j password.
   - `FALKORDB_HOST`: Optional FalkorDB host.
   - `FALKORDB_PORT`: Optional FalkorDB port.
   - `FALKORDB_DATABASE`: Optional FalkorDB database name.
   - `DB_BACKEND`: Database backend. The default is `neo4j`.

4. This service depends on having access to a neo4j instance, you may wish to add a neo4j image to your service setup as well. Or you may wish to use neo4j cloud or a desktop version if running this locally.

   An example of docker compose setup may look like this:

   ```yaml
   services:
     graph:
       image: zepai/graphiti:latest
       ports:
         - "127.0.0.1:8000:8000"
       environment:
         - OPENAI_API_KEY=${OPENAI_API_KEY}
         - NEO4J_URI=bolt://neo4j:7687
         - NEO4J_USER=${NEO4J_USER}
         - NEO4J_PASSWORD=${NEO4J_PASSWORD}
     neo4j:
       image: neo4j:5.26
       ports:
         - "127.0.0.1:7474:7474"
         - "127.0.0.1:7687:7687"
       volumes:
         - neo4j_data:/data
       environment:
         - NEO4J_AUTH=${NEO4J_USER}/${NEO4J_PASSWORD}

   volumes:
     neo4j_data:
   ```

5. Once you start the service, it will be available at `http://localhost:8000` (or the port you have specified in the docker compose file).

6. You may access the swagger docs at `http://localhost:8000/docs`. You may also access redocs at `http://localhost:8000/redoc`.

7. You may also access the neo4j browser at `http://localhost:7474` (the port depends on the neo4j instance you are using).

## Routes

Pass a group ID on each route that reads or changes group data. On Neo4j, `POST /clear` clears the
whole database. On FalkorDB, each group has a separate graph, and `POST /clear` clears only the
configured graph (`FALKORDB_DATABASE`). Use `DELETE /group/{group_id}` to delete the data of a group.

| Method and route | Group parameter |
| --- | --- |
| `POST /messages` | `group_id` in the request body |
| `POST /entity-node` | `group_id` in the request body |
| `GET /entity-edge/{uuid}` | Required `group_id` query parameter |
| `DELETE /entity-edge/{uuid}` | Required `group_id` query parameter |
| `DELETE /episode/{uuid}` | Required `group_id` query parameter |
| `GET /episodes/{group_id}` | `group_id` in the path |
| `POST /search` | Required, non-empty `group_ids` list in the request body |
| `POST /get-memory` | `group_id` in the request body |
| `POST /clear` | No group parameter; clears the whole Neo4j database or the configured FalkorDB graph |
| `DELETE /group/{group_id}` | `group_id` in the path |

The search routes return facts from the `edges` field of Graphiti search results.