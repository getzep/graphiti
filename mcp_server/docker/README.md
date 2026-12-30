# Docker Deployment for Graphiti MCP Server

This directory contains Docker Compose configurations for running the Graphiti MCP server with graph database backends: FalkorDB (combined image) and Neo4j.

## Quick Start

```bash
# Default configuration (FalkorDB combined image)
docker-compose up

# Neo4j (separate containers)
docker-compose -f docker-compose-neo4j.yml up
```

## Environment Variables

Create a `.env` file in this directory with your API keys:

```bash
# Required
OPENAI_API_KEY=your-api-key-here

# Optional
SEMAPHORE_LIMIT=10

# Database-specific variables (see database sections below)
```

## Database Configurations

### FalkorDB (Combined Image)

**File:** `docker-compose.yml` (default)

The default configuration uses a combined Docker image that bundles both FalkorDB and the MCP server together for simplified deployment.

#### Configuration

```bash
# Environment variables
FALKORDB_URI=redis://localhost:6379  # Connection URI (services run in same container)
FALKORDB_PASSWORD=  # Password (default: empty)
FALKORDB_DATABASE=default_db  # Database name (default: default_db)
```

#### Accessing Services

- **FalkorDB (Redis):** redis://localhost:6379
- **FalkorDB Web UI:** http://localhost:3000
- **MCP Server:** http://localhost:8000

#### Data Management

**Upgrading from the old Compose layout**

Compose uses the [project name](https://docs.docker.com/compose/how-tos/project-name/) to prefix named volumes.
When the Compose file moved from `mcp_server/` to `mcp_server/docker/`, the default changed from
`mcp_server_falkordb_data` to `docker_falkordb_data`. An empty database after upgrading may mean
the new container mounted a different volume. A custom project name changes the prefix again.

Run these checks from `mcp_server/docker/` before writing to either database. Use the same project
name and Compose options you used to start the service.

```bash
docker volume ls --filter label=com.docker.compose.volume=falkordb_data
docker compose config --format json | \
  python3 -c 'import json, sys; print(json.load(sys.stdin)["volumes"]["falkordb_data"]["name"])'
# If the container already exists, check what it actually mounted.
container=$(docker compose ps -aq graphiti-falkordb)
if [ -n "$container" ]; then
  docker inspect --format '{{range .Mounts}}{{println .Name .Destination}}{{end}}' "$container"
fi
```

Check the volume mounted at `/var/lib/falkordb/data`. Older images used `/data`. If you need the
old database, stop both stacks, back up the original volume and verify its contents and compatibility
before starting a new container against it. To reuse the old default project, repeat the volume
name check with `docker compose -p mcp_server config --format json` in the pipeline. Once it matches, use
`docker compose -p mcp_server up -d` and keep using that project name for subsequent commands.
Never run two database containers against the same volume or use `down -v` during migration.

**Backup**

Set `VOLUME` to the verified name, then stop the database that uses it. Check that the volume
exists before mounting it, since Docker can create an empty volume for a mistyped name.
Use a new backup directory for each run. Keep the printed archive path for the restore step.

```bash
docker volume inspect "${VOLUME:?Set VOLUME to the verified volume name}" &&
  BACKUP_DIR=$(mktemp -d "$PWD/$VOLUME.XXXXXX") &&
  ARCHIVE="$BACKUP_DIR/backup.tar.gz" &&
  docker run --rm -v "$VOLUME:/data:ro" alpine tar czf - -C /data . > "$ARCHIVE" &&
  printf 'Backup saved to %s\n' "$ARCHIVE"
```

**Restore**

Choose a new, unused Compose project name. Create its container without starting it, then
restore into its volume only if empty. Set `ARCHIVE` to the saved path if using a new shell.

```bash
RESTORE_PROJECT=graphiti_restore
test -s "${ARCHIVE:?Set ARCHIVE to the backup path}" &&
  docker compose -p "$RESTORE_PROJECT" create --no-recreate graphiti-falkordb &&
  RESTORE_VOLUME="${RESTORE_PROJECT}_falkordb_data" &&
  docker volume inspect "$RESTORE_VOLUME" &&
  docker run --rm -i -v "$RESTORE_VOLUME:/data" alpine sh -ec '
    contents=$(ls -A /data)
    test -z "$contents" || { echo "Destination is not empty" >&2; exit 1; }
    tar xzf - -C /data
  ' < "$ARCHIVE"
```

Only after the restore succeeds, with the other stacks stopped to free the ports, run
`docker compose -p "$RESTORE_PROJECT" up -d`. Verify the expected graphs in FalkorDB before
retiring the old project. Keep the original volume and backup until verification is complete.

**Clear Data**

To start fresh without deleting existing data, stop the current stack and choose a new, unused
project name, for example `docker compose -p graphiti_fresh up -d`.

**Persistence (AOF):**

FalkorDB runs with the Redis append-only file (AOF) enabled, so a hard stop
(crash, `docker kill`, host reboot) loses at most about one second of writes.

- Combined image: a volume created by an older image holds only `dump.rdb`. On
  first start the image loads that RDB without AOF, then enables AOF at runtime,
  so the existing data carries over. Back up the volume before upgrading. If
  a rewrite was interrupted and the AOF has no base, restore the backup before retrying.
- Two containers (`docker-compose-falkordb.yml`) and the repo-root
  `docker-compose.yml`: these use the stock `falkordb/falkordb` image, which
  ignores `dump.rdb` when it starts with AOF on and comes up empty. Startup stops before
  this can happen, even with custom server flags. For snapshot-only startup, keep AOF off
  and specify the original snapshot name with `--dbfilename` if necessary. Back up the volume.
  With a snapshot present, Compose refuses external Redis configuration files
  and `--include` because they can override the persistence mode and paths.
  Supply the equivalent server options directly in `REDIS_ARGS`.
  If the volume already has an AOF, keep its original `--appenddirname` and
  `--appendfilename` settings. Verify the paths before recovery. The snapshot
  can be older than the log. Use the following procedure only for a volume
  that contains the default `dump.rdb` and has no AOF.
  If you already upgraded a snapshot-only volume, start only the database with
  `REDIS_ARGS= docker compose -f docker-compose-falkordb.yml up -d falkordb`
  and verify the data. For the root layout, substitute `docker-compose.yml` for
  the file name. Enable AOF on the running database and wait
  for the rewrite to finish (add `-a <password>` if `FALKORDB_PASSWORD` is set):
  ```bash
  docker compose -f docker-compose-falkordb.yml exec falkordb redis-cli config set appendonly yes
  docker compose -f docker-compose-falkordb.yml exec falkordb redis-cli info persistence | grep -E "aof_rewrite_|aof_last_bgrewrite_status"
  # wait for in_progress and scheduled to be 0 and last status ok, then recreate without REDIS_ARGS
  ```
- To turn AOF off in those two layouts, run Compose with `REDIS_ARGS=` (set but empty).

#### Gotchas
- Both FalkorDB and MCP server run in the same container
- FalkorDB uses Redis persistence: AOF, plus RDB snapshots (see Persistence above)
- Default configuration has no password - add one for production
- Health check only monitors FalkorDB; MCP server startup visible in logs

See [README-falkordb-combined.md](README-falkordb-combined.md) for detailed information about the combined image.

### Neo4j

**File:** `docker-compose-neo4j.yml`

Neo4j runs as a separate container service with its own web interface.

#### Configuration

```bash
# Environment variables
NEO4J_URI=bolt://neo4j:7687  # Connection URI (default: bolt://neo4j:7687)
NEO4J_USER=neo4j  # Username (default: neo4j)
NEO4J_PASSWORD=demodemo  # Password (default: demodemo)
NEO4J_DATABASE=neo4j  # Database name (default: neo4j)
```

#### Accessing Neo4j

- **Web Interface:** http://localhost:7474
- **Bolt Protocol:** bolt://localhost:7687
- **MCP Server:** http://localhost:8000

Default credentials: `neo4j` / `demodemo`

#### Data Management

**Backup:**
```bash
# Backup both data and logs volumes
docker run --rm -v docker_neo4j_data:/data -v $(pwd):/backup alpine \
  tar czf /backup/neo4j-data-backup.tar.gz -C /data .
docker run --rm -v docker_neo4j_logs:/logs -v $(pwd):/backup alpine \
  tar czf /backup/neo4j-logs-backup.tar.gz -C /logs .
```

**Restore:**
```bash
# Restore both volumes
docker run --rm -v docker_neo4j_data:/data -v $(pwd):/backup alpine \
  tar xzf /backup/neo4j-data-backup.tar.gz -C /data
docker run --rm -v docker_neo4j_logs:/logs -v $(pwd):/backup alpine \
  tar xzf /backup/neo4j-logs-backup.tar.gz -C /logs
```

**Clear Data:**
```bash
docker-compose -f docker-compose-neo4j.yml down
docker volume rm docker_neo4j_data docker_neo4j_logs
docker-compose -f docker-compose-neo4j.yml up
```

#### Gotchas
- Neo4j takes 30+ seconds to start up - wait for the health check
- The web interface requires authentication even for local access
- Memory heap is configured for 512MB initial, 1GB max
- Page cache is set to 512MB

## Switching Between Databases

To switch from FalkorDB to Neo4j (or vice versa):

1. **Stop current setup:**
   ```bash
   docker-compose down  # Stop FalkorDB combined image
   # or
   docker-compose -f docker-compose-neo4j.yml down  # Stop Neo4j
   ```

2. **Start new database:**
   ```bash
   docker-compose up  # Start FalkorDB combined image
   # or
   docker-compose -f docker-compose-neo4j.yml up  # Start Neo4j
   ```

Note: Data is not automatically migrated between different database types. You'll need to export from one and import to another using the MCP API.

## Troubleshooting

### Port Conflicts

If port 8000 is already in use:
```bash
# Find what's using the port
lsof -i :8000

# Change the port in docker-compose.yml
# Under ports section: "8001:8000"
```

### Container Won't Start

1. Check logs:
   ```bash
   docker-compose logs graphiti-mcp
   ```

2. Verify `.env` file exists and contains valid API keys:
   ```bash
   cat .env | grep API_KEY
   ```

3. Ensure Docker has enough resources allocated

### Database Connection Issues

**FalkorDB:**
- Test Redis connectivity: `docker compose exec graphiti-falkordb redis-cli ping`
- Check FalkorDB logs: `docker compose logs graphiti-falkordb`
- Verify both services started: Look for "FalkorDB is ready!" and "Starting MCP server..." in logs

**Neo4j:**
- Wait for health check to pass (can take 30+ seconds)
- Check Neo4j logs: `docker-compose -f docker-compose-neo4j.yml logs neo4j`
- Verify credentials match environment variables

**FalkorDB:**
- Test Redis connectivity: `redis-cli -h localhost ping`

### Data Not Persisting

1. List available volumes with `docker volume ls`.

2. For FalkorDB, [compare the configured and mounted volumes](#data-management), especially after an upgrade.

3. Ensure proper shutdown:
   ```bash
   docker-compose down  # Not docker-compose down -v (which removes volumes)
   ```

### Performance Issues

**FalkorDB:**
- Adjust `SEMAPHORE_LIMIT` environment variable
- Monitor with: `docker stats graphiti-falkordb`
- Check Redis memory: `docker compose exec graphiti-falkordb redis-cli info memory`

**Neo4j:**
- Increase heap memory in docker-compose-neo4j.yml
- Adjust page cache size based on data size
- Check query performance in Neo4j browser

## Docker Resources

### Volumes

Each database configuration uses named volumes for data persistence:
- FalkorDB (combined): `falkordb_data`
- Neo4j: `neo4j_data`, `neo4j_logs`

### Networks

All configurations use the default bridge network. Services communicate using container names as hostnames.

### Resource Limits

No resource limits are set by default. To add limits, modify the docker-compose file:

```yaml
services:
  graphiti-mcp:
    deploy:
      resources:
        limits:
          cpus: '2.0'
          memory: 1G
```

## Configuration Files

Each database has a dedicated configuration file in `../config/`:
- `config-docker-falkordb-combined.yaml` - FalkorDB combined image configuration
- `config-docker-neo4j.yaml` - Neo4j configuration

These files are mounted read-only into the container at `/app/mcp/config/config.yaml` (for combined image) or `/app/config/config.yaml` (for Neo4j).