#!/usr/bin/env bash
# Run with Docker Compose v2. Each layout gets its own disposable volume.
set -euo pipefail
cd "$(dirname "$0")/.."
unset REDIS_ARGS FALKORDB_PASSWORD
export BROWSER=0

for layout in docker-compose.yml mcp_server/docker/docker-compose-falkordb.yml; do
    project="snapshot-test-$$-$RANDOM"
    compose() { docker compose -p "$project" -f "$layout" --profile falkordb "$@"; }
    cleanup() {
        docker rm -f "$project" >/dev/null 2>&1 || true
        compose down -v
    }
    trap cleanup EXIT

    start() {
        compose run -d --name "$project" falkordb
        for attempt in {1..30}; do
            if [[ $(docker exec "$project" redis-cli ping 2>/dev/null) == PONG ]]; then
                return
            fi
            [[ $(docker inspect -f '{{.State.Running}}' "$project") == true ]] || break
            sleep 1
        done
        docker logs "$project"
        exit 1
    }

    REDIS_ARGS= start
    docker exec "$project" sh -c 'echo "appendonly yes" > data/upgrade.conf'
    docker exec "$project" redis-cli -e set marker snapshot
    docker exec "$project" redis-cli -e save
    docker rm -f "$project"

    # The default startup must stop before Redis can replace the snapshot.
    for args in "--appendonly yes" "--appendonly yes --appendfsync always" \
        "--appendonly yes --dbfilename graph.rdb" \
        "/var/lib/falkordb/data/upgrade.conf" "--include /var/lib/falkordb/data/upgrade.conf"; do
        REDIS_ARGS="$args" compose run -d --name "$project" falkordb
        [[ $(timeout 10 docker wait "$project") == 1 ]]
        docker logs "$project" 2>&1 | grep 'Snapshot without an AOF base'
        docker rm "$project"
    done

    REDIS_ARGS= start
    [[ $(docker exec "$project" redis-cli get marker) == snapshot ]]
    docker exec "$project" redis-cli -e config set appendonly yes
    for attempt in {1..30}; do
        if docker exec "$project" grep -q ' type b$' data/appendonlydir/appendonly.aof.manifest; then
            break
        fi
        sleep 1
    done
    docker stop "$project"
    docker rm "$project"
    start
    [[ $(docker exec "$project" redis-cli get marker) == snapshot ]]
    cleanup

    # Keep custom snapshot settings when AOF is explicitly disabled.
    export REDIS_ARGS="--appendonly no --dbfilename graph.rdb"
    start
    docker exec "$project" redis-cli -e set marker custom
    docker exec "$project" redis-cli -e save
    docker rm -f "$project"
    start
    [[ $(docker exec "$project" redis-cli get marker) == custom ]]
    cleanup

    # The AOF can contain writes newer than the last snapshot.
    export REDIS_ARGS="--appendonly yes --appenddirname custom-aof --appendfilename custom.aof --appendfsync always"
    start
    docker exec "$project" redis-cli -e set marker snapshot
    docker exec "$project" redis-cli -e save
    docker exec "$project" redis-cli -e set marker newer
    docker rm -f "$project"
    start
    [[ $(docker exec "$project" redis-cli get marker) == newer ]]
    unset REDIS_ARGS
    cleanup
    trap - EXIT
done
