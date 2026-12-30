# syntax=docker/dockerfile:1
# The image adds a uv-managed Python and the MCP environment to the FalkorDB image.
# It does not run apt, because FalkorDB removes perl, which apt package scripts need.

FROM falkordb/falkordb:latest

# Copy uv into the image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Configure uv for optimal Docker usage
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PYTHON=3.13

# Download the uv-managed CPython build, not a registry package.
RUN uv python install 3.13

# Install Socket Firewall (sfw) for dependency fetches when SOCKET_API_KEY is
# provided as a BuildKit secret. Community builds without the secret fall back
# to direct installs.
ARG TARGETARCH
RUN set -eux; \
    case "${TARGETARCH:-amd64}" in \
      amd64) SFW_ARCH=x86_64 ;; \
      arm64) SFW_ARCH=arm64 ;; \
      *) echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    sfw_url="https://github.com/SocketDev/firewall-release/releases/latest/download/sfw-linux-${SFW_ARCH}"; \
    for attempt in 1 2 3; do \
      "$(uv python find 3.13)" -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$sfw_url" /usr/local/bin/sfw && break; \
      if [ "$attempt" = 3 ]; then echo "sfw download failed" >&2; exit 1; fi; \
      sleep 5; \
    done; \
    chmod +x /usr/local/bin/sfw

# Set up MCP server directory
WORKDIR /app/mcp

# Accept graphiti-core version as build argument
ARG GRAPHITI_CORE_VERSION=1.0.1
ARG SOCKET_FIREWALL_ENABLED=false
# Unique per release run so enforced builds re-resolve and re-download instead
# of reusing cached layers, which sfw would never see.
ARG SOCKET_SCAN_ID=

# Copy project files for dependency installation
COPY pyproject.toml uv.lock ./

# Pin graphiti-core to GRAPHITI_CORE_VERSION and regenerate the lock file.
# When socket_api_key is mounted (official releases), route through sfw.
RUN --mount=type=secret,id=socket_api_key \
    set -eu; \
    export SFW_TELEMETRY_DISABLED=true; \
    export SFW_CUSTOM_REGISTRIES="wrap:storage.googleapis.com,wrap:classic.yarnpkg.com,wrap:files.pythonhosted.org"; \
    if [ "$SOCKET_FIREWALL_ENABLED" = "true" ]; then \
      if [ ! -s /run/secrets/socket_api_key ]; then \
        echo "ERROR: SOCKET_FIREWALL_ENABLED=true but socket_api_key is missing" >&2; \
        exit 1; \
      fi; \
      export SOCKET_API_KEY="$(cat /run/secrets/socket_api_key)"; \
      export UV_NO_CACHE=1; \
      echo "Socket Firewall enforced (scan id: ${SOCKET_SCAN_ID})"; \
      UV_CMD="sfw uv"; \
    else \
      echo "socket_api_key absent; installing without Socket Firewall"; \
      UV_CMD="uv"; \
    fi; \
    if [ -n "${GRAPHITI_CORE_VERSION}" ]; then \
      sed -i "s/graphiti-core\[falkordb\][>=]\+[0-9]\+\.[0-9]\+\.[0-9]\+/graphiti-core[falkordb]==${GRAPHITI_CORE_VERSION}/" pyproject.toml; \
    fi; \
    echo "Regenerating lock file for PyPI graphiti-core..."; \
    rm -f uv.lock; \
    $UV_CMD lock

# Install Python dependencies (exclude dev dependency group)
# Include optional provider extras so the image matches the providers
# advertised by the MCP server configuration and docs.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=socket_api_key \
    set -eu; \
    export SFW_TELEMETRY_DISABLED=true; \
    export SFW_CUSTOM_REGISTRIES="wrap:storage.googleapis.com,wrap:classic.yarnpkg.com,wrap:files.pythonhosted.org"; \
    if [ "$SOCKET_FIREWALL_ENABLED" = "true" ]; then \
      if [ ! -s /run/secrets/socket_api_key ]; then \
        echo "ERROR: SOCKET_FIREWALL_ENABLED=true but socket_api_key is missing" >&2; \
        exit 1; \
      fi; \
      export SOCKET_API_KEY="$(cat /run/secrets/socket_api_key)"; \
      export UV_NO_CACHE=1; \
      echo "Socket Firewall enforced (scan id: ${SOCKET_SCAN_ID})"; \
      UV_CMD="sfw uv"; \
    else \
      echo "socket_api_key absent; installing without Socket Firewall"; \
      UV_CMD="uv"; \
    fi; \
    $UV_CMD sync --no-group dev --extra providers

# Copy MCP server application code
COPY main.py ./
COPY src/ ./src/
COPY config/ ./config/

# Copy FalkorDB combined config (uses localhost since both services in same container)
COPY config/config-docker-falkordb-combined.yaml /app/mcp/config/config.yaml

ENV PATH="/app/mcp/.venv/bin:${PATH}" \
    SERVER__HOST="0.0.0.0" \
    PYTHONUNBUFFERED=1

WORKDIR /app/mcp

# Create log and data directories
RUN mkdir -p /var/log/graphiti /var/lib/falkordb/data

# Create startup script that runs both services
RUN cat > /start-services.sh <<'EOF'
#!/bin/bash
set -e

DATA_DIR=/var/lib/falkordb/data

# Append-only file (AOF): every write is logged, so a hard stop loses at most ~1s.
# A volume from an older image holds only dump.rdb. Starting such a volume with
# --appendonly yes would skip the RDB and come up empty, so start it without AOF
# and turn AOF on at runtime, which writes the loaded data into the new AOF.
MIGRATE_RDB_TO_AOF=0
manifest="$DATA_DIR/appendonlydir/appendonly.aof.manifest"
if [ -d "$DATA_DIR/appendonlydir" ] && [ -f "$DATA_DIR/dump.rdb" ] &&
   ! grep -q ' type b$' "$manifest" 2>/dev/null; then
  echo "Incomplete AOF migration. Stop and restore the volume from backup before retrying." >&2
  exit 1
fi
if [ -d "$DATA_DIR/appendonlydir" ] || [ ! -f "$DATA_DIR/dump.rdb" ]; then
  APPENDONLY=yes
else
  APPENDONLY=no
  MIGRATE_RDB_TO_AOF=1
fi

# Start FalkorDB in background using the correct module path
echo "Starting FalkorDB..."
redis-server \
  --loadmodule /var/lib/falkordb/bin/falkordb.so \
  --protected-mode no \
  --bind 0.0.0.0 \
  --port 6379 \
  --dir "$DATA_DIR" \
  --appendonly "$APPENDONLY" \
  --daemonize yes

# Wait for FalkorDB to be ready (PING returns LOADING while the dataset loads)
echo "Waiting for FalkorDB to be ready..."
until [ "$(redis-cli -h localhost -p 6379 ping 2>/dev/null)" = "PONG" ]; do
  echo "FalkorDB not ready yet, waiting..."
  sleep 1
done
echo "FalkorDB is ready!"

if [ "$MIGRATE_RDB_TO_AOF" = "1" ]; then
  echo "Found dump.rdb without an AOF, enabling AOF from the loaded data..."
  redis-cli -e config set appendonly yes
  while true; do
    persistence=$(redis-cli -e info persistence | tr -d '\r')
    if grep -q '^aof_last_bgrewrite_status:err$' <<< "$persistence"; then
      echo "AOF rewrite failed. Check available disk space and server logs." >&2
      exit 1
    fi
    if grep -q '^aof_rewrite_in_progress:0$' <<< "$persistence" &&
       grep -q '^aof_rewrite_scheduled:0$' <<< "$persistence" &&
       grep -q ' type b$' "$manifest" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  echo "AOF enabled."
fi

# Start FalkorDB Browser if enabled (default: enabled)
if [ "${BROWSER:-1}" = "1" ]; then
  if [ -d "/var/lib/falkordb/browser" ] && [ -f "/var/lib/falkordb/browser/server.js" ]; then
    echo "Starting FalkorDB Browser on port 3000..."
    cd /var/lib/falkordb/browser
    HOSTNAME="0.0.0.0" node server.js > /var/log/graphiti/browser.log 2>&1 &
    echo "FalkorDB Browser started in background"
  else
    echo "Warning: FalkorDB Browser files not found, skipping browser startup"
  fi
else
  echo "FalkorDB Browser disabled (BROWSER=${BROWSER})"
fi

# Start MCP server in foreground
echo "Starting MCP server..."
cd /app/mcp
exec /app/mcp/.venv/bin/python main.py
EOF

RUN chmod +x /start-services.sh

# Add Docker labels with version information
ARG GRAPHITI_CORE_VERSION=1.0.1
ARG MCP_SERVER_VERSION=2.0.0
ARG BUILD_DATE
ARG VCS_REF
LABEL org.opencontainers.image.title="FalkorDB + Graphiti MCP Server" \
      org.opencontainers.image.description="Combined FalkorDB graph database with Graphiti MCP server" \
      org.opencontainers.image.version="${MCP_SERVER_VERSION}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.vendor="Zep AI" \
      org.opencontainers.image.source="https://github.com/zep-ai/graphiti" \
      graphiti.core.version="${GRAPHITI_CORE_VERSION}"

# Expose ports
EXPOSE 6379 3000 8000

# Health check - verify FalkorDB is responding
# MCP server startup is logged and visible in container output
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD redis-cli -p 6379 ping > /dev/null || exit 1

# Override the FalkorDB entrypoint and use our startup script
ENTRYPOINT ["/start-services.sh"]
CMD []
