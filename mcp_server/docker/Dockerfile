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

# Download the selected Socket Firewall edition with the Python in the base image.
ARG TARGETARCH
ARG SOCKET_FIREWALL_MODE=auto
ARG SOCKET_FIREWALL_ENABLED=false
ARG SOCKET_FIREWALL_VERSION=v1.16.1
RUN set -eux; \
    case "$SOCKET_FIREWALL_MODE" in \
      auto) \
        if [ "$SOCKET_FIREWALL_ENABLED" = "true" ]; then \
          SFW_MODE=enterprise; SFW_REPOSITORY=SocketDev/firewall-release; \
        else \
          exit 0; \
        fi ;; \
      free) SFW_MODE=free; SFW_REPOSITORY=SocketDev/sfw-free ;; \
      enterprise) SFW_MODE=enterprise; SFW_REPOSITORY=SocketDev/firewall-release ;; \
      disabled) exit 0 ;; \
      *) echo "invalid SOCKET_FIREWALL_MODE=$SOCKET_FIREWALL_MODE" >&2; exit 2 ;; \
    esac; \
    case "${TARGETARCH:-amd64}" in amd64) SFW_ARCH=x86_64 ;; arm64) SFW_ARCH=arm64 ;; *) echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1 ;; esac; \
    if [ "$SFW_MODE" = "free" ]; then SFW_BINARY="sfw-free-linux-${SFW_ARCH}"; else SFW_BINARY="sfw-linux-${SFW_ARCH}"; fi; \
    case "$SFW_MODE:$SFW_ARCH" in \
      free:x86_64) SFW_SHA256=302353af088475ef0aa85afaffe67ef42bd564c437208c92c6a753bc3c4c901d ;; \
      free:arm64) SFW_SHA256=2e49fcb3246093983bb3468abf392d74f6883de6c40658842d84f4ffc8d42a4e ;; \
      enterprise:x86_64) SFW_SHA256=2edbf26d4812f7bd22f198e5ff0ac9fd685af739124939d80d45e5090e95300e ;; \
      enterprise:arm64) SFW_SHA256=15883dc6a9b49db9c478014c5a507e71603fb616f03242db1764f78b1c124dc7 ;; \
      *) echo "unsupported Socket Firewall edition/architecture" >&2; exit 2 ;; \
    esac; \
    sfw_url="https://github.com/${SFW_REPOSITORY}/releases/download/${SOCKET_FIREWALL_VERSION}/${SFW_BINARY}"; \
    for attempt in 1 2 3; do \
      "$(uv python find 3.13)" -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$sfw_url" /usr/local/bin/sfw && break; \
      if [ "$attempt" = 3 ]; then echo "sfw download failed" >&2; exit 1; fi; \
      sleep 5; \
    done; \
    printf '%s  %s\n' "$SFW_SHA256" /usr/local/bin/sfw | sha256sum --check --status; \
    chmod +x /usr/local/bin/sfw

# Set up MCP server directory
WORKDIR /app/mcp

# Accept graphiti-core version as build argument.
ARG GRAPHITI_CORE_VERSION=1.0.1
ARG SOCKET_SCAN_ID=

# Copy project files for dependency installation.
COPY pyproject.toml uv.lock ./

# Pin graphiti-core and regenerate the lock through the selected firewall mode.
RUN --mount=type=secret,id=socket_api_key,required=false \
    set -eu; \
    if [ "$SOCKET_FIREWALL_MODE" = "auto" ]; then \
      if [ "$SOCKET_FIREWALL_ENABLED" = "true" ]; then SOCKET_FIREWALL_EFFECTIVE_MODE=enterprise; else SOCKET_FIREWALL_EFFECTIVE_MODE=disabled; fi; \
    else \
      SOCKET_FIREWALL_EFFECTIVE_MODE="$SOCKET_FIREWALL_MODE"; \
    fi; \
    case "$SOCKET_FIREWALL_EFFECTIVE_MODE" in \
      free) export UV_NO_CACHE=1; echo "Socket Firewall Free (scan id: ${SOCKET_SCAN_ID})" ;; \
      enterprise) \
        if [ ! -s /run/secrets/socket_api_key ]; then echo "ERROR: enterprise mode requires socket_api_key" >&2; exit 1; fi; \
        export SOCKET_API_KEY="$(cat /run/secrets/socket_api_key)"; \
        export SFW_TELEMETRY_DISABLED=true UV_NO_CACHE=1; \
        export SFW_CUSTOM_REGISTRIES="wrap:storage.googleapis.com,wrap:classic.yarnpkg.com,wrap:files.pythonhosted.org" ;; \
      disabled) echo "Socket Firewall disabled by build argument" ;; \
      *) echo "invalid SOCKET_FIREWALL_MODE=$SOCKET_FIREWALL_MODE" >&2; exit 2 ;; \
    esac; \
    run_uv() { if [ "$SOCKET_FIREWALL_EFFECTIVE_MODE" = "disabled" ]; then uv "$@"; else sfw uv "$@"; fi; }; \
    if [ -n "$GRAPHITI_CORE_VERSION" ]; then \
      sed -i "s/graphiti-core\\[falkordb\\][>=]\\+[0-9]\\+\\.[0-9]\\+\\.[0-9]\\+/graphiti-core[falkordb]==${GRAPHITI_CORE_VERSION}/" pyproject.toml; \
    fi; \
    echo "Regenerating lock file for PyPI graphiti-core..."; \
    rm -f uv.lock; \
    run_uv lock

# Install dependencies, excluding the development group.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=secret,id=socket_api_key,required=false \
    set -eu; \
    if [ "$SOCKET_FIREWALL_MODE" = "auto" ]; then \
      if [ "$SOCKET_FIREWALL_ENABLED" = "true" ]; then SOCKET_FIREWALL_EFFECTIVE_MODE=enterprise; else SOCKET_FIREWALL_EFFECTIVE_MODE=disabled; fi; \
    else \
      SOCKET_FIREWALL_EFFECTIVE_MODE="$SOCKET_FIREWALL_MODE"; \
    fi; \
    case "$SOCKET_FIREWALL_EFFECTIVE_MODE" in \
      free) export UV_NO_CACHE=1; echo "Socket Firewall Free (scan id: ${SOCKET_SCAN_ID})" ;; \
      enterprise) \
        if [ ! -s /run/secrets/socket_api_key ]; then echo "ERROR: enterprise mode requires socket_api_key" >&2; exit 1; fi; \
        export SOCKET_API_KEY="$(cat /run/secrets/socket_api_key)"; \
        export SFW_TELEMETRY_DISABLED=true UV_NO_CACHE=1; \
        export SFW_CUSTOM_REGISTRIES="wrap:storage.googleapis.com,wrap:classic.yarnpkg.com,wrap:files.pythonhosted.org" ;; \
      disabled) echo "Socket Firewall disabled by build argument" ;; \
      *) echo "invalid SOCKET_FIREWALL_MODE=$SOCKET_FIREWALL_MODE" >&2; exit 2 ;; \
    esac; \
    run_uv() { if [ "$SOCKET_FIREWALL_EFFECTIVE_MODE" = "disabled" ]; then uv "$@"; else sfw uv "$@"; fi; }; \
    run_uv sync --no-group dev --extra providers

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
  redis-cli -h localhost -p 6379 config set appendonly yes > /dev/null
  # Done once the rewrite has finished and written the AOF manifest
  until [ -z "$(redis-cli -h localhost -p 6379 info persistence | tr -d '\r' \
      | grep -E '^aof_rewrite_(in_progress|scheduled):1$')" ] \
    && ls "$DATA_DIR"/appendonlydir/*.manifest > /dev/null 2>&1; do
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
