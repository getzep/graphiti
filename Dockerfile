# syntax=docker/dockerfile:1.9
FROM python:3.12-slim

# Inherit build arguments for labels
ARG GRAPHITI_VERSION
ARG BUILD_DATE
ARG VCS_REF

# OCI image annotations
LABEL org.opencontainers.image.title="Graphiti FastAPI Server"
LABEL org.opencontainers.image.description="FastAPI server for Graphiti temporal knowledge graphs"
LABEL org.opencontainers.image.version="${GRAPHITI_VERSION}"
LABEL org.opencontainers.image.created="${BUILD_DATE}"
LABEL org.opencontainers.image.revision="${VCS_REF}"
LABEL org.opencontainers.image.vendor="Zep AI"
LABEL org.opencontainers.image.source="https://github.com/getzep/graphiti"
LABEL org.opencontainers.image.documentation="https://github.com/getzep/graphiti/tree/main/server"
LABEL io.graphiti.core.version="${GRAPHITI_VERSION}"

# Install uv using the installer script
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin:$PATH"

# Download the selected Socket Firewall edition.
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
    case "${TARGETARCH:-amd64}" in \
      amd64) SFW_ARCH=x86_64 ;; \
      arm64) SFW_ARCH=arm64 ;; \
      *) echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    if [ "$SFW_MODE" = "free" ]; then SFW_BINARY="sfw-free-linux-${SFW_ARCH}"; else SFW_BINARY="sfw-linux-${SFW_ARCH}"; fi; \
    case "$SFW_MODE:$SFW_ARCH" in \
      free:x86_64) SFW_SHA256=302353af088475ef0aa85afaffe67ef42bd564c437208c92c6a753bc3c4c901d ;; \
      free:arm64) SFW_SHA256=2e49fcb3246093983bb3468abf392d74f6883de6c40658842d84f4ffc8d42a4e ;; \
      enterprise:x86_64) SFW_SHA256=2edbf26d4812f7bd22f198e5ff0ac9fd685af739124939d80d45e5090e95300e ;; \
      enterprise:arm64) SFW_SHA256=15883dc6a9b49db9c478014c5a507e71603fb616f03242db1764f78b1c124dc7 ;; \
      *) echo "unsupported Socket Firewall edition/architecture" >&2; exit 2 ;; \
    esac; \
    curl -fsSL --retry 3 --proto '=https' --tlsv1.2 \
      "https://github.com/${SFW_REPOSITORY}/releases/download/${SOCKET_FIREWALL_VERSION}/${SFW_BINARY}" \
      -o /usr/local/bin/sfw; \
    printf '%s  %s\n' "$SFW_SHA256" /usr/local/bin/sfw | sha256sum --check --status; \
    chmod +x /usr/local/bin/sfw

# Configure uv for runtime
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# Create non-root user
RUN groupadd -r app && useradd -r -d /app -g app app

# Set up the server application first
WORKDIR /app
COPY ./server/pyproject.toml ./server/README.md ./server/uv.lock ./
COPY ./server/graph_service ./graph_service

# Install locked dependencies through the selected firewall mode.
ARG INSTALL_FALKORDB=false
ARG SOCKET_SCAN_ID=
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
    run_uv sync --frozen --no-dev; \
    if [ -n "$GRAPHITI_VERSION" ]; then \
        if [ "$INSTALL_FALKORDB" = "true" ]; then \
            run_uv pip install --upgrade "graphiti-core[falkordb]==$GRAPHITI_VERSION"; \
        else \
            run_uv pip install --upgrade "graphiti-core==$GRAPHITI_VERSION"; \
        fi; \
    else \
        if [ "$INSTALL_FALKORDB" = "true" ]; then \
            run_uv pip install --upgrade "graphiti-core[falkordb]"; \
        else \
            run_uv pip install --upgrade graphiti-core; \
        fi; \
    fi


# Change ownership to app user
RUN chown -R app:app /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Switch to non-root user
USER app

# Set port
ENV PORT=8000
EXPOSE $PORT

# Use uv run with --no-sync to avoid re-syncing on startup
CMD ["uv", "run", "--no-sync", "uvicorn", "graph_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
