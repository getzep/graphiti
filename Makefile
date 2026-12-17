.PHONY: install format lint test all check

# Define variables
PYTHON = python3
UV = uv
PYTEST = $(UV) run pytest
RUFF = $(UV) run ruff
PYRIGHT = $(UV) run pyright

# Default target
all: format lint test

# Install dependencies
install:
	$(UV) sync --extra dev

# Format code
format:
	$(RUFF) check --select I --fix
	$(RUFF) format

# Lint code
lint:
	$(RUFF) check
	$(PYRIGHT)

# Run the core unit suite. The MCP and REST servers have their own packages
# and pytest configs; collecting them from the repo root fails because their
# imports are not on this environment's path.
test:
	DISABLE_FALKORDB=1 DISABLE_NEPTUNE=1 $(PYTEST) tests/ -m "not integration"

# Run format, lint, and test
check: format lint test
