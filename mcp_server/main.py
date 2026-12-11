#!/usr/bin/env python3
"""This file is the entry point for the Graphiti MCP server.

Usage:
    python main.py [args...]

The server reads its configuration and command-line arguments when it starts.
"""

import sys
from pathlib import Path

# Add src directory to Python path for imports
src_path = Path(__file__).parent / 'src'
sys.path.insert(0, str(src_path))

# Import and run the original server
if __name__ == '__main__':
    from graphiti_mcp_server import main

    # Pass all command line arguments to the original main function
    main()
