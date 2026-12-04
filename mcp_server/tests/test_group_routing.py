"""Tests for required MCP group arguments."""

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import graphiti_mcp_server as server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'arguments',
    [
        {'query': 'x'},
        {'query': 'x', 'group_id': 'g'},
    ],
)
async def test_search_nodes_requires_group_ids(arguments):
    with pytest.raises(ToolError):
        await server.mcp.call_tool('search_nodes', arguments)


class FakeGraphitiService:
    async def get_client(self):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize('group_ids', [[], ''])
async def test_search_nodes_rejects_empty_groups(group_ids, monkeypatch):
    monkeypatch.setattr(server, 'graphiti_service', FakeGraphitiService())

    response = await server.search_nodes(query='x', group_ids=group_ids)

    assert response.get('error')
