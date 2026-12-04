import pytest
from httpx import ASGITransport, AsyncClient

from graph_service.main import app
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture
def client():
    async def override_get_graphiti():
        return None

    app.dependency_overrides[get_graphiti] = override_get_graphiti
    yield AsyncClient(transport=ASGITransport(app=app), base_url='http://test')
    app.dependency_overrides.pop(get_graphiti, None)


@pytest.mark.asyncio
async def test_entity_edge_routes_require_group_id(client):
    async with client as test_client:
        get_response = await test_client.get('/entity-edge/edge-uuid')
        delete_response = await test_client.delete('/entity-edge/edge-uuid')
        episode_response = await test_client.delete('/episode/episode-uuid')
        clear_response = await test_client.post('/clear')

    assert get_response.status_code == 422
    assert delete_response.status_code == 422
    assert episode_response.status_code == 422
    assert clear_response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize('payload', [{'query': 'x'}, {'query': 'x', 'group_ids': []}])
async def test_search_requires_non_empty_group_ids(client, payload):
    async with client as test_client:
        response = await test_client.post('/search', json=payload)

    assert response.status_code == 422
