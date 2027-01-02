import asyncio

import pytest
from httpx import ASGITransport, AsyncClient

from graph_service.config import get_settings
from graph_service.main import app
from graph_service.routers import ingest
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture
def client():
    async def override_get_graphiti():
        return None

    async def override_get_settings():
        return object()

    app.dependency_overrides[get_graphiti] = override_get_graphiti
    app.dependency_overrides[get_settings] = override_get_settings
    yield AsyncClient(transport=ASGITransport(app=app), base_url='http://test')
    app.dependency_overrides.pop(get_graphiti, None)
    app.dependency_overrides.pop(get_settings, None)


@pytest.mark.asyncio
async def test_entity_edge_routes_require_group_id(client):
    async with client as test_client:
        get_response = await test_client.get('/entity-edge/edge-uuid')
        delete_response = await test_client.delete('/entity-edge/edge-uuid')
        episode_response = await test_client.delete('/episode/episode-uuid')

    assert get_response.status_code == 422
    assert delete_response.status_code == 422
    assert episode_response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize('payload', [{'query': 'x'}, {'query': 'x', 'group_ids': []}])
async def test_search_requires_non_empty_group_ids(client, payload):
    async with client as test_client:
        response = await test_client.post('/search', json=payload)

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_message_jobs_use_and_close_independent_graphiti_clients(client, monkeypatch):
    completed = asyncio.Event()
    clients = []
    add_calls = 0

    class FakeGraphitiClient:
        def __init__(self):
            self.events = []
            self.closed = False

        async def add_episode(self, **kwargs):
            nonlocal add_calls
            assert not self.closed
            self.events.append('add_episode')
            add_calls += 1
            if add_calls == 2:
                completed.set()

        async def close(self):
            self.events.append('close')
            self.closed = True

    def create_graphiti_client(settings):
        client = FakeGraphitiClient()
        clients.append(client)
        return client

    monkeypatch.setattr(ingest, '_create_graphiti_client', create_graphiti_client)

    await ingest.async_worker.start()
    try:
        async with client as test_client:
            response = await test_client.post(
                '/messages',
                json={
                    'group_id': 'e2e-message-group',
                    'messages': [
                        {
                            'uuid': 'e2e-message-1',
                            'name': 'First',
                            'content': 'First message.',
                            'role_type': 'user',
                            'role': 'user',
                        },
                        {
                            'uuid': 'e2e-message-2',
                            'name': 'Second',
                            'content': 'Second message.',
                            'role_type': 'assistant',
                            'role': 'assistant',
                        },
                    ],
                },
            )

        assert response.status_code == 202
        await asyncio.wait_for(completed.wait(), timeout=2)
        assert len(clients) == 2
        assert all(client.events == ['add_episode', 'close'] for client in clients)
        assert all(client.closed for client in clients)
    finally:
        await ingest.async_worker.stop()


@pytest.mark.asyncio
async def test_worker_continues_after_a_job_fails():
    worker = ingest.AsyncWorker()
    completed = asyncio.Event()

    async def failing_job():
        raise RuntimeError('Expected test failure')

    async def successful_job():
        completed.set()

    await worker.queue.put(failing_job)
    await worker.queue.put(successful_job)
    await worker.start()

    try:
        await asyncio.wait_for(completed.wait(), timeout=2)
    finally:
        await worker.stop()
