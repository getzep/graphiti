import runpy
from pathlib import Path
from unittest.mock import AsyncMock, patch

from graphiti_core import Graphiti
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.search.search_config import SearchResults


async def test_azure_example_does_not_require_an_openai_key(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setenv('AZURE_OPENAI_ENDPOINT', 'https://test-resource.openai.azure.com')
    monkeypatch.setenv('AZURE_OPENAI_API_KEY', 'offline-placeholder')
    monkeypatch.setenv('AZURE_OPENAI_DEPLOYMENT', 'test-azure-deployment')
    monkeypatch.setenv('GRAPHITI_TELEMETRY_ENABLED', 'false')
    monkeypatch.setattr('dotenv.load_dotenv', lambda: None)
    example = (
        Path(__file__).resolve().parents[1] / 'examples' / 'azure-openai' / 'azure_openai_neo4j.py'
    )
    main = runpy.run_path(str(example))['main']

    async def search(graphiti, query, **kwargs):
        assert graphiti.cross_encoder.client.base_url.host == 'test-resource.openai.azure.com'
        assert graphiti.cross_encoder.config.model == 'test-azure-deployment'
        return SearchResults()

    with (
        patch.object(Neo4jDriver, 'build_indices_and_constraints', new_callable=AsyncMock),
        patch.object(Graphiti, 'add_episode', new_callable=AsyncMock),
        patch.object(Graphiti, 'search', autospec=True, side_effect=search) as search_call,
        patch.object(Graphiti, 'close', new_callable=AsyncMock),
    ):
        await main()

    search_call.assert_awaited_once()
