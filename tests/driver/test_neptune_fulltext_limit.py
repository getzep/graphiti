from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.neptune_driver import DEFAULT_SIZE, NeptuneDriver, aoss_indices
from graphiti_core.driver.operations.search_ops import SearchOperations
from graphiti_core.search.search_filters import SearchFilters

INDEX_NAMES = [index['index_name'] for index in aoss_indices]


def fake_driver() -> SimpleNamespace:
    return SimpleNamespace(aoss_client=MagicMock())


@pytest.mark.parametrize('name', INDEX_NAMES)
def test_run_aoss_query_requests_the_given_number_of_hits(name):
    driver = fake_driver()

    NeptuneDriver.run_aoss_query(driver, name, 'alice', limit=20)  # type: ignore[arg-type]

    body = driver.aoss_client.search.call_args.kwargs['body']
    assert body['size'] == 20
    assert body['query']['multi_match']['query'] == 'alice'


@pytest.mark.parametrize('name', INDEX_NAMES)
def test_run_aoss_query_does_not_change_the_index_template(name):
    driver = fake_driver()

    NeptuneDriver.run_aoss_query(driver, name, 'alice', limit=20)  # type: ignore[arg-type]

    template = next(index for index in aoss_indices if index['index_name'] == name)['query']
    assert template['size'] == DEFAULT_SIZE
    assert template['query']['multi_match']['query'] == ''


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'method, args',
    [
        ('node_fulltext_search', ('alice', SearchFilters(), None, 20)),
        ('edge_fulltext_search', ('alice', SearchFilters(), None, 20)),
        ('episode_fulltext_search', ('alice', None, 20)),
        ('community_fulltext_search', ('alice', None, 20)),
    ],
)
async def test_neptune_fulltext_search_passes_its_limit(method, args):
    run_aoss_query = MagicMock(return_value={'hits': {'total': {'value': 0}, 'hits': []}})
    driver = SimpleNamespace(
        provider=GraphProvider.NEPTUNE,
        fulltext_syntax='',
        run_aoss_query=run_aoss_query,
        execute_query=AsyncMock(),
    )

    await getattr(SearchOperations(), method)(driver, *args)

    assert run_aoss_query.call_args.kwargs['limit'] == 20
