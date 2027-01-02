from contextlib import asynccontextmanager

import pytest

from graphiti_core.driver.neo4j.operations.utils import execute_batched_relationship_delete


class FailingResult:
    async def consume(self):
        raise RuntimeError('batch delete failed')


class FailingSession:
    async def run(self, query: str, **parameters):
        return FailingResult()


class FailingDriver:
    @asynccontextmanager
    async def session(self):
        yield FailingSession()


async def test_batched_relationship_delete_propagates_result_errors():
    with pytest.raises(RuntimeError, match='batch delete failed'):
        await execute_batched_relationship_delete(
            FailingDriver(),
            tx=None,
            match_query='MATCH (n)-[r]-()',
            batch_size=1,
        )
