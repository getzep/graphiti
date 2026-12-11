"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os
import unittest
from datetime import UTC, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, call, patch
from uuid import uuid4

import pytest

from graphiti_core.driver.driver import GraphProvider
from graphiti_core.driver.falkordb.operations.graph_ops import FalkorGraphMaintenanceOperations
from graphiti_core.graph_queries import get_fulltext_indices, get_range_indices

try:
    from graphiti_core.driver.falkordb_driver import FalkorDriver, FalkorDriverSession

    HAS_FALKORDB = True
except ImportError:
    FalkorDriver = None
    HAS_FALKORDB = False


class TestFalkorDriver:
    """Comprehensive test suite for FalkorDB driver."""

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_client = MagicMock()
        with patch('graphiti_core.driver.falkordb_driver.FalkorDB'):
            self.driver = FalkorDriver()
        self.driver.client = self.mock_client

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_init_with_connection_params(self):
        """Test initialization with connection parameters."""
        with patch('graphiti_core.driver.falkordb_driver.FalkorDB') as mock_falkor_db:
            driver = FalkorDriver(
                host='test-host', port='1234', username='test-user', password='test-pass'
            )
            assert driver.provider == GraphProvider.FALKORDB
            mock_falkor_db.assert_called_once_with(
                host='test-host', port='1234', username='test-user', password='test-pass'
            )

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_init_with_falkor_db_instance(self):
        """Test initialization with a FalkorDB instance."""
        with patch('graphiti_core.driver.falkordb_driver.FalkorDB') as mock_falkor_db_class:
            mock_falkor_db = MagicMock()
            driver = FalkorDriver(falkor_db=mock_falkor_db)
            assert driver.provider == GraphProvider.FALKORDB
            assert driver.client is mock_falkor_db
            mock_falkor_db_class.assert_not_called()

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_provider(self):
        """Test driver provider identification."""
        assert self.driver.provider == GraphProvider.FALKORDB

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_get_graph_with_name(self):
        """Test _get_graph with specific graph name."""
        mock_graph = MagicMock()
        self.mock_client.select_graph.return_value = mock_graph

        result = self.driver._get_graph('test_graph')

        self.mock_client.select_graph.assert_called_once_with('test_graph')
        assert result is mock_graph

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_get_graph_with_none_defaults_to_default_database(self):
        """Test _get_graph with None defaults to default_db."""
        mock_graph = MagicMock()
        self.mock_client.select_graph.return_value = mock_graph

        result = self.driver._get_graph(None)

        self.mock_client.select_graph.assert_called_once_with('default_db')
        assert result is mock_graph

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_get_graph_with_empty_name_defaults_to_default_database(self):
        """Test _get_graph with an empty name defaults to default_db."""
        mock_graph = MagicMock()
        self.mock_client.select_graph.return_value = mock_graph

        result = self.driver._get_graph('')

        self.mock_client.select_graph.assert_called_once_with('default_db')
        assert result is mock_graph

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_query_success(self):
        """Test successful query execution."""
        mock_graph = MagicMock()
        mock_result = MagicMock()
        mock_result.header = [('col1', 'column1'), ('col2', 'column2')]
        mock_result.result_set = [['row1col1', 'row1col2']]
        mock_graph.query = AsyncMock(return_value=mock_result)
        self.mock_client.select_graph.return_value = mock_graph

        result = await self.driver.execute_query('MATCH (n) RETURN n', param1='value1')

        mock_graph.query.assert_called_once_with('MATCH (n) RETURN n', {'param1': 'value1'})

        result_set, header, summary = result
        assert result_set == [{'column1': 'row1col1', 'column2': 'row1col2'}]
        assert header == ['column1', 'column2']
        assert summary is None

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_query_handles_index_already_exists_error(self):
        """Test handling of 'already indexed' error."""
        mock_graph = MagicMock()
        mock_graph.query = AsyncMock(side_effect=Exception('Index already indexed'))
        self.mock_client.select_graph.return_value = mock_graph

        with patch('graphiti_core.driver.falkordb_driver.logger') as mock_logger:
            result = await self.driver.execute_query('CREATE INDEX ...')

            mock_logger.info.assert_called_once()
            assert result is None

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_query_handles_stopwords_already_set_error(self):
        mock_graph = MagicMock()
        mock_graph.query = AsyncMock(
            side_effect=Exception(
                "Can not override index configuration: Stopwords are already set for label 'Entity'"
            )
        )
        self.mock_client.select_graph.return_value = mock_graph

        with patch('graphiti_core.driver.falkordb_driver.logger') as mock_logger:
            result = await self.driver.execute_query('CREATE FULLTEXT INDEX ...')

            mock_logger.info.assert_called_once()
            assert result is None

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_falkordb_fulltext_indices_use_ddl_form(self):
        queries = get_fulltext_indices(GraphProvider.FALKORDB)

        assert all('db.idx.fulltext.createNodeIndex' not in query for query in queries)
        assert all(query.strip().startswith('CREATE FULLTEXT INDEX') for query in queries)
        assert all('OPTIONS {stopwords:' in query for query in queries[:3])

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_build_indices_creates_range_before_fulltext(self):
        with patch.object(self.driver, 'execute_query', new_callable=AsyncMock) as mock_execute:
            await self.driver.build_indices_and_constraints()

        assert mock_execute.await_args_list == [
            call(query)
            for query in get_range_indices(GraphProvider.FALKORDB)
            + get_fulltext_indices(GraphProvider.FALKORDB)
        ]

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_graph_maintenance_builds_range_before_fulltext(self):
        executor = MagicMock()
        executor.execute_query = AsyncMock()
        operations = FalkorGraphMaintenanceOperations()

        await operations.build_indices_and_constraints(executor)

        assert executor.execute_query.await_args_list == [
            call(query)
            for query in get_range_indices(GraphProvider.FALKORDB)
            + get_fulltext_indices(GraphProvider.FALKORDB)
        ]

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_query_propagates_other_exceptions(self):
        """Test that other exceptions are properly propagated."""
        mock_graph = MagicMock()
        mock_graph.query = AsyncMock(side_effect=Exception('Other error'))
        self.mock_client.select_graph.return_value = mock_graph

        with patch('graphiti_core.driver.falkordb_driver.logger') as mock_logger:
            with pytest.raises(Exception, match='Other error'):
                await self.driver.execute_query('INVALID QUERY')

            mock_logger.error.assert_called_once()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_query_redacts_error_parameters(self, caplog):
        mock_graph = MagicMock()
        mock_graph.query = AsyncMock(
            side_effect=ValueError(
                'Query failed errCtx: api_token=secret-value, private=secret-text'
            )
        )
        self.mock_client.select_graph.return_value = mock_graph
        query = 'MATCH (n) RETURN n'
        caplog.set_level('ERROR', logger='graphiti_core.driver.falkordb_driver')

        with pytest.raises(ValueError) as exc_info:
            await self.driver.execute_query(query, api_token='secret-value', private='secret-text')

        assert query in caplog.text
        assert 'ValueError' in caplog.text
        assert 'parameter count: 2' in caplog.text
        assert 'api_token' not in caplog.text
        assert 'secret-value' not in caplog.text
        assert 'private' not in caplog.text
        assert 'secret-text' not in caplog.text
        assert 'api_token' not in str(exc_info.value)
        assert 'secret-value' not in str(exc_info.value)
        assert 'private' not in str(exc_info.value)
        assert 'secret-text' not in str(exc_info.value)

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_query_converts_datetime_parameters(self):
        """Test that datetime objects in kwargs are converted to ISO strings."""
        mock_graph = MagicMock()
        mock_result = MagicMock()
        mock_result.header = []
        mock_result.result_set = []
        mock_graph.query = AsyncMock(return_value=mock_result)
        self.mock_client.select_graph.return_value = mock_graph

        test_datetime = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

        await self.driver.execute_query(
            'CREATE (n:Node) SET n.created_at = $created_at', created_at=test_datetime
        )

        call_args = mock_graph.query.call_args[0]
        assert call_args[1]['created_at'] == test_datetime.isoformat()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_query_strips_nul_bytes_from_parameters(self):
        mock_graph = MagicMock()
        mock_result = MagicMock()
        mock_result.header = []
        mock_result.result_set = []
        mock_graph.query = AsyncMock(return_value=mock_result)
        self.mock_client.select_graph.return_value = mock_graph

        await self.driver.execute_query(
            'CREATE (n:Node) SET n.content = $content',
            content='Seamless Recruiting \x00 Onboarding',
            nested={'values': ['ok\x00', 'clean']},
        )

        call_args = mock_graph.query.call_args[0]
        assert call_args[1]['content'] == 'Seamless Recruiting  Onboarding'
        assert call_args[1]['nested'] == {'values': ['ok', 'clean']}

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_session_creation(self):
        """Test session creation with specific database."""
        mock_graph = MagicMock()
        self.mock_client.select_graph.return_value = mock_graph

        session = self.driver.session()

        assert isinstance(session, FalkorDriverSession)
        assert session.graph is mock_graph

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_session_creation_with_none_uses_default_database(self):
        """Test session creation with None uses default database."""
        mock_graph = MagicMock()
        self.mock_client.select_graph.return_value = mock_graph

        session = self.driver.session()

        assert isinstance(session, FalkorDriverSession)

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_close_calls_connection_close(self):
        """Test driver close method calls connection close."""
        mock_connection = MagicMock()
        mock_connection.close = AsyncMock()
        self.mock_client.connection = mock_connection

        # Ensure hasattr checks work correctly
        del self.mock_client.aclose  # Remove aclose if it exists

        with patch('builtins.hasattr') as mock_hasattr:
            # hasattr(self.client, 'aclose') returns False
            # hasattr(self.client.connection, 'aclose') returns False
            # hasattr(self.client.connection, 'close') returns True
            mock_hasattr.side_effect = lambda obj, attr: (
                attr == 'close' and obj is mock_connection
            )

            await self.driver.close()

        mock_connection.close.assert_called_once()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_delete_all_indexes(self):
        """Test delete_all_indexes method."""
        with patch.object(self.driver, 'execute_query', new_callable=AsyncMock) as mock_execute:
            # Return None to simulate no indexes found
            mock_execute.return_value = None

            await self.driver.delete_all_indexes()

            mock_execute.assert_called_once_with('CALL db.indexes()')

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_clone_with_empty_database_falls_back_to_current_database(self):
        """Test clone with an empty database falls back to the current database."""
        cloned = self.driver.clone('')

        assert cloned is self.driver
        assert cloned._database == self.driver._database

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_clone_with_empty_database_never_selects_empty_graph(self):
        """Test that a query on a clone('') driver never calls select_graph('')."""
        mock_graph = MagicMock()
        mock_result = MagicMock()
        mock_result.header = []
        mock_result.result_set = []
        mock_graph.query = AsyncMock(return_value=mock_result)
        self.mock_client.select_graph.return_value = mock_graph

        cloned = self.driver.clone('')
        await cloned.execute_query('MATCH (n) RETURN n')

        self.mock_client.select_graph.assert_called_once_with('default_db')

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_clone_with_database_creates_new_driver(self):
        """Test clone with a specific database creates a new driver on that database."""
        cloned = self.driver.clone('group')

        assert cloned is not self.driver
        assert isinstance(cloned, FalkorDriver)
        assert cloned.client is self.mock_client
        assert cloned._database == 'group'

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_clone_with_default_group_id_uses_default_database(self):
        """Test clone with the default group id creates a new driver on the default database."""
        cloned = self.driver.clone(self.driver.default_group_id)

        assert cloned is not self.driver
        assert isinstance(cloned, FalkorDriver)
        assert cloned.client is self.mock_client
        assert cloned._database == 'default_db'


class TestFalkorDriverSession:
    """Test FalkorDB driver session functionality."""

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def setup_method(self):
        """Set up test fixtures."""
        self.mock_graph = MagicMock()
        self.session = FalkorDriverSession(self.mock_graph)

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_session_async_context_manager(self):
        """Test session can be used as async context manager."""
        async with self.session as s:
            assert s is self.session

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_close_method(self):
        """Test session close method doesn't raise exceptions."""
        await self.session.close()  # Should not raise

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_execute_write_passes_session_and_args(self):
        """Test execute_write method passes session and arguments correctly."""

        async def test_func(session, *args, **kwargs):
            assert session is self.session
            assert args == ('arg1', 'arg2')
            assert kwargs == {'key': 'value'}
            return 'result'

        result = await self.session.execute_write(test_func, 'arg1', 'arg2', key='value')
        assert result == 'result'

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_run_single_query_with_parameters(self):
        """Test running a single query with parameters."""
        self.mock_graph.query = AsyncMock()

        await self.session.run('MATCH (n) RETURN n', param1='value1', param2='value2')

        self.mock_graph.query.assert_called_once_with(
            'MATCH (n) RETURN n', {'param1': 'value1', 'param2': 'value2'}
        )

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_run_redacts_error_parameters(self, caplog):
        self.mock_graph.query = AsyncMock(
            side_effect=RuntimeError(
                'Query failed errCtx: api_token=secret-value, private=secret-text'
            )
        )
        query = 'MATCH (n) RETURN n'
        caplog.set_level('ERROR', logger='graphiti_core.driver.falkordb_driver')

        with pytest.raises(RuntimeError) as exc_info:
            await self.session.run(query, api_token='secret-value', private='secret-text')

        assert query in caplog.text
        assert 'RuntimeError' in caplog.text
        assert 'parameter count: 2' in caplog.text
        assert 'api_token' not in caplog.text
        assert 'secret-value' not in caplog.text
        assert 'private' not in caplog.text
        assert 'secret-text' not in caplog.text
        assert 'api_token' not in str(exc_info.value)
        assert 'secret-value' not in str(exc_info.value)
        assert 'private' not in str(exc_info.value)
        assert 'secret-text' not in str(exc_info.value)

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_run_multiple_queries_as_list(self):
        """Test running multiple queries passed as list."""
        self.mock_graph.query = AsyncMock()

        queries = [
            ('MATCH (n) RETURN n', {'param1': 'value1'}),
            ('CREATE (n:Node)', {'param2': 'value2'}),
        ]

        await self.session.run(queries)

        assert self.mock_graph.query.call_count == 2
        calls = self.mock_graph.query.call_args_list
        assert calls[0][0] == ('MATCH (n) RETURN n', {'param1': 'value1'})
        assert calls[1][0] == ('CREATE (n:Node)', {'param2': 'value2'})

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_run_converts_datetime_objects_to_iso_strings(self):
        """Test that datetime objects are converted to ISO strings."""
        self.mock_graph.query = AsyncMock()
        test_datetime = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

        await self.session.run(
            'CREATE (n:Node) SET n.created_at = $created_at', created_at=test_datetime
        )

        self.mock_graph.query.assert_called_once()
        call_args = self.mock_graph.query.call_args[0]
        assert call_args[1]['created_at'] == test_datetime.isoformat()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_run_strips_nul_bytes_from_list_query_parameters(self):
        self.mock_graph.query = AsyncMock()

        queries = [
            (
                'CREATE (n:Node) SET n.content = $content',
                {'content': 'a\x00b', 'items': ('x\x00', 'y')},
            )
        ]

        await self.session.run(queries)

        self.mock_graph.query.assert_called_once_with(
            'CREATE (n:Node) SET n.content = $content',
            {'content': 'ab', 'items': ('x', 'y')},
        )


class TestDatetimeConversion:
    """Test datetime conversion utility function."""

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_convert_datetime_dict(self):
        """Test datetime conversion in nested dictionary."""
        from graphiti_core.driver.falkordb_driver import convert_datetimes_to_strings

        test_datetime = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        input_dict = {
            'string_val': 'test',
            'datetime_val': test_datetime,
            'nested_dict': {'nested_datetime': test_datetime, 'nested_string': 'nested_test'},
        }

        result = convert_datetimes_to_strings(input_dict)

        assert result['string_val'] == 'test'
        assert result['datetime_val'] == test_datetime.isoformat()
        assert result['nested_dict']['nested_datetime'] == test_datetime.isoformat()
        assert result['nested_dict']['nested_string'] == 'nested_test'

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_convert_datetime_list_and_tuple(self):
        """Test datetime conversion in lists and tuples."""
        from graphiti_core.driver.falkordb_driver import convert_datetimes_to_strings

        test_datetime = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

        # Test list
        input_list = ['test', test_datetime, ['nested', test_datetime]]
        result_list = convert_datetimes_to_strings(input_list)
        assert result_list[0] == 'test'
        assert result_list[1] == test_datetime.isoformat()
        assert result_list[2][1] == test_datetime.isoformat()

        # Test tuple
        input_tuple = ('test', test_datetime)
        result_tuple = convert_datetimes_to_strings(input_tuple)
        assert isinstance(result_tuple, tuple)
        assert result_tuple[0] == 'test'
        assert result_tuple[1] == test_datetime.isoformat()

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_convert_single_datetime(self):
        """Test datetime conversion for single datetime object."""
        from graphiti_core.driver.falkordb_driver import convert_datetimes_to_strings

        test_datetime = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        result = convert_datetimes_to_strings(test_datetime)
        assert result == test_datetime.isoformat()

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_convert_other_types_unchanged(self):
        """Test that non-datetime types are returned unchanged."""
        from graphiti_core.driver.falkordb_driver import convert_datetimes_to_strings

        assert convert_datetimes_to_strings('string') == 'string'
        assert convert_datetimes_to_strings(123) == 123
        assert convert_datetimes_to_strings(None) is None
        assert convert_datetimes_to_strings(True) is True

    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    def test_convert_normalizes_non_utc_offsets(self):
        """Non-UTC offsets must be normalized to UTC before serialization.

        FalkorDB stores datetimes as ISO strings and compares them
        lexicographically, which is only correct when all offsets match.
        """
        from datetime import timedelta

        from graphiti_core.driver.falkordb_driver import convert_datetimes_to_strings

        tz_plus_3 = timezone(timedelta(hours=3))
        # 13:00+03:00 is 10:00 UTC
        aware_non_utc = datetime(2024, 1, 1, 13, 0, 0, tzinfo=tz_plus_3)

        assert convert_datetimes_to_strings(aware_non_utc) == '2024-01-01T10:00:00+00:00'

        # naive datetimes are assumed UTC and serialized with an explicit offset
        naive = datetime(2024, 1, 1, 10, 0, 0)
        assert convert_datetimes_to_strings(naive) == '2024-01-01T10:00:00+00:00'


# Simple integration test
class TestFalkorDriverIntegration:
    """Simple integration test for FalkorDB driver."""

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_basic_integration_with_real_falkordb(self):
        """Basic integration test with real FalkorDB instance."""
        pytest.importorskip('falkordb')

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port)

            # Test basic query execution
            result = await driver.execute_query('RETURN 1 as test')
            assert result is not None

            result_set, header, summary = result
            assert header == ['test']
            assert result_set == [{'test': 1}]

            await driver.close()

        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_shared_graph_ops_clear_data_group_ids_includes_saga_nodes(self):
        """The shared clear_data operation must delete Saga nodes in selected groups."""
        pytest.importorskip('falkordb')

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')
        prefix = f'smoke_pr10_{uuid4().hex}'
        group_1 = f'{prefix}_g1'
        group_2 = f'{prefix}_g2'

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port, database='default_db')
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        try:
            await driver.execute_query(
                'CREATE (:Saga {uuid: $uuid, name: $name, group_id: $group_id, '
                'created_at: $created_at})',
                uuid=f'{prefix}_s1',
                name='saga',
                group_id=group_1,
                created_at='2024-01-01T00:00:00',
            )
            await driver.execute_query(
                'CREATE (:Entity {uuid: $uuid, name: $name, group_id: $group_id, '
                'created_at: $created_at})',
                uuid=f'{prefix}_e1',
                name='x',
                group_id=group_1,
                created_at='2024-01-01T00:00:00',
            )
            await driver.execute_query(
                'CREATE (:Saga {uuid: $uuid, name: $name, group_id: $group_id, '
                'created_at: $created_at})',
                uuid=f'{prefix}_s2',
                name='other',
                group_id=group_2,
                created_at='2024-01-01T00:00:00',
            )

            await driver.graph_ops.clear_data(driver, group_ids=[group_1])

            records, _, _ = await driver.execute_query(
                'MATCH (n) WHERE n.group_id IN $group_ids RETURN n.uuid AS uuid',
                group_ids=[group_1, group_2],
            )
            remaining = sorted(r['uuid'] for r in records)
            assert remaining == [f'{prefix}_s2']
        finally:
            await driver.graph_ops.clear_data(driver, group_ids=[group_1, group_2])
            await driver.close()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_bulk_save_does_not_persist_labels_property(self):
        """Bulk-saved entities must get real labels, not a stray 'labels' property.

        Regression test: the FALKORDB bulk save query ran `SET n = node` with the
        labels list still in the map, persisting it as a node property (the
        single-node save does not), and issued one query per label.
        """
        pytest.importorskip('falkordb')

        from graphiti_core.models.nodes.node_db_queries import get_entity_node_save_bulk_query

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')
        prefix = f'smoke_pr10_{uuid4().hex}'
        node_uuid = f'{prefix}_bulk_1'

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port, database='default_db')
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        try:
            node = {
                'uuid': node_uuid,
                'name': 'BulkGuy',
                'group_id': prefix,
                'summary': 's',
                'created_at': '2024-01-01T00:00:00',
                'labels': ['Entity', 'Person'],
                'name_embedding': [0.1, 0.2, 0.3, 0.4],
            }
            queries = get_entity_node_save_bulk_query(GraphProvider.FALKORDB, [node])

            # one query per node, not one per label
            assert len(queries) == 1

            for query, params in queries:
                await driver.execute_query(query, **params)

            records, _, _ = await driver.execute_query(
                'MATCH (n:Entity {uuid: $uuid}) RETURN labels(n) AS labels, n.labels AS prop',
                uuid=node_uuid,
            )
            assert len(records) == 1
            assert set(records[0]['labels']) == {'Entity', 'Person'}
            assert records[0]['prop'] is None
        finally:
            await driver.graph_ops.clear_data(driver, group_ids=[prefix])
            await driver.close()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_retrieve_episodes_with_non_utc_valid_at(self):
        """Episodes saved with a non-UTC offset must be found by a UTC reference time.

        Regression test: valid_at was serialized with its original offset and
        compared lexicographically against a UTC reference string, so an episode
        at 10:00 UTC written as 13:00+03:00 was missed by a 10:30 UTC reference.
        """
        pytest.importorskip('falkordb')

        from datetime import timedelta

        from graphiti_core.nodes import EpisodeType, EpisodicNode
        from graphiti_core.utils.datetime_utils import utc_now

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')
        prefix = f'smoke_pr10_{uuid4().hex}'

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port, database='default_db')
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        try:
            tz_plus_3 = timezone(timedelta(hours=3))
            episode = EpisodicNode(
                name='ep-tz',
                group_id=prefix,
                source=EpisodeType.text,
                source_description='test',
                content='timezone regression content',
                # 13:00+03:00 is 10:00 UTC
                valid_at=datetime(2024, 1, 1, 13, 0, tzinfo=tz_plus_3),
                created_at=utc_now(),
            )
            await driver.episode_node_ops.save(driver, episode)

            reference = datetime(2024, 1, 1, 10, 30, tzinfo=UTC)
            episodes = await driver.episode_node_ops.retrieve_episodes(
                driver, reference, last_n=5, group_ids=[prefix]
            )

            assert [e.name for e in episodes] == ['ep-tz']
        finally:
            await driver.graph_ops.clear_data(driver, group_ids=[prefix])
            await driver.close()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_entity_edge_save_does_not_leak_uuids_into_attributes(self):
        """Stored endpoint keys must not leak into edge attributes."""
        pytest.importorskip('falkordb')

        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode
        from graphiti_core.utils.datetime_utils import utc_now

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port, database='test_edge_leak')
            await driver.execute_query('MATCH (n) DETACH DELETE n')
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        try:
            embedding = [0.1] * 4
            source = EntityNode(
                name='src', group_id='g1', labels=['Entity'], name_embedding=embedding
            )
            target = EntityNode(
                name='tgt', group_id='g1', labels=['Entity'], name_embedding=embedding
            )
            await driver.entity_node_ops.save(driver, source)
            await driver.entity_node_ops.save(driver, target)

            edge = EntityEdge(
                source_node_uuid=source.uuid,
                target_node_uuid=target.uuid,
                name='RELATES_TO',
                fact='src relates to tgt',
                fact_embedding=embedding,
                group_id='g1',
                created_at=utc_now(),
            )
            await driver.entity_edge_ops.save(driver, edge)

            # endpoint properties contain the trusted node UUIDs
            records, _, _ = await driver.execute_query(
                'MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() '
                'RETURN e.source_uuid AS s, e.target_uuid AS t',
                uuid=edge.uuid,
            )
            assert records[0]['s'] == source.uuid
            assert records[0]['t'] == target.uuid

            # nothing leaks into attributes on read
            loaded = await driver.entity_edge_ops.get_by_uuid(driver, edge.uuid, group_id='g1')
            assert loaded is not None
            assert loaded.attributes == {}
        finally:
            await driver.execute_query('MATCH (n) DETACH DELETE n')
            await driver.close()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_entity_edge_legacy_save_and_stray_keys_read_clean(self):
        """Stored endpoint keys do not appear in attributes after a read."""
        pytest.importorskip('falkordb')

        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode
        from graphiti_core.utils.datetime_utils import utc_now

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')

        try:
            driver = FalkorDriver(
                host=falkor_host, port=falkor_port, database='test_edge_leak_legacy'
            )
            await driver.execute_query('MATCH (n) DETACH DELETE n')
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        try:
            embedding = [0.1] * 4
            source = EntityNode(
                name='src', group_id='g1', labels=['Entity'], name_embedding=embedding
            )
            target = EntityNode(
                name='tgt', group_id='g1', labels=['Entity'], name_embedding=embedding
            )
            await driver.entity_node_ops.save(driver, source)
            await driver.entity_node_ops.save(driver, target)

            edge = EntityEdge(
                source_node_uuid=source.uuid,
                target_node_uuid=target.uuid,
                name='RELATES_TO',
                fact='src relates to tgt',
                fact_embedding=embedding,
                group_id='g1',
                created_at=utc_now(),
                attributes={'source_uuid': 'old-s', 'target_uuid': 'old-t', 'custom': 'kept'},
            )
            await driver.entity_edge_ops.save(driver, edge)

            records, _, _ = await driver.execute_query(
                'MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() '
                'RETURN e.source_uuid AS s, e.target_uuid AS t',
                uuid=edge.uuid,
            )
            assert records[0]['s'] == source.uuid
            assert records[0]['t'] == target.uuid

            # simulate an edge written by an older version
            await driver.execute_query(
                'MATCH ()-[e:RELATES_TO {uuid: $uuid}]->() '
                'SET e.source_uuid = $s, e.target_uuid = $t',
                uuid=edge.uuid,
                s='stale-source',
                t='stale-target',
            )
            loaded = await driver.entity_edge_ops.get_by_uuid(driver, edge.uuid, group_id='g1')
            assert loaded.attributes == {'custom': 'kept'}
            assert loaded.source_node_uuid == source.uuid
            assert loaded.target_node_uuid == target.uuid
        finally:
            await driver.execute_query('MATCH (n) DETACH DELETE n')
            await driver.close()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_public_clear_data_clears_group_graphs_and_skips_missing_graph(self):
        pytest.importorskip('falkordb')
        from graphiti_core.utils.maintenance.graph_data_operations import clear_data

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')
        prefix = f'test_clear_route_{uuid4().hex}'
        group_a = f'{prefix}_a'
        group_b = f'{prefix}_b'
        missing_group = f'{prefix}_missing'
        own_uuid = f'{prefix}_own'

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port, database='default_db')
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        try:
            if driver._init_task is not None:
                await driver._init_task
            await driver.execute_query(
                'CREATE (:Entity {uuid: $uuid, group_id: $group_id})',
                uuid=own_uuid,
                group_id=group_a,
            )
            await driver.client.select_graph(group_a).query(
                'CREATE (:Entity {uuid: $uuid, group_id: $group_id})',
                {'uuid': f'{prefix}_a_node', 'group_id': group_a},
            )
            await driver.client.select_graph(group_b).query(
                'CREATE (:Entity {uuid: $uuid, group_id: $group_id})',
                {'uuid': f'{prefix}_b_node', 'group_id': group_b},
            )

            await clear_data(driver, group_ids=[group_a, missing_group])

            own_records, _, _ = await driver.execute_query(
                'MATCH (n:Entity {uuid: $uuid}) RETURN count(n) AS count',
                uuid=own_uuid,
            )
            group_a_result = await driver.client.select_graph(group_a).query(
                'MATCH (n) RETURN count(n) AS count', {}
            )
            group_b_result = await driver.client.select_graph(group_b).query(
                'MATCH (n) RETURN count(n) AS count', {}
            )
            assert own_records[0]['count'] == 0
            assert group_a_result.result_set[0][0] == 0
            assert group_b_result.result_set[0][0] == 1
            assert missing_group not in await driver.client.list_graphs()
        finally:
            await driver.execute_query(
                'MATCH (n:Entity) WHERE n.uuid IN $uuids DETACH DELETE n',
                uuids=[own_uuid, f'{prefix}_a_node', f'{prefix}_b_node'],
            )
            for group_id in (group_a, group_b):
                if group_id in await driver.client.list_graphs():
                    await driver.client.select_graph(group_id).delete()
            await driver.close()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_public_clear_data_without_group_ids_keeps_base_behavior(self):
        pytest.importorskip('falkordb')
        from graphiti_core.utils.maintenance.graph_data_operations import clear_data

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')
        database = f'test_clear_all_{uuid4().hex}'

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port, database=database)
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        try:
            await driver.execute_query('CREATE (:Entity {uuid: $uuid})', uuid=database)

            await clear_data(driver)

            records, _, _ = await driver.execute_query('MATCH (n) RETURN count(n) AS count')
            assert records[0]['count'] == 0
        finally:
            if database in await driver.client.list_graphs():
                await driver.client.select_graph(database).delete()
            await driver.close()

    @pytest.mark.asyncio
    @unittest.skipIf(not HAS_FALKORDB, 'FalkorDB is not installed')
    async def test_add_triplet_writes_to_group_graph(self):
        pytest.importorskip('falkordb')
        from graphiti_core.cross_encoder.client import CrossEncoderClient
        from graphiti_core.edges import EntityEdge
        from graphiti_core.embedder.client import EmbedderClient
        from graphiti_core.graphiti import Graphiti
        from graphiti_core.llm_client import LLMClient
        from graphiti_core.nodes import EntityNode
        from graphiti_core.utils.datetime_utils import utc_now
        from tests.llm_runtime_helpers import make_llm_runtime

        falkor_host = os.getenv('FALKORDB_HOST', 'localhost')
        falkor_port = os.getenv('FALKORDB_PORT', '6379')
        prefix = f'test_add_triplet_route_{uuid4().hex}'
        group_id = f'{prefix}_group'
        database = f'{prefix}_base'

        try:
            driver = FalkorDriver(host=falkor_host, port=falkor_port, database=database)
        except Exception as e:
            pytest.skip(f'FalkorDB not available for integration test: {e}')

        embedder = MagicMock(spec=EmbedderClient)
        embedder.create = AsyncMock(return_value=[0.1, 0.2, 0.3])
        embedder.create_batch = AsyncMock(
            side_effect=lambda items: [[0.1, 0.2, 0.3] for _ in items]
        )
        llm = MagicMock(spec=LLMClient)
        llm.generate_response = AsyncMock(return_value={})
        cross_encoder = MagicMock(spec=CrossEncoderClient)
        cross_encoder.rank = AsyncMock(return_value=[])
        if driver._init_task is not None:
            await driver._init_task
        group_driver = driver.clone(database=group_id)
        group_init_task = getattr(group_driver, '_init_task', None)
        if group_init_task is not None:
            await group_init_task
        driver.clone = lambda database: group_driver
        graphiti = Graphiti(
            graph_driver=driver,
            llm_runtime=make_llm_runtime(llm),
            embedder=embedder,
            cross_encoder=cross_encoder,
        )

        try:
            source = EntityNode(name='Bob', group_id=group_id, labels=['Entity'])
            target = EntityNode(name='Beta', group_id=group_id, labels=['Entity'])
            edge = EntityEdge(
                source_node_uuid=source.uuid,
                target_node_uuid=target.uuid,
                name='OWNS',
                fact='Bob owns Beta',
                group_id=group_id,
                created_at=utc_now(),
            )
            await graphiti.add_triplet(source, edge, target)

            base_records, _, _ = await driver.execute_query('MATCH (n) RETURN count(n) AS count')
            group_records, _, _ = await driver.clone(group_id).execute_query(
                'MATCH (n:Entity) RETURN count(n) AS count'
            )
            assert base_records[0]['count'] == 0
            assert group_records[0]['count'] == 2
            search_results = await graphiti.search('Bob owns Beta', group_ids=[group_id])
            assert [result.uuid for result in search_results.edges] == [edge.uuid]
        finally:
            for graph_name in (group_id, database):
                if graph_name in await driver.client.list_graphs():
                    await driver.client.select_graph(graph_name).delete()
            await driver.close()
