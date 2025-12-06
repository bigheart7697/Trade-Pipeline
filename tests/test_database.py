"""
Comprehensive tests for DatabaseManager in src/database/db_manager.py.

Tests cover connection management, query execution, batch inserts,
schema initialization, and context manager functionality.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import asyncpg
import pytest

from src.database.db_manager import (
    DatabaseManager,
    _db_manager,
    close_db_manager,
    get_db_manager,
)
from src.database.models import MarketTick

if TYPE_CHECKING:
    from collections.abc import Generator

    from src.config import Settings


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_database_settings(test_settings: Settings) -> Any:
    """Provide mock database settings from test_settings fixture."""
    return test_settings.database


@pytest.fixture
def db_manager(mock_database_settings: Any) -> DatabaseManager:
    """Create a DatabaseManager instance with mock settings."""
    return DatabaseManager(settings=mock_database_settings)


@pytest.fixture
def mock_pool() -> MagicMock:
    """Create a mock asyncpg Pool object."""
    pool = MagicMock(spec=asyncpg.Pool)
    pool.is_closing.return_value = False
    pool.close = AsyncMock()
    return pool


@pytest.fixture
def mock_connection() -> AsyncMock:
    """Create a mock asyncpg Connection object."""
    conn = AsyncMock(spec=asyncpg.Connection)
    conn.execute = AsyncMock(return_value="OK")
    conn.fetch = AsyncMock(return_value=[])
    conn.fetchrow = AsyncMock(return_value=None)
    conn.fetchval = AsyncMock(return_value=None)
    conn.copy_records_to_table = AsyncMock(return_value="COPY 10")
    conn.executemany = AsyncMock()
    conn.transaction = MagicMock()
    return conn


@pytest.fixture
def sample_ticks() -> list[MarketTick]:
    """Create sample MarketTick instances for testing."""
    now = datetime.now(timezone.utc)
    return [
        MarketTick(
            time=now,
            symbol="AAPL",
            price=178.50,
            size=100,
            exchange="NASDAQ",
        ),
        MarketTick(
            time=now,
            symbol="MSFT",
            price=378.20,
            size=50,
            exchange="NASDAQ",
        ),
        MarketTick(
            time=now,
            symbol="GOOGL",
            price=140.75,
            size=200,
            exchange="NASDAQ",
        ),
    ]


# =============================================================================
# TestDatabaseConnection
# =============================================================================


class TestDatabaseConnection:
    """Tests for database connection management."""

    async def test_connect_success(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test successful asyncpg pool creation."""
        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.return_value = mock_pool

            await db_manager.connect()

            # Verify pool was created with correct arguments
            mock_create_pool.assert_called_once()
            call_kwargs = mock_create_pool.call_args.kwargs
            assert "dsn" in call_kwargs or mock_create_pool.call_args.args
            assert call_kwargs.get("min_size") is not None
            assert call_kwargs.get("max_size") is not None
            assert call_kwargs.get("command_timeout") == 60.0

            # Verify manager state
            assert db_manager.is_connected is True
            assert db_manager._pool is mock_pool

    async def test_connect_already_connected(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test that connect() is idempotent when already connected."""
        db_manager._pool = mock_pool

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            await db_manager.connect()

            # Should not attempt to create a new pool
            mock_create_pool.assert_not_called()

    async def test_connect_with_retry(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test exponential backoff on connection failures."""
        # Reduce delays for testing
        db_manager._reconnect_delay = 0.01
        db_manager._max_reconnect_delay = 0.1

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            # Fail twice, then succeed
            mock_create_pool.side_effect = [
                asyncpg.PostgresError("Connection refused"),
                OSError("Network unreachable"),
                mock_pool,
            ]

            await db_manager.connect()

            # Verify retries occurred
            assert mock_create_pool.call_count == 3
            assert db_manager.is_connected is True
            # Verify reconnect state was reset on success
            assert db_manager._reconnect_attempts == 0
            assert db_manager._reconnect_delay == 1.0

    async def test_max_reconnect_attempts_exceeded(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Test that error is raised after max reconnection attempts."""
        # Reduce delays and attempts for testing
        db_manager._reconnect_delay = 0.001
        db_manager._max_reconnect_attempts = 3

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.side_effect = asyncpg.PostgresError("Connection failed")

            with pytest.raises(asyncpg.PostgresError, match="Connection failed"):
                await db_manager.connect()

            assert mock_create_pool.call_count == 3
            assert db_manager.is_connected is False

    async def test_disconnect_graceful(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test that pool closes properly on disconnect."""
        db_manager._pool = mock_pool

        await db_manager.disconnect()

        mock_pool.close.assert_called_once()
        assert db_manager._pool is None
        assert db_manager.is_connected is False

    async def test_disconnect_when_not_connected(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Test disconnect when pool is not initialized."""
        # Should not raise
        await db_manager.disconnect()
        assert db_manager._pool is None

    async def test_health_check_healthy(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test successful health check with SELECT 1."""
        db_manager._pool = mock_pool

        # Setup mock acquire context
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.fetchval.return_value = 1

        result = await db_manager.health_check()

        assert result is True
        mock_connection.fetchval.assert_called_once_with("SELECT 1")

    async def test_health_check_unhealthy(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test health check failure when query fails."""
        db_manager._pool = mock_pool

        # Setup mock acquire context to raise error
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(
            side_effect=asyncpg.PostgresError("Connection lost")
        )
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        result = await db_manager.health_check()

        assert result is False

    async def test_health_check_wrong_value(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test health check returns False when SELECT 1 returns unexpected value."""
        db_manager._pool = mock_pool

        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.fetchval.return_value = 0  # Unexpected value

        result = await db_manager.health_check()

        assert result is False

    async def test_is_connected_property(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test is_connected property reflects pool state."""
        # No pool
        assert db_manager.is_connected is False

        # Pool connected
        db_manager._pool = mock_pool
        mock_pool.is_closing.return_value = False
        assert db_manager.is_connected is True

        # Pool closing
        mock_pool.is_closing.return_value = True
        assert db_manager.is_connected is False

    async def test_pool_property_raises_when_not_initialized(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Test pool property raises RuntimeError when not initialized."""
        with pytest.raises(RuntimeError, match="Database pool not initialized"):
            _ = db_manager.pool


# =============================================================================
# TestDatabaseQueries
# =============================================================================


class TestDatabaseQueries:
    """Tests for query execution methods."""

    async def test_execute_query(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test execute() method with mocked connection."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.execute.return_value = "INSERT 0 1"

        result = await db_manager.execute(
            "INSERT INTO market_ticks (time, symbol, price, size, exchange) VALUES ($1, $2, $3, $4, $5)",
            datetime.now(timezone.utc),
            "AAPL",
            178.50,
            100,
            "NASDAQ",
        )

        assert result == "INSERT 0 1"
        mock_connection.execute.assert_called_once()

    async def test_execute_with_parameters(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test execute() passes parameters correctly."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        await db_manager.execute(
            "UPDATE market_ticks SET price = $1 WHERE symbol = $2",
            180.00,
            "AAPL",
        )

        mock_connection.execute.assert_called_once_with(
            "UPDATE market_ticks SET price = $1 WHERE symbol = $2",
            180.00,
            "AAPL",
        )

    async def test_fetch_multiple_rows(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test fetch() returns list of records."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # Create mock records
        mock_records = [
            {"symbol": "AAPL", "price": 178.50, "size": 100},
            {"symbol": "MSFT", "price": 378.20, "size": 50},
            {"symbol": "GOOGL", "price": 140.75, "size": 200},
        ]
        mock_connection.fetch.return_value = mock_records

        result = await db_manager.fetch(
            "SELECT symbol, price, size FROM market_ticks WHERE exchange = $1",
            "NASDAQ",
        )

        assert result == mock_records
        assert len(result) == 3
        mock_connection.fetch.assert_called_once_with(
            "SELECT symbol, price, size FROM market_ticks WHERE exchange = $1",
            "NASDAQ",
        )

    async def test_fetch_empty_result(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test fetch() returns empty list when no rows match."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.fetch.return_value = []

        result = await db_manager.fetch("SELECT * FROM market_ticks WHERE symbol = $1", "INVALID")

        assert result == []

    async def test_fetchrow_single_row(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test fetchrow() returns single record."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        mock_record = {"symbol": "AAPL", "price": 178.50, "count": 1000}
        mock_connection.fetchrow.return_value = mock_record

        result = await db_manager.fetchrow(
            "SELECT symbol, price, count(*) as count FROM market_ticks WHERE symbol = $1 GROUP BY symbol, price",
            "AAPL",
        )

        assert result == mock_record
        mock_connection.fetchrow.assert_called_once()

    async def test_fetchrow_returns_none(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test fetchrow() returns None when no row matches."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.fetchrow.return_value = None

        result = await db_manager.fetchrow(
            "SELECT * FROM market_ticks WHERE symbol = $1",
            "NONEXISTENT",
        )

        assert result is None

    async def test_fetchval_single_value(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test fetchval() returns scalar value."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.fetchval.return_value = 42

        result = await db_manager.fetchval("SELECT COUNT(*) FROM market_ticks")

        assert result == 42
        mock_connection.fetchval.assert_called_once_with("SELECT COUNT(*) FROM market_ticks")

    async def test_fetchval_with_parameters(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test fetchval() with query parameters."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.fetchval.return_value = 178.50

        result = await db_manager.fetchval(
            "SELECT MAX(price) FROM market_ticks WHERE symbol = $1",
            "AAPL",
        )

        assert result == 178.50
        mock_connection.fetchval.assert_called_once_with(
            "SELECT MAX(price) FROM market_ticks WHERE symbol = $1",
            "AAPL",
        )

    async def test_acquire_ensures_connection(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test that acquire() calls _ensure_connection."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        with patch.object(db_manager, "_ensure_connection", new_callable=AsyncMock) as mock_ensure:
            async with db_manager.acquire() as conn:
                assert conn is mock_connection

            mock_ensure.assert_called_once()

    async def test_acquire_reconnects_on_connection_error(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test that acquire() handles connection errors and clears pool."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(
            side_effect=asyncpg.PostgresConnectionError("Connection lost")
        )
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        with pytest.raises(asyncpg.PostgresConnectionError):
            async with db_manager.acquire():
                pass

        # Pool should be cleared for reconnection
        assert db_manager._pool is None


# =============================================================================
# TestBatchInsertTicks
# =============================================================================


class TestBatchInsertTicks:
    """Tests for batch_insert_ticks method."""

    async def test_batch_insert_success(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
        sample_ticks: list[MarketTick],
    ) -> None:
        """Test successful COPY protocol insert."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.copy_records_to_table.return_value = "COPY 3"

        count = await db_manager.batch_insert_ticks(sample_ticks)

        assert count == 3
        mock_connection.copy_records_to_table.assert_called_once()
        call_kwargs = mock_connection.copy_records_to_table.call_args.kwargs
        assert call_kwargs["table_name"] == "market_ticks"
        assert call_kwargs["columns"] == ("time", "symbol", "price", "size", "exchange")
        assert len(call_kwargs["records"]) == 3

    async def test_batch_insert_empty_list(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test that empty tick list returns 0 without database call."""
        db_manager._pool = mock_pool

        count = await db_manager.batch_insert_ticks([])

        assert count == 0
        # Pool acquire should not be called for empty list
        mock_pool.acquire.assert_not_called()

    async def test_batch_insert_duplicate_handling(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
        sample_ticks: list[MarketTick],
    ) -> None:
        """Test fallback to INSERT ON CONFLICT when duplicates exist."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # First attempt with COPY fails with unique violation
        mock_connection.copy_records_to_table.side_effect = asyncpg.UniqueViolationError(
            "duplicate key value violates unique constraint"
        )

        count = await db_manager.batch_insert_ticks(sample_ticks)

        # Should fall back to executemany with upsert
        assert count == 3
        mock_connection.executemany.assert_called_once()
        # Verify the upsert query was used
        call_args = mock_connection.executemany.call_args
        assert "ON CONFLICT" in call_args[0][0]

    async def test_batch_insert_connection_error(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
        sample_ticks: list[MarketTick],
    ) -> None:
        """Test reconnection behavior on connection failure during insert."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(
            side_effect=asyncpg.PostgresConnectionError("Connection lost")
        )
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        with pytest.raises(asyncpg.PostgresConnectionError):
            await db_manager.batch_insert_ticks(sample_ticks)

        # Pool should be cleared
        assert db_manager._pool is None

    async def test_batch_insert_record_conversion(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
        sample_ticks: list[MarketTick],
    ) -> None:
        """Test that MarketTick models are correctly converted to tuples."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)
        mock_connection.copy_records_to_table.return_value = "COPY 3"

        await db_manager.batch_insert_ticks(sample_ticks)

        # Verify records are tuples in correct order
        call_kwargs = mock_connection.copy_records_to_table.call_args.kwargs
        records = call_kwargs["records"]
        for record, tick in zip(records, sample_ticks):
            assert record == (tick.time, tick.symbol, tick.price, tick.size, tick.exchange)


# =============================================================================
# TestSchemaInit
# =============================================================================


class TestSchemaInit:
    """Tests for schema initialization."""

    async def test_init_schema_success(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
        tmp_path: Path,
    ) -> None:
        """Test schema file read and execution."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # Create mock transaction context
        mock_transaction = AsyncMock()
        mock_transaction.__aenter__ = AsyncMock()
        mock_transaction.__aexit__ = AsyncMock()
        mock_connection.transaction.return_value = mock_transaction

        # Create test schema file
        schema_content = """
        CREATE TABLE IF NOT EXISTS test_table (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL
        );
        """
        schema_file = tmp_path / "test_schema.sql"
        schema_file.write_text(schema_content)

        await db_manager.init_schema(schema_path=schema_file)

        # Verify schema was executed
        mock_connection.execute.assert_called_once_with(schema_content)

    async def test_init_schema_default_path(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test init_schema uses default schema.sql path when not specified."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        mock_transaction = AsyncMock()
        mock_transaction.__aenter__ = AsyncMock()
        mock_transaction.__aexit__ = AsyncMock()
        mock_connection.transaction.return_value = mock_transaction

        # The default schema.sql exists in the project
        await db_manager.init_schema()

        # Verify execute was called (schema content from actual file)
        mock_connection.execute.assert_called_once()
        executed_sql = mock_connection.execute.call_args[0][0]
        assert "CREATE TABLE" in executed_sql
        assert "market_ticks" in executed_sql

    async def test_init_schema_file_not_found(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test FileNotFoundError raised for missing schema file."""
        db_manager._pool = mock_pool
        nonexistent_path = Path("/nonexistent/schema.sql")

        with pytest.raises(FileNotFoundError, match="Schema file not found"):
            await db_manager.init_schema(schema_path=nonexistent_path)

    async def test_init_schema_in_transaction(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
        tmp_path: Path,
    ) -> None:
        """Test that schema execution occurs within a transaction."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        mock_transaction = AsyncMock()
        mock_transaction.__aenter__ = AsyncMock()
        mock_transaction.__aexit__ = AsyncMock()
        mock_connection.transaction.return_value = mock_transaction

        schema_file = tmp_path / "test_schema.sql"
        schema_file.write_text("CREATE TABLE test (id INT);")

        await db_manager.init_schema(schema_path=schema_file)

        # Verify transaction was used
        mock_connection.transaction.assert_called_once()
        mock_transaction.__aenter__.assert_called_once()
        mock_transaction.__aexit__.assert_called_once()


# =============================================================================
# TestContextManager
# =============================================================================


class TestContextManager:
    """Tests for async context manager and singleton pattern."""

    async def test_async_context_manager_enter(
        self,
        mock_database_settings: Any,
        mock_pool: MagicMock,
    ) -> None:
        """Test __aenter__ connects to database."""
        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.return_value = mock_pool

            async with DatabaseManager(settings=mock_database_settings) as db:
                assert db.is_connected is True
                mock_create_pool.assert_called_once()

    async def test_async_context_manager_exit(
        self,
        mock_database_settings: Any,
        mock_pool: MagicMock,
    ) -> None:
        """Test __aexit__ disconnects from database."""
        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.return_value = mock_pool

            async with DatabaseManager(settings=mock_database_settings) as db:
                pass

            mock_pool.close.assert_called_once()

    async def test_async_context_manager_exit_on_exception(
        self,
        mock_database_settings: Any,
        mock_pool: MagicMock,
    ) -> None:
        """Test __aexit__ still disconnects when exception occurs."""
        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.return_value = mock_pool

            with pytest.raises(ValueError):
                async with DatabaseManager(settings=mock_database_settings) as db:
                    raise ValueError("Test error")

            # Pool should still be closed
            mock_pool.close.assert_called_once()

    async def test_global_singleton_creates_instance(
        self,
        mock_database_settings: Any,
        mock_pool: MagicMock,
    ) -> None:
        """Test get_db_manager() creates singleton instance."""
        # Reset global singleton
        import src.database.db_manager as db_module

        db_module._db_manager = None

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.return_value = mock_pool
            with patch("src.database.db_manager.get_settings") as mock_get_settings:
                mock_get_settings.return_value.database = mock_database_settings

                db1 = await get_db_manager()

                assert db1 is not None
                assert db1.is_connected is True

                # Clean up
                await close_db_manager()

    async def test_global_singleton_returns_same_instance(
        self,
        mock_database_settings: Any,
        mock_pool: MagicMock,
    ) -> None:
        """Test get_db_manager() returns same instance on subsequent calls."""
        import src.database.db_manager as db_module

        db_module._db_manager = None

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.return_value = mock_pool
            with patch("src.database.db_manager.get_settings") as mock_get_settings:
                mock_get_settings.return_value.database = mock_database_settings

                db1 = await get_db_manager()
                db2 = await get_db_manager()

                assert db1 is db2
                # create_pool should only be called once
                assert mock_create_pool.call_count == 1

                await close_db_manager()

    async def test_close_db_manager(
        self,
        mock_database_settings: Any,
        mock_pool: MagicMock,
    ) -> None:
        """Test close_db_manager() closes and clears singleton."""
        import src.database.db_manager as db_module

        db_module._db_manager = None

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.return_value = mock_pool
            with patch("src.database.db_manager.get_settings") as mock_get_settings:
                mock_get_settings.return_value.database = mock_database_settings

                await get_db_manager()
                await close_db_manager()

                assert db_module._db_manager is None
                mock_pool.close.assert_called_once()

    async def test_close_db_manager_when_not_initialized(self) -> None:
        """Test close_db_manager() handles uninitialized state gracefully."""
        import src.database.db_manager as db_module

        db_module._db_manager = None

        # Should not raise
        await close_db_manager()
        assert db_module._db_manager is None


# =============================================================================
# TestConnectionSetup
# =============================================================================


class TestConnectionSetup:
    """Tests for connection setup and configuration."""

    async def test_setup_connection_sets_timezone(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Test that _setup_connection sets timezone to UTC."""
        mock_conn = AsyncMock(spec=asyncpg.Connection)

        await db_manager._setup_connection(mock_conn)

        mock_conn.execute.assert_called_once_with("SET timezone TO 'UTC'")

    async def test_ensure_connection_when_connected(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test _ensure_connection does nothing when already connected."""
        db_manager._pool = mock_pool

        with patch.object(db_manager, "connect", new_callable=AsyncMock) as mock_connect:
            await db_manager._ensure_connection()

            mock_connect.assert_not_called()

    async def test_ensure_connection_when_disconnected(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test _ensure_connection calls connect when disconnected."""
        # Pool not initialized
        db_manager._pool = None

        with patch.object(db_manager, "connect", new_callable=AsyncMock) as mock_connect:
            await db_manager._ensure_connection()

            mock_connect.assert_called_once()


# =============================================================================
# TestEdgeCases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    async def test_concurrent_connect_attempts(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test that concurrent connect() calls are properly serialized."""
        connection_count = 0

        async def slow_create_pool(*args: Any, **kwargs: Any) -> MagicMock:
            nonlocal connection_count
            connection_count += 1
            await asyncio.sleep(0.01)  # Simulate slow connection
            return mock_pool

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.side_effect = slow_create_pool

            # Start multiple concurrent connect attempts
            await asyncio.gather(
                db_manager.connect(),
                db_manager.connect(),
                db_manager.connect(),
            )

            # Should only create one pool due to lock
            assert connection_count == 1

    async def test_exponential_backoff_calculation(
        self,
        db_manager: DatabaseManager,
    ) -> None:
        """Test that reconnect delay follows exponential backoff pattern."""
        db_manager._reconnect_delay = 1.0
        db_manager._max_reconnect_delay = 60.0
        db_manager._max_reconnect_attempts = 10

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.side_effect = asyncpg.PostgresError("Connection failed")

            with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
                with pytest.raises(asyncpg.PostgresError):
                    await db_manager.connect()

                # Verify exponential backoff delays
                sleep_calls = [call.args[0] for call in mock_sleep.call_args_list]
                # Should see delays: 1, 2, 4, 8, 16, 32, 60, 60, 60
                assert len(sleep_calls) == 9  # 10 attempts - 1 (no sleep after last failure)

    async def test_oserror_triggers_retry(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test that OSError triggers retry logic."""
        db_manager._reconnect_delay = 0.001

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.side_effect = [
                OSError("Network error"),
                mock_pool,
            ]

            await db_manager.connect()

            assert mock_create_pool.call_count == 2
            assert db_manager.is_connected is True

    async def test_connection_error_triggers_retry(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
    ) -> None:
        """Test that ConnectionError triggers retry logic."""
        db_manager._reconnect_delay = 0.001

        with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
            mock_create_pool.side_effect = [
                ConnectionError("Connection refused"),
                mock_pool,
            ]

            await db_manager.connect()

            assert mock_create_pool.call_count == 2
            assert db_manager.is_connected is True

    async def test_large_batch_insert(
        self,
        db_manager: DatabaseManager,
        mock_pool: MagicMock,
        mock_connection: AsyncMock,
    ) -> None:
        """Test batch insert with large number of ticks."""
        db_manager._pool = mock_pool
        mock_pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_connection)
        mock_pool.acquire.return_value.__aexit__ = AsyncMock(return_value=None)

        # Create 1000 ticks
        now = datetime.now(timezone.utc)
        large_batch = [
            MarketTick(
                time=now,
                symbol=f"SYM{i}",
                price=100.0 + i * 0.01,
                size=100,
                exchange="NYSE",
            )
            for i in range(1000)
        ]

        mock_connection.copy_records_to_table.return_value = "COPY 1000"

        count = await db_manager.batch_insert_ticks(large_batch)

        assert count == 1000
        call_kwargs = mock_connection.copy_records_to_table.call_args.kwargs
        assert len(call_kwargs["records"]) == 1000

