"""
Asynchronous database manager for Trade Pipeline.

Provides connection pooling with automatic reconnection,
optimized bulk inserts using COPY protocol, and TimescaleDB support.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import asyncpg
from loguru import logger

from src.config import DatabaseSettings, get_settings
from src.database.models import MarketTick

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from asyncpg import Connection, Pool


class DatabaseManager:
    """
    Async database manager with connection pooling and automatic reconnection.

    Uses asyncpg for high-performance PostgreSQL operations with TimescaleDB.
    Implements automatic reconnection on connection failures.

    Attributes:
        settings: Database configuration settings.
        pool: The asyncpg connection pool (None until connect() is called).

    Example:
        >>> async with DatabaseManager() as db:
        ...     await db.batch_insert_ticks(ticks)
    """

    # Column order for market_ticks table
    MARKET_TICKS_COLUMNS = ("time", "symbol", "price", "size", "exchange")

    def __init__(self, settings: DatabaseSettings | None = None) -> None:
        """
        Initialize the database manager.

        Args:
            settings: Database settings. If None, loads from config.
        """
        self.settings = settings or get_settings().database
        self._pool: Pool | None = None
        self._reconnect_lock = asyncio.Lock()
        self._reconnect_delay = 1.0  # Initial delay in seconds
        self._max_reconnect_delay = 60.0  # Maximum delay between attempts
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 10

    @property
    def pool(self) -> Pool:
        """
        Get the connection pool.

        Raises:
            RuntimeError: If pool is not initialized.
        """
        if self._pool is None:
            raise RuntimeError(
                "Database pool not initialized. Call connect() first or use async context manager."
            )
        return self._pool

    @property
    def is_connected(self) -> bool:
        """Check if the pool is connected and healthy."""
        return self._pool is not None and not self._pool.is_closing()

    async def connect(self) -> None:
        """
        Establish the connection pool.

        Creates an asyncpg connection pool with the configured settings.
        Implements exponential backoff for connection retries.

        Raises:
            asyncpg.PostgresError: If connection fails after all retries.
        """
        if self.is_connected:
            logger.debug("Database pool already connected")
            return

        async with self._reconnect_lock:
            # Double-check after acquiring lock
            if self.is_connected:
                return

            while self._reconnect_attempts < self._max_reconnect_attempts:
                try:
                    self._pool = await asyncpg.create_pool(
                        dsn=self.settings.async_dsn,
                        min_size=self.settings.min_pool_size,
                        max_size=self.settings.max_pool_size,
                        command_timeout=60.0,
                        # Connection setup callback for custom types
                        setup=self._setup_connection,
                    )
                    self._reconnect_attempts = 0
                    self._reconnect_delay = 1.0
                    logger.info(
                        "Database pool connected",
                        host=self.settings.host,
                        database=self.settings.name,
                        pool_size=f"{self.settings.min_pool_size}-{self.settings.max_pool_size}",
                    )
                    return

                except (asyncpg.PostgresError, OSError, ConnectionError) as e:
                    self._reconnect_attempts += 1
                    logger.warning(
                        f"Database connection failed (attempt {self._reconnect_attempts}/"
                        f"{self._max_reconnect_attempts}): {e}"
                    )

                    if self._reconnect_attempts >= self._max_reconnect_attempts:
                        logger.error("Max reconnection attempts reached")
                        raise

                    # Exponential backoff with jitter
                    await asyncio.sleep(self._reconnect_delay)
                    self._reconnect_delay = min(
                        self._reconnect_delay * 2,
                        self._max_reconnect_delay,
                    )

    async def disconnect(self) -> None:
        """
        Close the connection pool gracefully.

        Waits for all active connections to be released before closing.
        """
        if self._pool is not None:
            logger.info("Closing database pool")
            await self._pool.close()
            self._pool = None
            logger.info("Database pool closed")

    async def _setup_connection(self, connection: Connection) -> None:
        """
        Setup callback for new connections.

        Called for each new connection in the pool.
        Use for custom type codecs or session settings.

        Args:
            connection: The new asyncpg connection.
        """
        # Set timezone to UTC for consistency
        await connection.execute("SET timezone TO 'UTC'")

    async def _ensure_connection(self) -> None:
        """
        Ensure the pool is connected, attempting reconnection if needed.

        This is called before operations to handle dropped connections.
        """
        if not self.is_connected:
            logger.warning("Database connection lost, attempting reconnection")
            await self.connect()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[Connection]:
        """
        Acquire a connection from the pool with automatic reconnection.

        Yields:
            An asyncpg connection from the pool.

        Raises:
            RuntimeError: If unable to acquire connection after retries.

        Example:
            >>> async with db.acquire() as conn:
            ...     result = await conn.fetch("SELECT * FROM market_ticks LIMIT 10")
        """
        await self._ensure_connection()

        try:
            async with self.pool.acquire() as connection:
                yield connection
        except (asyncpg.PostgresConnectionError, ConnectionError) as e:
            logger.error(f"Connection error during operation: {e}")
            # Mark pool as needing reconnection
            self._pool = None
            raise

    async def execute(self, query: str, *args: Any) -> str:
        """
        Execute a SQL query with automatic reconnection.

        Args:
            query: SQL query string.
            *args: Query parameters.

        Returns:
            Command status string.
        """
        async with self.acquire() as conn:
            return await conn.execute(query, *args)

    async def fetch(self, query: str, *args: Any) -> list[asyncpg.Record]:
        """
        Fetch multiple rows with automatic reconnection.

        Args:
            query: SQL query string.
            *args: Query parameters.

        Returns:
            List of record objects.
        """
        async with self.acquire() as conn:
            return await conn.fetch(query, *args)

    async def fetchrow(self, query: str, *args: Any) -> asyncpg.Record | None:
        """
        Fetch a single row with automatic reconnection.

        Args:
            query: SQL query string.
            *args: Query parameters.

        Returns:
            Single record or None.
        """
        async with self.acquire() as conn:
            return await conn.fetchrow(query, *args)

    async def fetchval(self, query: str, *args: Any) -> Any:
        """
        Fetch a single value with automatic reconnection.

        Args:
            query: SQL query string.
            *args: Query parameters.

        Returns:
            Single value from first column of first row.
        """
        async with self.acquire() as conn:
            return await conn.fetchval(query, *args)

    async def batch_insert_ticks(self, ticks: Sequence[MarketTick]) -> int:
        """
        Bulk insert market ticks using PostgreSQL COPY protocol.

        Uses asyncpg's copy_records_to_table for maximum insert performance.
        This is significantly faster than individual INSERT statements.

        Args:
            ticks: Sequence of MarketTick models to insert.

        Returns:
            Number of records inserted.

        Raises:
            ValueError: If ticks sequence is empty.
            asyncpg.PostgresError: On database errors.

        Example:
            >>> ticks = [
            ...     MarketTick(time=now, symbol="AAPL", price=178.50, size=100, exchange="NASDAQ"),
            ...     MarketTick(time=now, symbol="MSFT", price=378.20, size=50, exchange="NASDAQ"),
            ... ]
            >>> count = await db.batch_insert_ticks(ticks)
            >>> print(f"Inserted {count} ticks")
        """
        if not ticks:
            logger.warning("batch_insert_ticks called with empty sequence")
            return 0

        # Convert Pydantic models to tuples for COPY
        records = MarketTick.to_records(ticks)

        async with self.acquire() as conn:
            try:
                # Use COPY protocol for bulk insert (much faster than INSERT)
                result = await conn.copy_records_to_table(
                    table_name="market_ticks",
                    records=records,
                    columns=self.MARKET_TICKS_COLUMNS,
                )
                # Result format: "COPY <count>"
                count = int(result.split()[1])
                logger.debug(f"Inserted {count} ticks via COPY")
                return count

            except asyncpg.UniqueViolationError as e:
                logger.warning(f"Duplicate tick(s) skipped: {e}")
                # Fall back to INSERT ... ON CONFLICT for partial success
                return await self._insert_ticks_with_conflict(conn, records)

    async def _insert_ticks_with_conflict(
        self,
        conn: Connection,
        records: list[tuple[Any, ...]],
    ) -> int:
        """
        Insert ticks with conflict handling (upsert behavior).

        Used as fallback when COPY encounters duplicates.

        Args:
            conn: Active database connection.
            records: List of record tuples.

        Returns:
            Number of records inserted/updated.
        """
        query = """
            INSERT INTO market_ticks (time, symbol, price, size, exchange)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (time, symbol) DO UPDATE SET
                price = EXCLUDED.price,
                size = EXCLUDED.size,
                exchange = EXCLUDED.exchange
        """
        # executemany for batch operations
        await conn.executemany(query, records)
        return len(records)

    async def init_schema(self, schema_path: Path | None = None) -> None:
        """
        Initialize the database schema from SQL file.

        Args:
            schema_path: Path to schema SQL file. Defaults to schema.sql in this package.

        Raises:
            FileNotFoundError: If schema file doesn't exist.
        """
        if schema_path is None:
            schema_path = Path(__file__).parent / "schema.sql"

        if not schema_path.exists():
            raise FileNotFoundError(f"Schema file not found: {schema_path}")

        schema_sql = schema_path.read_text()

        async with self.acquire() as conn:
            # Execute schema in a transaction
            async with conn.transaction():
                await conn.execute(schema_sql)

        logger.info(f"Database schema initialized from {schema_path}")

    async def health_check(self) -> bool:
        """
        Check database connectivity and health.

        Returns:
            True if database is healthy, False otherwise.
        """
        try:
            result = await self.fetchval("SELECT 1")
            return result == 1
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False

    async def __aenter__(self) -> DatabaseManager:
        """Async context manager entry - connects to database."""
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Async context manager exit - disconnects from database."""
        await self.disconnect()


# Module-level singleton instance (optional pattern)
_db_manager: DatabaseManager | None = None


async def get_db_manager() -> DatabaseManager:
    """
    Get or create the global DatabaseManager instance.

    Provides a singleton pattern for application-wide database access.

    Returns:
        The global DatabaseManager instance.

    Example:
        >>> db = await get_db_manager()
        >>> await db.batch_insert_ticks(ticks)
    """
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
        await _db_manager.connect()
    return _db_manager


async def close_db_manager() -> None:
    """
    Close the global DatabaseManager instance.

    Should be called during application shutdown.
    """
    global _db_manager
    if _db_manager is not None:
        await _db_manager.disconnect()
        _db_manager = None

