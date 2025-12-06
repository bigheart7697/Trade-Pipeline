"""
Tests for the health check module.

Tests health status, health check function, and health server functionality.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.health import HealthCheckServer, HealthStatus, check_health

if TYPE_CHECKING:
    pass


class TestHealthStatus:
    """Tests for the HealthStatus dataclass."""

    def test_health_status_creation(self) -> None:
        """Test creating a HealthStatus with all fields."""
        timestamp = datetime.now(timezone.utc)
        last_tick = datetime.now(timezone.utc)

        status = HealthStatus(
            healthy=True,
            database_connected=True,
            broker_connected=True,
            queue_size=42,
            last_tick_timestamp=last_tick,
            producer_tick_count=1000,
            consumer_insert_count=998,
            circuit_breaker_active=False,
            uptime_seconds=3600.5,
            timestamp=timestamp,
        )

        assert status.healthy is True
        assert status.database_connected is True
        assert status.broker_connected is True
        assert status.queue_size == 42
        assert status.last_tick_timestamp == last_tick
        assert status.producer_tick_count == 1000
        assert status.consumer_insert_count == 998
        assert status.circuit_breaker_active is False
        assert status.uptime_seconds == 3600.5
        assert status.timestamp == timestamp

    def test_health_status_unhealthy_when_db_disconnected(self) -> None:
        """Test that health status reflects database disconnection."""
        status = HealthStatus(
            healthy=False,
            database_connected=False,
            broker_connected=True,
            queue_size=0,
            last_tick_timestamp=None,
            producer_tick_count=0,
            consumer_insert_count=0,
            circuit_breaker_active=False,
            uptime_seconds=100.0,
        )

        assert status.healthy is False
        assert status.database_connected is False

    def test_health_status_unhealthy_when_broker_disconnected(self) -> None:
        """Test that health status reflects broker disconnection."""
        status = HealthStatus(
            healthy=False,
            database_connected=True,
            broker_connected=False,
            queue_size=0,
            last_tick_timestamp=None,
            producer_tick_count=0,
            consumer_insert_count=0,
            circuit_breaker_active=False,
            uptime_seconds=100.0,
        )

        assert status.healthy is False
        assert status.broker_connected is False

    def test_health_status_unhealthy_when_circuit_breaker_active(self) -> None:
        """Test that health status reflects circuit breaker activation."""
        status = HealthStatus(
            healthy=False,
            database_connected=True,
            broker_connected=True,
            queue_size=0,
            last_tick_timestamp=None,
            producer_tick_count=0,
            consumer_insert_count=0,
            circuit_breaker_active=True,
            uptime_seconds=100.0,
        )

        assert status.healthy is False
        assert status.circuit_breaker_active is True

    def test_health_status_to_dict(self) -> None:
        """Test converting health status to dictionary."""
        timestamp = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)
        last_tick = datetime(2024, 1, 15, 10, 29, 59, tzinfo=timezone.utc)

        status = HealthStatus(
            healthy=True,
            database_connected=True,
            broker_connected=True,
            queue_size=42,
            last_tick_timestamp=last_tick,
            producer_tick_count=1000,
            consumer_insert_count=998,
            circuit_breaker_active=False,
            uptime_seconds=3600.5,
            timestamp=timestamp,
        )

        data = status.to_dict()

        assert data["healthy"] is True
        assert data["database_connected"] is True
        assert data["broker_connected"] is True
        assert data["queue_size"] == 42
        assert data["last_tick_timestamp"] == "2024-01-15T10:29:59+00:00"
        assert data["producer_tick_count"] == 1000
        assert data["consumer_insert_count"] == 998
        assert data["circuit_breaker_active"] is False
        assert data["uptime_seconds"] == 3600.5
        assert data["timestamp"] == "2024-01-15T10:30:00+00:00"

    def test_health_status_to_dict_with_none_last_tick(self) -> None:
        """Test converting health status to dictionary when last_tick is None."""
        status = HealthStatus(
            healthy=True,
            database_connected=True,
            broker_connected=True,
            queue_size=0,
            last_tick_timestamp=None,
            producer_tick_count=0,
            consumer_insert_count=0,
            circuit_breaker_active=False,
            uptime_seconds=0.0,
        )

        data = status.to_dict()
        assert data["last_tick_timestamp"] is None

    def test_health_status_to_json(self) -> None:
        """Test converting health status to JSON string."""
        timestamp = datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)

        status = HealthStatus(
            healthy=True,
            database_connected=True,
            broker_connected=True,
            queue_size=42,
            last_tick_timestamp=None,
            producer_tick_count=1000,
            consumer_insert_count=998,
            circuit_breaker_active=False,
            uptime_seconds=3600.5,
            timestamp=timestamp,
        )

        json_str = status.to_json()
        parsed = json.loads(json_str)

        assert parsed["healthy"] is True
        assert parsed["queue_size"] == 42
        assert parsed["last_tick_timestamp"] is None

    def test_health_status_to_json_compact(self) -> None:
        """Test converting health status to compact JSON."""
        status = HealthStatus(
            healthy=True,
            database_connected=True,
            broker_connected=True,
            queue_size=0,
            last_tick_timestamp=None,
            producer_tick_count=0,
            consumer_insert_count=0,
            circuit_breaker_active=False,
            uptime_seconds=0.0,
        )

        json_str = status.to_json(indent=None)
        assert "\n" not in json_str  # Compact format

    def test_health_status_from_dict(self) -> None:
        """Test creating health status from dictionary."""
        data = {
            "healthy": True,
            "database_connected": True,
            "broker_connected": True,
            "queue_size": 42,
            "last_tick_timestamp": "2024-01-15T10:29:59+00:00",
            "producer_tick_count": 1000,
            "consumer_insert_count": 998,
            "circuit_breaker_active": False,
            "uptime_seconds": 3600.5,
            "timestamp": "2024-01-15T10:30:00+00:00",
        }

        status = HealthStatus.from_dict(data)

        assert status.healthy is True
        assert status.queue_size == 42
        assert status.last_tick_timestamp == datetime(
            2024, 1, 15, 10, 29, 59, tzinfo=timezone.utc
        )
        assert status.timestamp == datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc)

    def test_health_status_roundtrip(self) -> None:
        """Test that to_dict and from_dict are reversible."""
        original = HealthStatus(
            healthy=True,
            database_connected=True,
            broker_connected=True,
            queue_size=42,
            last_tick_timestamp=datetime(2024, 1, 15, 10, 29, 59, tzinfo=timezone.utc),
            producer_tick_count=1000,
            consumer_insert_count=998,
            circuit_breaker_active=False,
            uptime_seconds=3600.5,
            timestamp=datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        )

        data = original.to_dict()
        restored = HealthStatus.from_dict(data)

        assert restored.healthy == original.healthy
        assert restored.database_connected == original.database_connected
        assert restored.broker_connected == original.broker_connected
        assert restored.queue_size == original.queue_size
        assert restored.last_tick_timestamp == original.last_tick_timestamp
        assert restored.producer_tick_count == original.producer_tick_count
        assert restored.consumer_insert_count == original.consumer_insert_count
        assert restored.circuit_breaker_active == original.circuit_breaker_active
        assert restored.uptime_seconds == original.uptime_seconds
        assert restored.timestamp == original.timestamp


class TestCheckHealth:
    """Tests for the check_health async function."""

    @pytest.fixture
    def mock_pipeline(self) -> MagicMock:
        """Create a mock TradePipeline for testing."""
        pipeline = MagicMock()

        # Mock database manager
        pipeline._db_manager = MagicMock()
        pipeline._db_manager.health_check = AsyncMock(return_value=True)

        # Mock broker connection
        pipeline._ibkr_connection = MagicMock()
        pipeline._ibkr_connection.is_connected = True

        # Mock queue
        pipeline._queue = MagicMock()
        pipeline._queue.qsize.return_value = 42

        # Mock producer
        pipeline._producer = MagicMock()
        pipeline._producer.tick_count = 1000

        # Mock consumer
        pipeline._consumer = MagicMock()
        pipeline._consumer.total_inserted = 998

        # Mock startup time
        pipeline._startup_time = datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc)

        # Mock last tick timestamp
        pipeline._last_tick_timestamp = datetime(
            2024, 1, 15, 10, 29, 59, tzinfo=timezone.utc
        )

        # No circuit breaker by default
        pipeline._circuit_breaker = None

        return pipeline

    @pytest.mark.asyncio
    async def test_check_health_all_healthy(self, mock_pipeline: MagicMock) -> None:
        """Test health check when all components are healthy."""
        status = await check_health(mock_pipeline)

        assert status.healthy is True
        assert status.database_connected is True
        assert status.broker_connected is True
        assert status.queue_size == 42
        assert status.producer_tick_count == 1000
        assert status.consumer_insert_count == 998
        assert status.circuit_breaker_active is False
        assert status.uptime_seconds > 0

    @pytest.mark.asyncio
    async def test_check_health_database_disconnected(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health check when database is disconnected."""
        mock_pipeline._db_manager.health_check = AsyncMock(return_value=False)

        status = await check_health(mock_pipeline)

        assert status.healthy is False
        assert status.database_connected is False
        assert status.broker_connected is True

    @pytest.mark.asyncio
    async def test_check_health_database_health_check_error(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health check when database health check raises an exception."""
        mock_pipeline._db_manager.health_check = AsyncMock(
            side_effect=Exception("Connection error")
        )

        status = await check_health(mock_pipeline)

        assert status.healthy is False
        assert status.database_connected is False

    @pytest.mark.asyncio
    async def test_check_health_database_manager_none(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health check when database manager is None."""
        mock_pipeline._db_manager = None

        status = await check_health(mock_pipeline)

        assert status.healthy is False
        assert status.database_connected is False

    @pytest.mark.asyncio
    async def test_check_health_broker_disconnected(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health check when broker is disconnected."""
        mock_pipeline._ibkr_connection.is_connected = False

        status = await check_health(mock_pipeline)

        assert status.healthy is False
        assert status.database_connected is True
        assert status.broker_connected is False

    @pytest.mark.asyncio
    async def test_check_health_broker_connection_none(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health check when broker connection is None."""
        mock_pipeline._ibkr_connection = None

        status = await check_health(mock_pipeline)

        assert status.healthy is False
        assert status.broker_connected is False

    @pytest.mark.asyncio
    async def test_check_health_circuit_breaker_active(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health check when circuit breaker is active."""
        mock_pipeline._circuit_breaker = MagicMock()
        mock_pipeline._circuit_breaker.is_active = True

        status = await check_health(mock_pipeline)

        assert status.healthy is False
        assert status.database_connected is True
        assert status.broker_connected is True
        assert status.circuit_breaker_active is True

    @pytest.mark.asyncio
    async def test_check_health_queue_none(self, mock_pipeline: MagicMock) -> None:
        """Test health check when queue is None."""
        mock_pipeline._queue = None

        status = await check_health(mock_pipeline)

        assert status.queue_size == 0

    @pytest.mark.asyncio
    async def test_check_health_producer_none(self, mock_pipeline: MagicMock) -> None:
        """Test health check when producer is None."""
        mock_pipeline._producer = None

        status = await check_health(mock_pipeline)

        assert status.producer_tick_count == 0

    @pytest.mark.asyncio
    async def test_check_health_consumer_none(self, mock_pipeline: MagicMock) -> None:
        """Test health check when consumer is None."""
        mock_pipeline._consumer = None

        status = await check_health(mock_pipeline)

        assert status.consumer_insert_count == 0

    @pytest.mark.asyncio
    async def test_check_health_no_startup_time(self, mock_pipeline: MagicMock) -> None:
        """Test health check when startup time is not set."""
        mock_pipeline._startup_time = None

        status = await check_health(mock_pipeline)

        assert status.uptime_seconds == 0.0

    @pytest.mark.asyncio
    async def test_check_health_no_last_tick_timestamp(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health check when last tick timestamp is not set."""
        mock_pipeline._last_tick_timestamp = None

        status = await check_health(mock_pipeline)

        assert status.last_tick_timestamp is None


class TestHealthCheckServer:
    """Tests for the HealthCheckServer class."""

    @pytest.fixture
    def mock_pipeline(self) -> MagicMock:
        """Create a mock TradePipeline for testing."""
        pipeline = MagicMock()
        pipeline._db_manager = MagicMock()
        pipeline._db_manager.health_check = AsyncMock(return_value=True)
        pipeline._ibkr_connection = MagicMock()
        pipeline._ibkr_connection.is_connected = True
        pipeline._queue = MagicMock()
        pipeline._queue.qsize.return_value = 0
        pipeline._producer = MagicMock()
        pipeline._producer.tick_count = 0
        pipeline._consumer = MagicMock()
        pipeline._consumer.total_inserted = 0
        pipeline._startup_time = datetime.now(timezone.utc)
        pipeline._last_tick_timestamp = None
        pipeline._circuit_breaker = None
        return pipeline

    def test_health_server_initialization(self, mock_pipeline: MagicMock) -> None:
        """Test health server initialization with default values."""
        server = HealthCheckServer(pipeline=mock_pipeline)

        assert server.port == 8080
        assert server.path == "/health"
        assert server.is_running is False

    def test_health_server_custom_config(self, mock_pipeline: MagicMock) -> None:
        """Test health server initialization with custom values."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            host="127.0.0.1",
            port=9090,
            path="/healthz",
        )

        assert server.port == 9090
        assert server.path == "/healthz"

    def test_health_server_path_normalization(self, mock_pipeline: MagicMock) -> None:
        """Test that health server normalizes path with trailing slash."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            path="/health/",
        )

        assert server.path == "/health"

    def test_health_server_empty_path(self, mock_pipeline: MagicMock) -> None:
        """Test health server with empty path defaults to /health."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            path="",
        )

        assert server.path == "/health"

    @pytest.mark.asyncio
    async def test_health_server_start_stop(self, mock_pipeline: MagicMock) -> None:
        """Test starting and stopping the health server."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            port=0,  # Let OS assign a free port
        )

        await server.start()
        assert server.is_running is True

        await server.stop()
        assert server.is_running is False

    @pytest.mark.asyncio
    async def test_health_server_context_manager(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test health server as async context manager."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            port=0,
        )

        async with server:
            assert server.is_running is True

        assert server.is_running is False

    @pytest.mark.asyncio
    async def test_health_server_double_start(self, mock_pipeline: MagicMock) -> None:
        """Test that starting an already running server is safe."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            port=0,
        )

        await server.start()
        await server.start()  # Should not raise
        assert server.is_running is True

        await server.stop()

    @pytest.mark.asyncio
    async def test_health_server_double_stop(self, mock_pipeline: MagicMock) -> None:
        """Test that stopping an already stopped server is safe."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            port=0,
        )

        await server.start()
        await server.stop()
        await server.stop()  # Should not raise
        assert server.is_running is False

    @pytest.mark.asyncio
    async def test_health_server_http_response_healthy(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test HTTP response when system is healthy."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            host="127.0.0.1",
            port=0,
        )

        await server.start()

        try:
            # Get the actual port assigned
            actual_port = server._server.sockets[0].getsockname()[1]

            # Make HTTP request
            reader, writer = await asyncio.open_connection("127.0.0.1", actual_port)

            request = f"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await reader.read(4096)
            response_str = response.decode()

            # Check response
            assert "200 OK" in response_str
            assert "application/json" in response_str
            assert '"healthy": true' in response_str

            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop()

    @pytest.mark.asyncio
    async def test_health_server_http_response_unhealthy(
        self, mock_pipeline: MagicMock
    ) -> None:
        """Test HTTP response when system is unhealthy."""
        # Make database disconnected
        mock_pipeline._db_manager.health_check = AsyncMock(return_value=False)

        server = HealthCheckServer(
            pipeline=mock_pipeline,
            host="127.0.0.1",
            port=0,
        )

        await server.start()

        try:
            actual_port = server._server.sockets[0].getsockname()[1]

            reader, writer = await asyncio.open_connection("127.0.0.1", actual_port)

            request = f"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await reader.read(4096)
            response_str = response.decode()

            # Check response
            assert "503 Service Unavailable" in response_str
            assert '"healthy": false' in response_str

            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop()

    @pytest.mark.asyncio
    async def test_health_server_404_response(self, mock_pipeline: MagicMock) -> None:
        """Test 404 response for unknown paths."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            host="127.0.0.1",
            port=0,
        )

        await server.start()

        try:
            actual_port = server._server.sockets[0].getsockname()[1]

            reader, writer = await asyncio.open_connection("127.0.0.1", actual_port)

            request = f"GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await reader.read(4096)
            response_str = response.decode()

            assert "404 Not Found" in response_str

            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop()

    @pytest.mark.asyncio
    async def test_health_server_ready_endpoint(self, mock_pipeline: MagicMock) -> None:
        """Test /ready endpoint for Kubernetes readiness probe."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            host="127.0.0.1",
            port=0,
        )

        await server.start()

        try:
            actual_port = server._server.sockets[0].getsockname()[1]

            reader, writer = await asyncio.open_connection("127.0.0.1", actual_port)

            request = f"GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await reader.read(4096)
            response_str = response.decode()

            assert "200 OK" in response_str
            assert '"healthy": true' in response_str

            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop()

    @pytest.mark.asyncio
    async def test_health_server_live_endpoint(self, mock_pipeline: MagicMock) -> None:
        """Test /live endpoint for Kubernetes liveness probe."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            host="127.0.0.1",
            port=0,
        )

        await server.start()

        try:
            actual_port = server._server.sockets[0].getsockname()[1]

            reader, writer = await asyncio.open_connection("127.0.0.1", actual_port)

            request = f"GET /live HTTP/1.1\r\nHost: localhost\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await reader.read(4096)
            response_str = response.decode()

            assert "200 OK" in response_str
            assert '"alive": true' in response_str

            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop()

    @pytest.mark.asyncio
    async def test_health_server_head_request(self, mock_pipeline: MagicMock) -> None:
        """Test HEAD request returns headers only."""
        server = HealthCheckServer(
            pipeline=mock_pipeline,
            host="127.0.0.1",
            port=0,
        )

        await server.start()

        try:
            actual_port = server._server.sockets[0].getsockname()[1]

            reader, writer = await asyncio.open_connection("127.0.0.1", actual_port)

            request = f"HEAD /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
            writer.write(request.encode())
            await writer.drain()

            response = await reader.read(4096)
            response_str = response.decode()

            # HEAD should return headers but no body
            assert "200 OK" in response_str
            assert "Content-Type: application/json" in response_str
            # Body should not be present (or minimal)
            assert '"healthy"' not in response_str

            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop()


class TestHealthSettingsIntegration:
    """Tests for health settings integration."""

    def test_health_settings_defaults(self) -> None:
        """Test that health settings have correct defaults."""
        from src.config import HealthSettings

        settings = HealthSettings()

        assert settings.enabled is True
        assert settings.host == "0.0.0.0"
        assert settings.port == 8080
        assert settings.path == "/health"

    def test_health_settings_in_main_settings(self) -> None:
        """Test that health settings are part of main Settings."""
        from src.config import Settings, clear_settings_cache

        clear_settings_cache()
        settings = Settings()

        assert hasattr(settings, "health")
        assert settings.health.enabled is True
        assert settings.health.port == 8080

        clear_settings_cache()

    def test_health_settings_from_env(self) -> None:
        """Test health settings can be configured from environment."""
        from src.config import HealthSettings

        with patch.dict(
            "os.environ",
            {
                "HEALTH_ENABLED": "false",
                "HEALTH_HOST": "127.0.0.1",
                "HEALTH_PORT": "9090",
                "HEALTH_PATH": "/healthz",
            },
        ):
            settings = HealthSettings()

            assert settings.enabled is False
            assert settings.host == "127.0.0.1"
            assert settings.port == 9090
            assert settings.path == "/healthz"

