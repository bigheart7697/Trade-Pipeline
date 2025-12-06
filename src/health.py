"""
Health check module for monitoring the trading pipeline.

Provides:
- HealthStatus dataclass with comprehensive system health information
- check_health() async function for aggregating component health
- HealthCheckServer for HTTP endpoint exposure (Kubernetes/load balancer compatible)

The health endpoint returns JSON suitable for:
- Kubernetes liveness/readiness probes
- Load balancer health checks
- Monitoring dashboards
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from src.main import TradePipeline


@dataclass
class HealthStatus:
    """
    Comprehensive health status for the trading pipeline.

    Aggregates health information from all pipeline components
    into a single status report.

    Attributes:
        healthy: Overall system health (True if all critical components healthy).
        database_connected: Whether database connection is active.
        broker_connected: Whether broker connection is active.
        queue_size: Current number of items in the tick queue.
        last_tick_timestamp: Timestamp of the most recently received tick.
        producer_tick_count: Total ticks received by the producer.
        consumer_insert_count: Total ticks inserted by the consumer.
        circuit_breaker_active: Whether circuit breaker is currently triggered.
        uptime_seconds: Time since pipeline startup in seconds.
        timestamp: When this health check was performed.

    Example:
        >>> status = HealthStatus(
        ...     healthy=True,
        ...     database_connected=True,
        ...     broker_connected=True,
        ...     queue_size=42,
        ...     last_tick_timestamp=datetime.now(timezone.utc),
        ...     producer_tick_count=1000,
        ...     consumer_insert_count=998,
        ...     circuit_breaker_active=False,
        ...     uptime_seconds=3600.5,
        ...     timestamp=datetime.now(timezone.utc),
        ... )
        >>> print(status.to_json())
    """

    healthy: bool
    database_connected: bool
    broker_connected: bool
    queue_size: int
    last_tick_timestamp: datetime | None
    producer_tick_count: int
    consumer_insert_count: int
    circuit_breaker_active: bool
    uptime_seconds: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        """
        Convert health status to a dictionary.

        Handles datetime serialization to ISO format strings.

        Returns:
            Dictionary representation of the health status.
        """
        data = asdict(self)
        # Serialize datetimes to ISO format
        data["timestamp"] = self.timestamp.isoformat()
        data["last_tick_timestamp"] = (
            self.last_tick_timestamp.isoformat()
            if self.last_tick_timestamp
            else None
        )
        return data

    def to_json(self, indent: int | None = 2) -> str:
        """
        Convert health status to JSON string.

        Args:
            indent: JSON indentation level (None for compact).

        Returns:
            JSON string representation of the health status.
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HealthStatus":
        """
        Create HealthStatus from a dictionary.

        Handles datetime parsing from ISO format strings.

        Args:
            data: Dictionary with health status data.

        Returns:
            HealthStatus instance.
        """
        # Parse datetime strings
        timestamp = data.get("timestamp")
        if isinstance(timestamp, str):
            data["timestamp"] = datetime.fromisoformat(timestamp)

        last_tick = data.get("last_tick_timestamp")
        if isinstance(last_tick, str):
            data["last_tick_timestamp"] = datetime.fromisoformat(last_tick)

        return cls(**data)


async def check_health(pipeline: "TradePipeline") -> HealthStatus:
    """
    Perform a comprehensive health check of the trading pipeline.

    Checks all pipeline components and aggregates their status
    into a single HealthStatus object.

    Args:
        pipeline: The TradePipeline instance to check.

    Returns:
        HealthStatus with current health information.

    Example:
        >>> status = await check_health(pipeline)
        >>> if not status.healthy:
        ...     logger.warning("Pipeline unhealthy", status=status.to_dict())
    """
    # Check database connection
    database_connected = False
    if pipeline._db_manager is not None:
        try:
            database_connected = await pipeline._db_manager.health_check()
        except Exception as e:
            logger.warning(f"Database health check failed: {e}")
            database_connected = False

    # Check broker connection
    broker_connected = False
    if pipeline._ibkr_connection is not None:
        try:
            broker_connected = pipeline._ibkr_connection.is_connected
        except Exception as e:
            logger.warning(f"Broker connection check failed: {e}")
            broker_connected = False

    # Get queue size
    queue_size = 0
    if pipeline._queue is not None:
        queue_size = pipeline._queue.qsize()

    # Get producer statistics
    producer_tick_count = 0
    if pipeline._producer is not None:
        producer_tick_count = pipeline._producer.tick_count

    # Get consumer statistics
    consumer_insert_count = 0
    if pipeline._consumer is not None:
        consumer_insert_count = pipeline._consumer.total_inserted

    # Get last tick timestamp from pipeline
    last_tick_timestamp = getattr(pipeline, "_last_tick_timestamp", None)

    # Check circuit breaker status
    circuit_breaker_active = False
    if hasattr(pipeline, "_circuit_breaker") and pipeline._circuit_breaker is not None:
        circuit_breaker_active = pipeline._circuit_breaker.is_active

    # Calculate uptime
    uptime_seconds = 0.0
    startup_time = getattr(pipeline, "_startup_time", None)
    if startup_time is not None:
        uptime_seconds = (datetime.now(timezone.utc) - startup_time).total_seconds()

    # Determine overall health
    # System is healthy if database and broker are connected and circuit breaker is not active
    healthy = database_connected and broker_connected and not circuit_breaker_active

    return HealthStatus(
        healthy=healthy,
        database_connected=database_connected,
        broker_connected=broker_connected,
        queue_size=queue_size,
        last_tick_timestamp=last_tick_timestamp,
        producer_tick_count=producer_tick_count,
        consumer_insert_count=consumer_insert_count,
        circuit_breaker_active=circuit_breaker_active,
        uptime_seconds=uptime_seconds,
        timestamp=datetime.now(timezone.utc),
    )


class HealthCheckServer:
    """
    HTTP server for health check endpoint.

    Provides a simple HTTP endpoint for health checks, suitable for:
    - Kubernetes liveness/readiness probes
    - Load balancer health checks
    - Monitoring systems

    Uses aiohttp for async HTTP handling.

    Attributes:
        pipeline: The TradePipeline to monitor.
        host: Host address to bind to.
        port: Port number to listen on.
        path: URL path for the health endpoint.

    Example:
        >>> server = HealthCheckServer(
        ...     pipeline=pipeline,
        ...     host="0.0.0.0",
        ...     port=8080,
        ...     path="/health",
        ... )
        >>> await server.start()
        >>> # Server now responding at http://0.0.0.0:8080/health
        >>> await server.stop()
    """

    def __init__(
        self,
        pipeline: "TradePipeline",
        *,
        host: str = "0.0.0.0",
        port: int = 8080,
        path: str = "/health",
    ) -> None:
        """
        Initialize the health check server.

        Args:
            pipeline: The TradePipeline instance to monitor.
            host: Host address to bind to (default: "0.0.0.0").
            port: Port number to listen on (default: 8080).
            path: URL path for health endpoint (default: "/health").
        """
        self._pipeline = pipeline
        self._host = host
        self._port = port
        self._path = path.rstrip("/") or "/health"

        self._server: asyncio.Server | None = None
        self._running = False

        logger.info(
            "HealthCheckServer initialized",
            host=host,
            port=port,
            path=self._path,
        )

    @property
    def is_running(self) -> bool:
        """Check if the server is currently running."""
        return self._running

    @property
    def port(self) -> int:
        """Get the configured port number."""
        return self._port

    @property
    def path(self) -> str:
        """Get the configured health check path."""
        return self._path

    async def _handle_request(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """
        Handle an incoming HTTP request.

        Parses the HTTP request and responds with health status
        for the configured path, or 404 for other paths.

        Args:
            reader: Stream reader for the connection.
            writer: Stream writer for the connection.
        """
        try:
            # Read the HTTP request line
            request_line = await asyncio.wait_for(
                reader.readline(),
                timeout=5.0,
            )
            request_str = request_line.decode("utf-8").strip()

            # Parse the request
            parts = request_str.split()
            if len(parts) >= 2:
                method = parts[0]
                request_path = parts[1].split("?")[0]  # Remove query string
            else:
                method = "UNKNOWN"
                request_path = "/"

            # Read remaining headers (we don't need them but must consume)
            while True:
                line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if line == b"\r\n" or line == b"\n" or line == b"":
                    break

            # Handle the request
            if request_path == self._path and method in ("GET", "HEAD"):
                await self._send_health_response(writer, method == "HEAD")
            elif request_path == "/ready" and method in ("GET", "HEAD"):
                # Kubernetes readiness probe - same as health
                await self._send_health_response(writer, method == "HEAD")
            elif request_path == "/live" and method in ("GET", "HEAD"):
                # Kubernetes liveness probe - simpler check
                await self._send_liveness_response(writer, method == "HEAD")
            else:
                await self._send_404_response(writer)

        except asyncio.TimeoutError:
            logger.debug("Health check request timed out")
        except Exception as e:
            logger.debug(f"Error handling health check request: {e}")
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_health_response(
        self,
        writer: asyncio.StreamWriter,
        head_only: bool = False,
    ) -> None:
        """
        Send the health check response.

        Args:
            writer: Stream writer for the response.
            head_only: If True, send only headers (HEAD request).
        """
        try:
            status = await check_health(self._pipeline)
            body = status.to_json().encode("utf-8")

            # Determine HTTP status code
            http_status = "200 OK" if status.healthy else "503 Service Unavailable"

            # Build response
            response = (
                f"HTTP/1.1 {http_status}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n"
                f"\r\n"
            ).encode("utf-8")

            if head_only:
                writer.write(response)
            else:
                writer.write(response + body)

            await writer.drain()

        except Exception as e:
            logger.error(f"Error sending health response: {e}")
            await self._send_500_response(writer)

    async def _send_liveness_response(
        self,
        writer: asyncio.StreamWriter,
        head_only: bool = False,
    ) -> None:
        """
        Send a simple liveness response (always 200 if server is running).

        Args:
            writer: Stream writer for the response.
            head_only: If True, send only headers (HEAD request).
        """
        body = b'{"alive": true}'

        response = (
            f"HTTP/1.1 200 OK\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("utf-8")

        if head_only:
            writer.write(response)
        else:
            writer.write(response + body)

        await writer.drain()

    async def _send_404_response(self, writer: asyncio.StreamWriter) -> None:
        """Send a 404 Not Found response."""
        body = b'{"error": "Not Found"}'

        response = (
            f"HTTP/1.1 404 Not Found\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("utf-8")

        writer.write(response + body)
        await writer.drain()

    async def _send_500_response(self, writer: asyncio.StreamWriter) -> None:
        """Send a 500 Internal Server Error response."""
        body = b'{"error": "Internal Server Error"}'

        response = (
            f"HTTP/1.1 500 Internal Server Error\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("utf-8")

        writer.write(response + body)
        await writer.drain()

    async def start(self) -> None:
        """
        Start the health check HTTP server.

        Binds to the configured host and port and begins
        accepting connections.

        Raises:
            OSError: If the port is already in use.
        """
        if self._running:
            logger.warning("HealthCheckServer already running")
            return

        try:
            self._server = await asyncio.start_server(
                self._handle_request,
                host=self._host,
                port=self._port,
            )
            self._running = True

            logger.success(
                "HealthCheckServer started",
                host=self._host,
                port=self._port,
                health_path=self._path,
                ready_path="/ready",
                live_path="/live",
            )

        except OSError as e:
            logger.error(f"Failed to start HealthCheckServer: {e}")
            raise

    async def stop(self) -> None:
        """
        Stop the health check HTTP server.

        Gracefully closes the server and waits for existing
        connections to complete.
        """
        if not self._running:
            return

        self._running = False

        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

        logger.info("HealthCheckServer stopped")

    async def __aenter__(self) -> "HealthCheckServer":
        """Async context manager entry."""
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        """Async context manager exit."""
        await self.stop()

