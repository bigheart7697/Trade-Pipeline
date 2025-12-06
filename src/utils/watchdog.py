"""
Systemd Watchdog Integration.

Provides a utility class for integrating with Linux systemd's
watchdog and readiness notification mechanisms via sd_notify.

Usage:
    >>> from src.utils.watchdog import SystemdWatchdog
    >>> watchdog = SystemdWatchdog()
    >>> watchdog.notify_ready()  # Signal service is ready
    >>> watchdog.beat()          # Send watchdog heartbeat
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    import sdnotify


class SystemdWatchdog:
    """
    Utility class for systemd watchdog and readiness notifications.

    This class wraps the sdnotify library to provide a clean interface
    for sending notifications to systemd. It handles the case where
    the application is not running under systemd (e.g., during development)
    by gracefully logging instead of failing.

    Attributes:
        _notifier: The sdnotify SystemdNotifier instance.
        _enabled: Whether systemd notifications are enabled.

    Example:
        >>> watchdog = SystemdWatchdog()
        >>> watchdog.notify_ready()  # Tell systemd we're ready
        >>> while running:
        ...     do_work()
        ...     watchdog.beat()  # Keep systemd happy
    """

    def __init__(self) -> None:
        """
        Initialize the SystemdWatchdog.

        Creates an sdnotify notifier instance. If sdnotify is not available
        or the NOTIFY_SOCKET environment variable is not set (meaning we're
        not running under systemd), notifications will be logged but not sent.
        """
        self._notifier: sdnotify.SystemdNotifier | None = None
        self._enabled: bool = False

        try:
            import os

            import sdnotify as sd

            # Check if we're running under systemd with watchdog enabled
            if os.environ.get("NOTIFY_SOCKET"):
                self._notifier = sd.SystemdNotifier()
                self._enabled = True
                logger.info("Systemd watchdog integration enabled")
            else:
                logger.debug(
                    "NOTIFY_SOCKET not set - systemd notifications disabled "
                    "(not running under systemd or Type!=notify)"
                )
        except ImportError:
            logger.warning(
                "sdnotify package not installed - systemd notifications disabled"
            )
        except Exception as e:
            logger.warning(f"Failed to initialize systemd notifier: {e}")

    @property
    def enabled(self) -> bool:
        """
        Check if systemd notifications are enabled.

        Returns:
            True if running under systemd with notification socket available.
        """
        return self._enabled

    def notify_ready(self) -> None:
        """
        Send READY=1 notification to systemd.

        This signals that the service has completed its startup sequence
        and is ready to handle requests. For systemd services with Type=notify,
        this is required before systemd considers the service started.

        If not running under systemd, this logs the event at debug level.
        """
        if self._enabled and self._notifier is not None:
            try:
                self._notifier.notify("READY=1")
                logger.info("Sent READY=1 to systemd")
            except Exception as e:
                logger.error(f"Failed to send READY=1 to systemd: {e}")
        else:
            logger.debug("READY=1 (systemd notifications disabled)")

    def beat(self) -> None:
        """
        Send WATCHDOG=1 heartbeat notification to systemd.

        This resets the systemd watchdog timer. If the service doesn't
        send this notification within the configured WatchdogSec interval,
        systemd will consider the service unresponsive and take action
        (typically restarting the service).

        This method is designed to be called frequently (e.g., every 10s
        for a WatchdogSec=30 configuration) from a background task.

        If not running under systemd, this logs the event at trace level
        to avoid log spam.
        """
        if self._enabled and self._notifier is not None:
            try:
                self._notifier.notify("WATCHDOG=1")
                logger.trace("Sent WATCHDOG=1 heartbeat to systemd")
            except Exception as e:
                logger.error(f"Failed to send WATCHDOG=1 to systemd: {e}")
        else:
            # Use trace level to avoid log spam during development
            logger.trace("WATCHDOG=1 heartbeat (systemd notifications disabled)")

    def notify_stopping(self) -> None:
        """
        Send STOPPING=1 notification to systemd.

        This signals that the service is beginning its shutdown sequence.
        This is optional but helps systemd understand the service state.
        """
        if self._enabled and self._notifier is not None:
            try:
                self._notifier.notify("STOPPING=1")
                logger.info("Sent STOPPING=1 to systemd")
            except Exception as e:
                logger.error(f"Failed to send STOPPING=1 to systemd: {e}")
        else:
            logger.debug("STOPPING=1 (systemd notifications disabled)")

    def notify_status(self, status: str) -> None:
        """
        Send a status message to systemd.

        This updates the status string shown in 'systemctl status' output.
        Useful for providing visibility into what the service is doing.

        Args:
            status: Human-readable status message.

        Example:
            >>> watchdog.notify_status("Processing 1000 ticks/sec")
        """
        if self._enabled and self._notifier is not None:
            try:
                self._notifier.notify(f"STATUS={status}")
                logger.debug(f"Sent STATUS={status} to systemd")
            except Exception as e:
                logger.error(f"Failed to send STATUS to systemd: {e}")
        else:
            logger.debug(f"STATUS={status} (systemd notifications disabled)")


# Module-level singleton for convenience
_watchdog_instance: SystemdWatchdog | None = None


def get_watchdog() -> SystemdWatchdog:
    """
    Get the global SystemdWatchdog instance.

    Creates the instance on first call (lazy initialization).

    Returns:
        The global SystemdWatchdog instance.

    Example:
        >>> from src.utils.watchdog import get_watchdog
        >>> get_watchdog().notify_ready()
    """
    global _watchdog_instance
    if _watchdog_instance is None:
        _watchdog_instance = SystemdWatchdog()
    return _watchdog_instance

