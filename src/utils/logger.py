"""
Enhanced logging with dual log files and audit trail decorator.

Configures loguru to write:
- system.log: General info/debug logs
- audit.jsonl: Structured JSON-Lines for every financial decision

Provides @audit_decision decorator for capturing trading decisions.
"""

from __future__ import annotations

import functools
import json
import sys
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, ParamSpec, TypeVar

from loguru import logger

if TYPE_CHECKING:
    from src.config import LoggingSettings

P = ParamSpec("P")
R = TypeVar("R")


@dataclass
class AuditEvent:
    """
    Structured audit event for financial decisions.

    Captures all relevant information about a trading decision for
    compliance, debugging, and analysis purposes.
    """

    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    event_type: str = "trading_decision"

    # Input Data Snapshot
    symbol: str = ""
    price_at_trigger: float | None = None
    input_data: dict[str, Any] = field(default_factory=dict)

    # Model Signal
    signal: Literal["BUY", "SELL", "HOLD", "UNKNOWN"] = "UNKNOWN"
    signal_strength: float | None = None
    signal_metadata: dict[str, Any] = field(default_factory=dict)

    # Risk Check Result
    risk_approved: bool = False
    risk_check_result: Literal["APPROVED", "DENIED", "SKIPPED"] = "SKIPPED"
    risk_rejection_reason: str | None = None
    risk_metrics: dict[str, Any] = field(default_factory=dict)

    # Execution Result
    order_id: str | None = None
    execution_status: Literal["PENDING", "SUBMITTED", "FILLED", "REJECTED", "CANCELLED", "ERROR"] = "PENDING"
    execution_price: float | None = None
    execution_quantity: float | None = None
    execution_error: str | None = None

    # Function context
    function_name: str = ""
    function_args: dict[str, Any] = field(default_factory=dict)
    duration_ms: float | None = None
    exception: str | None = None

    def to_json(self) -> str:
        """Serialize the audit event to a JSON string."""
        return json.dumps(asdict(self), default=str, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuditEvent:
        """Create an AuditEvent from a dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# Module-level loggers for different purposes
_system_logger: logger.__class__ | None = None  # type: ignore[valid-type]
_audit_logger: logger.__class__ | None = None  # type: ignore[valid-type]
_is_configured: bool = False


def setup_dual_logging(
    settings: LoggingSettings | None = None,
    log_dir: Path | str | None = None,
) -> None:
    """
    Configure loguru with dual log files: system.log and audit.jsonl.

    Args:
        settings: Logging settings from config. If None, loads from config.
        log_dir: Override log directory. If None, uses settings.log_dir.

    Example:
        >>> from src.utils.logger import setup_dual_logging
        >>> setup_dual_logging()
    """
    global _system_logger, _audit_logger, _is_configured

    if settings is None:
        from src.config import get_settings
        settings = get_settings().logging

    # Determine log directory
    if log_dir is not None:
        log_path = Path(log_dir)
    else:
        log_path = settings.log_dir
    log_path.mkdir(exist_ok=True, parents=True)

    # Remove default handlers
    logger.remove()

    # Console handler with colored output for development
    logger.add(
        sys.stderr,
        format=settings.format,
        level=settings.level,
        colorize=True,
        backtrace=True,
        diagnose=True,
        filter=lambda record: "audit" not in record["extra"],
    )

    # System log file: General info/debug logs
    system_log_file = log_path / "system.log"
    logger.add(
        str(system_log_file),
        format=settings.format,
        level=settings.level,
        rotation=settings.rotation,
        retention=settings.retention,
        compression=settings.compression,
        backtrace=True,
        diagnose=True,
        enqueue=True,  # Thread-safe async logging
        filter=lambda record: "audit" not in record["extra"],
    )

    # Audit log file: Structured JSON-Lines for financial decisions
    audit_log_file = log_path / "audit.jsonl"
    logger.add(
        str(audit_log_file),
        format="{message}",  # Raw JSON, no formatting
        level="INFO",
        rotation=settings.rotation,
        retention=settings.retention,
        compression=settings.compression,
        enqueue=True,
        filter=lambda record: record["extra"].get("audit", False),
        serialize=False,  # We handle JSON serialization ourselves
    )

    # Create contextualized loggers
    _system_logger = logger.bind(audit=False)
    _audit_logger = logger.bind(audit=True)
    _is_configured = True

    _system_logger.info("Dual logging configured: system.log + audit.jsonl")


def get_system_logger() -> Any:
    """
    Get the system logger for general info/debug logs.

    Returns:
        Configured logger instance for system logs.

    Example:
        >>> log = get_system_logger()
        >>> log.info("Processing market data")
    """
    global _system_logger, _is_configured
    if not _is_configured:
        setup_dual_logging()
    return _system_logger


def get_audit_logger() -> Any:
    """
    Get the audit logger for financial decision logs.

    Returns:
        Configured logger instance for audit logs.

    Example:
        >>> audit = get_audit_logger()
        >>> audit.info(AuditEvent(symbol="AAPL", signal="BUY").to_json())
    """
    global _audit_logger, _is_configured
    if not _is_configured:
        setup_dual_logging()
    return _audit_logger


def write_audit_event(event: AuditEvent) -> None:
    """
    Write an audit event to the audit.jsonl file.

    Args:
        event: The AuditEvent to write.

    Example:
        >>> from src.utils.logger import write_audit_event, AuditEvent
        >>> event = AuditEvent(symbol="AAPL", signal="BUY", risk_approved=True)
        >>> write_audit_event(event)
    """
    audit_log = get_audit_logger()
    audit_log.info(event.to_json())


def audit_decision(
    *,
    capture_input: bool = True,
    capture_output: bool = True,
    include_args: list[str] | None = None,
    exclude_args: list[str] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Decorator to capture and audit trading/strategy function decisions.

    Wraps strategy functions to capture:
    - Input Data Snapshot (Price at trigger)
    - Model Signal (Buy/Sell)
    - Risk Check Result (Approved/Denied)
    - Execution Result (Order ID)

    The decorated function can return an AuditEvent or a dict with audit fields,
    or the decorator will create a basic audit event from the call context.

    Args:
        capture_input: Whether to capture function arguments.
        capture_output: Whether to capture function return value.
        include_args: List of argument names to include (None = all).
        exclude_args: List of argument names to exclude.

    Returns:
        Decorated function that logs audit events.

    Example:
        >>> @audit_decision()
        ... def execute_trade(symbol: str, price: float, signal: str) -> dict:
        ...     # Trading logic here
        ...     return {
        ...         "symbol": symbol,
        ...         "price_at_trigger": price,
        ...         "signal": signal,
        ...         "risk_approved": True,
        ...         "order_id": "ORD-12345",
        ...     }

        >>> @audit_decision(exclude_args=["api_key"])
        ... def strategy_decision(symbol: str, api_key: str) -> AuditEvent:
        ...     # Strategy logic
        ...     return AuditEvent(symbol=symbol, signal="BUY")
    """
    exclude_args = exclude_args or []

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            import time
            start_time = time.perf_counter()
            
            # Capture function arguments
            func_args: dict[str, Any] = {}
            if capture_input:
                # Get argument names from function signature
                import inspect
                sig = inspect.signature(func)
                bound_args = sig.bind_partial(*args, **kwargs)
                bound_args.apply_defaults()
                
                for name, value in bound_args.arguments.items():
                    if name in exclude_args:
                        continue
                    if include_args is not None and name not in include_args:
                        continue
                    # Sanitize the value for JSON serialization
                    func_args[name] = _sanitize_for_json(value)

            # Create initial audit event
            audit_event = AuditEvent(
                function_name=func.__qualname__,
                function_args=func_args,
            )

            # Extract common trading fields from arguments
            _extract_trading_fields(audit_event, func_args)

            result: R | None = None
            exception_info: str | None = None

            try:
                result = func(*args, **kwargs)

                # Process the result
                if capture_output and result is not None:
                    _update_audit_from_result(audit_event, result)

                audit_event.execution_status = "FILLED" if audit_event.order_id else "PENDING"

            except Exception as e:
                exception_info = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
                audit_event.exception = exception_info
                audit_event.execution_status = "ERROR"
                audit_event.execution_error = str(e)
                raise

            finally:
                # Calculate duration
                end_time = time.perf_counter()
                audit_event.duration_ms = round((end_time - start_time) * 1000, 3)

                # Write the audit event
                write_audit_event(audit_event)

            return result  # type: ignore[return-value]

        return wrapper

    return decorator


def _sanitize_for_json(value: Any) -> Any:
    """
    Sanitize a value for JSON serialization.

    Handles common types that aren't JSON-serializable.
    """
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if hasattr(value, "__dict__"):
        return {str(k): _sanitize_for_json(v) for k, v in value.__dict__.items() 
                if not k.startswith("_")}
    # Fallback: convert to string
    return str(value)


def _extract_trading_fields(event: AuditEvent, args: dict[str, Any]) -> None:
    """
    Extract common trading fields from function arguments.

    Looks for common parameter names and populates the audit event.
    """
    # Symbol extraction
    for key in ("symbol", "ticker", "instrument", "asset"):
        if key in args:
            event.symbol = str(args[key])
            break

    # Price extraction
    for key in ("price", "price_at_trigger", "trigger_price", "current_price", "last_price"):
        if key in args and args[key] is not None:
            try:
                event.price_at_trigger = float(args[key])
                event.input_data["price_at_trigger"] = event.price_at_trigger
            except (TypeError, ValueError):
                pass
            break

    # Signal extraction
    for key in ("signal", "action", "side", "direction"):
        if key in args:
            signal_value = str(args[key]).upper()
            if signal_value in ("BUY", "SELL", "HOLD"):
                event.signal = signal_value  # type: ignore[assignment]
            break

    # Risk approval extraction
    for key in ("risk_approved", "approved", "risk_check_passed"):
        if key in args:
            event.risk_approved = bool(args[key])
            event.risk_check_result = "APPROVED" if event.risk_approved else "DENIED"
            break

    # Store remaining relevant input data
    event.input_data.update({
        k: v for k, v in args.items()
        if k not in ("symbol", "ticker", "instrument", "asset")
    })


def _update_audit_from_result(event: AuditEvent, result: Any) -> None:
    """
    Update audit event from function result.

    Handles AuditEvent returns, dicts, and objects with relevant attributes.
    """
    if isinstance(result, AuditEvent):
        # Merge the returned AuditEvent with our captured data
        for field_name in AuditEvent.__dataclass_fields__:
            result_value = getattr(result, field_name)
            current_value = getattr(event, field_name)
            # Only update if result has a non-default value
            if result_value and (not current_value or field_name in (
                "signal", "risk_approved", "risk_check_result", "order_id",
                "execution_status", "execution_price", "execution_quantity"
            )):
                setattr(event, field_name, result_value)
        return

    # Handle dict-like results
    result_dict: dict[str, Any] = {}
    if isinstance(result, dict):
        result_dict = result
    elif hasattr(result, "__dict__"):
        result_dict = {k: v for k, v in result.__dict__.items() if not k.startswith("_")}
    elif hasattr(result, "_asdict"):  # namedtuple
        result_dict = result._asdict()
    else:
        return

    # Map result fields to audit event
    field_mappings = {
        # Symbol
        "symbol": "symbol",
        "ticker": "symbol",
        # Price
        "price_at_trigger": "price_at_trigger",
        "trigger_price": "price_at_trigger",
        "price": "price_at_trigger",
        # Signal
        "signal": "signal",
        "action": "signal",
        "side": "signal",
        # Signal strength
        "signal_strength": "signal_strength",
        "confidence": "signal_strength",
        # Risk
        "risk_approved": "risk_approved",
        "approved": "risk_approved",
        "risk_check_result": "risk_check_result",
        "risk_rejection_reason": "risk_rejection_reason",
        "rejection_reason": "risk_rejection_reason",
        # Execution
        "order_id": "order_id",
        "orderId": "order_id",
        "execution_status": "execution_status",
        "status": "execution_status",
        "execution_price": "execution_price",
        "fill_price": "execution_price",
        "filled_price": "execution_price",
        "execution_quantity": "execution_quantity",
        "quantity": "execution_quantity",
        "filled_quantity": "execution_quantity",
        "execution_error": "execution_error",
        "error": "execution_error",
    }

    for result_key, event_field in field_mappings.items():
        if result_key in result_dict and result_dict[result_key] is not None:
            value = result_dict[result_key]
            
            # Handle signal normalization
            if event_field == "signal":
                value = str(value).upper()
                if value not in ("BUY", "SELL", "HOLD", "UNKNOWN"):
                    value = "UNKNOWN"
            
            # Handle risk_check_result normalization
            if event_field == "risk_check_result":
                value = str(value).upper()
                if value not in ("APPROVED", "DENIED", "SKIPPED"):
                    value = "SKIPPED"
            
            # Handle execution_status normalization
            if event_field == "execution_status":
                value = str(value).upper()
                valid_statuses = ("PENDING", "SUBMITTED", "FILLED", "REJECTED", "CANCELLED", "ERROR")
                if value not in valid_statuses:
                    value = "PENDING"

            setattr(event, event_field, value)

    # Infer risk_check_result from risk_approved if not set
    if "risk_approved" in result_dict:
        event.risk_check_result = "APPROVED" if event.risk_approved else "DENIED"

    # Store any extra metadata
    known_keys = set(field_mappings.keys())
    extra_data = {k: _sanitize_for_json(v) for k, v in result_dict.items() if k not in known_keys}
    if extra_data:
        event.signal_metadata.update(extra_data)

