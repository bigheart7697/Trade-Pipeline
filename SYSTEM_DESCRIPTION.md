# Titan Algorithmic Trading Engine - Comprehensive System Description

## Executive Summary

**Titan Algorithmic Trading Engine** is a production-grade, high-frequency automated trading system built in Python 3.11+, designed for real-money execution through Interactive Brokers (IBKR). The system implements an institutional-grade architecture featuring real-time market data ingestion, a pluggable strategy framework, comprehensive risk management with sub-500ms circuit breakers, and reliable order execution with state reconciliation.

---

## Architecture Overview

### Core Design Patterns

1. **Producer-Consumer Pattern**: Decoupled market data ingestion where a lightweight listener feeds a bounded async queue, consumed by a batched database writer
2. **Abstract Base Classes (ABCs)**: Strict interface contracts (`IStrategy`, `IRiskManager`, `IExecutionHandler`) enforced at instantiation time
3. **Strategy Pattern**: Pluggable trading strategies that implement the `IStrategy` interface
4. **Singleton Pattern**: Global settings, metrics collector, and database manager instances
5. **Event-Driven Architecture**: Callback-based event handling mimicking the `ib_insync` event system

### Technology Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| Runtime | Python 3.11+ | Async-first with type hints |
| Broker API | `ib_insync` | Interactive Brokers connectivity |
| Database | TimescaleDB (PostgreSQL) | Time-series tick storage with hypertable partitioning |
| Validation | Pydantic + Pandera | Runtime type validation + DataFrame statistical validation |
| Configuration | `pydantic-settings` | Environment-based config with strict typing |
| Logging | Loguru | Structured logging with secret redaction |
| Metrics | Prometheus (`prometheus-client`) | Observability and monitoring |
| Caching | Redis (optional) | Risk state persistence |

---

## Module-by-Module Description

### 1. Main Entry Point (`src/main.py`)

**Class: `TradePipeline`** — The central orchestrator managing the complete lifecycle:

- **Initialization**: Creates database pool, IBKR connection, producer/consumer tasks, and per-symbol strategy instances
- **Signal Handling**: Graceful shutdown on SIGINT/SIGTERM with queue draining (guarantees no data loss)
- **Components Managed**:
  - `DatabaseManager` — Connection pool
  - `IBKRConnection` or `MockIBKRConnection` — Broker connectivity
  - `MarketDataProducer` — Tick listener
  - `MarketDataConsumer` — Batched database writer
  - `BollingerReversionStrategy` instances (one per symbol)
  - `HealthCheckServer` — HTTP health endpoint
  - Systemd watchdog integration for service monitoring

**Configurable Parameters**:
- `queue_size`: 10,000 ticks (bounded buffer)
- `batch_size`: 100 ticks per database write
- `flush_interval`: 1 second max between flushes
- `shutdown_timeout`: 30 seconds for graceful shutdown

---

### 2. Configuration System (`src/config.py`)

**Hierarchical Pydantic Settings** loaded from environment variables / `.env` file:

| Settings Class | Prefix | Key Parameters |
|---------------|--------|----------------|
| `IBKRSettings` | `IBKR_` | host, port (7497 paper / 7496 live), client_id, timeout |
| `DatabaseSettings` | `DB_` | host, port, user, password, pool sizes (5-20), SSL mode |
| `TradingSettings` | `TRADING_` | environment, mode (LIVE/SHADOW), max_position_size, max_daily_loss, paper_trading |
| `StrategySettings` | `STRATEGY_` | window (20), std_dev (2.0), exit_std_dev (0.5) |
| `RiskSettings` | `RISK_` | max_order_size_usd (5000), daily_loss_pct (2%), market hours |
| `LoggingSettings` | `LOG_` | level, rotation, retention, compression |
| `HealthSettings` | `HEALTH_` | enabled, host, port (8080), path |
| `MetricsSettings` | `METRICS_` | enabled, port (9090) |

**Security**: Passwords stored as `SecretStr`, safe logging methods mask credentials.

---

### 3. Interface Contracts (`src/interfaces.py`)

**Abstract Base Classes** that define the system's contracts:

#### `IStrategy`
```python
@abstractmethod
def calculate_signals(self, tick: MarketTick) -> list[SignalEvent]
async def on_tick(self, tick: MarketTick) -> list[SignalEvent]
```
- Receives `MarketTick` objects, returns `SignalEvent` with direction (LONG/SHORT/FLAT) and strength (0.0-1.0)
- Callback hooks: `on_order_filled()`, `on_order_rejected()`

#### `IRiskManager`
```python
@abstractmethod
def check_risk(self, signal: SignalEvent, current_price: float) -> OrderEvent | RejectedSignal
def calculate_position_size(self, signal: SignalEvent, current_price: float) -> int
def update_on_fill(self, result: ExecutionResult) -> None
async def emergency_stop(self) -> bool
```

#### `IExecutionHandler`
```python
@abstractmethod
async def execute_order(self, order: OrderEvent) -> ExecutionResult
async def cancel_order(self, order_id: int) -> bool
async def cancel_all_orders(self) -> int
```

**Event Data Classes** (all frozen/immutable):
- `MarketTick` — symbol, price, size, timestamp, exchange
- `SignalEvent` — symbol, direction, strength, timestamp, strategy_id, metadata
- `OrderEvent` — symbol, action, quantity, order_type, limit/stop prices
- `ExecutionResult` — success, order_id, filled_quantity, avg_fill_price, error_message
- `RejectedSignal` — original signal, rejection reason, details

---

### 4. Market Data Ingestion (`src/ingestion/pipeline.py`)

#### `MarketDataProducer`
- **Role**: Ultra-lightweight listener subscribed to IBKR tick streams
- **Validation**: Dual-layer (Pandera schema + statistical fat-finger detection)
- **Fat-Finger Detection**: Rejects ticks deviating >10% from 50-tick rolling mean
- **Output**: Validated `TickSchema` objects into bounded `asyncio.Queue`
- **Zero Database Logic**: Critical for latency — only validation and queuing

#### `MarketDataConsumer`
- **Role**: Batched database writer
- **Dual-Threshold Flushing**: Batch size (100) OR time interval (1 sec), whichever comes first
- **COPY Protocol**: Uses PostgreSQL COPY for bulk inserts (10x+ faster than INSERT)
- **Error Recovery**: Failed batches re-queued for retry

---

### 5. Data Validation (`src/validation/market_schema.py`)

#### `TickSchema` (Pandera DataFrameModel)
- price: float > 0
- size: int ≥ 0
- timestamp: timezone-aware (UTC)
- symbol: non-null string
- exchange: nullable string

#### `TickValidator`
- Stateful validator with rolling price history per symbol
- **Fat-Finger Algorithm**: Maintains `deque(maxlen=50)` of recent prices; rejects if `|price - rolling_mean| / rolling_mean > 0.10`
- Batch validation returns (valid_df, list of errors) without raising

---

### 6. Trading Strategy (`src/strategies/mean_reversion.py`)

#### `MeanReversionStrategy` (alias: `BollingerReversionStrategy`)

**Algorithm**: Bollinger Bands-style mean reversion

**Parameters**:
- `window`: Lookback period (default: 20 ticks)
- `std_dev`: Entry threshold (default: 2.0 standard deviations)
- `exit_std_dev`: Exit threshold (default: 0.5 standard deviations)

**Entry Logic**:
- **LONG**: Price < lower_band (mean - std_dev × σ)
- **SHORT**: Price > upper_band (mean + std_dev × σ)

**Exit Logic**:
- **Close LONG**: Price ≥ mean
- **Close SHORT**: Price ≤ mean

**State Management**:
- Position state: FLAT / LONG / SHORT
- Rolling price deque with `maxlen=window`
- Warm-up period (no signals until `len(prices) >= window`)

**Signal Metadata Includes**: mean, std, upper_band, lower_band, z_score

---

### 7. Risk Management (`src/risk/risk_manager.py`)

#### `RiskManager` (implements `IRiskManager`)

**Pre-Trade Validation Rules**:
1. **Max Order Size**: Reject if `quantity × price > $5,000`
2. **Daily Loss Limit**: Reject if `|daily_loss| > 2% of account equity`
3. **Market Hours**: Reject outside 9:30 AM – 3:55 PM Eastern (handles DST)

**Position Tracking**:
- FIFO accounting for realized P&L calculation
- Tracks `_positions: dict[symbol, quantity]` and `_entry_prices: dict[symbol, list[(price, qty)]]`

**Kill Switch (`emergency_stop()`)**:
- Calls `ib.reqGlobalCancel()`
- Verification loop: polls `openTrades()` every 1 second
- Returns `True` when all orders cancelled, `False` (CRITICAL alert) if zombie orders remain after 10 seconds

**State Persistence**:
- JSON file (`data/risk_state.json`) or Redis
- Persists: daily P&L, positions, entry prices, realized P&L
- Auto-reset on new trading day

---

### 8. Circuit Breaker (`src/risk/circuit_breaker.py`)

**Flash Crash Protection** with sub-500ms response time target

#### `CircuitBreakerConfig`
| Parameter | Default | Description |
|-----------|---------|-------------|
| `price_drop_threshold_pct` | 5.0% | Trigger threshold |
| `lookback_window_seconds` | 1.0 | Detection window |
| `cooldown_seconds` | 300 (5 min) | Minimum time before manual reset |
| `max_response_time_ms` | 500 | Target response time |

**Detection Algorithm**:
- Maintains `SymbolPriceHistory` per symbol (deque with pruning)
- Calculates `max_drop_pct = (max_price_in_window - current_price) / max_price_in_window × 100`
- Triggers if `max_drop_pct >= threshold`

**When Triggered**:
1. Sets `_active = True`
2. Logs CRITICAL alert
3. Increments Prometheus counter
4. Executes optional callback

**Reset**:
- `reset()`: Respects cooldown period
- `force_reset()`: Bypasses cooldown (danger)

---

### 9. Order Execution (`src/execution/order_manager.py`)

#### `OrderExecutor` (implements `IExecutionHandler`)

**Reliable Submission (`submit_order_reliable()`)**:
- Submits order via `ib.placeOrder()`
- Waits for acknowledgement (exit from `PendingSubmit` state)
- **Timeout**: 5 seconds → auto-cancels order, raises `OrderTimeoutError`

**State Reconciliation**:
- Background task every 30 seconds
- Calls `ib.reqOpenOrders()` to sync with IBKR source of truth
- Detects and logs `STATE DRIFT` for:
  - Local orders missing from IBKR
  - Status mismatches
  - Fill quantity discrepancies

**Order Status Tracking**:
- `OrderState` model with status enum (PENDING_SUBMIT → SUBMITTED → FILLED / CANCELLED / INACTIVE)
- Real-time updates via `orderStatusEvent` callback

---

### 10. Broker Connectivity (`src/brokers/`)

#### `IBKRConnection` (`ib_connector.py`)
- **Watchdog Loop**: Checks `ib.isConnected()` every 5 seconds
- **Auto-Reconnect**: Exponential backoff (2s → 5 min max)
- **Event Signaling**: `connected_event` / `disconnected_event` (asyncio.Event)
- **Error Handling**: Categorizes IBKR error codes (connectivity, warnings, system messages)

#### `MockIBKRConnection` (`mock_broker.py`)
- Drop-in replacement for SHADOW mode testing
- **Slippage Simulation**: Configurable basis points (default: 1 bp = 0.01%)
- **Latency Simulation**: Configurable delay (default: 200ms)
- **Market Data Simulation**: Random price movements around base prices
- Fully mimics `ib_insync.IB` event interface (`+=` / `-=` operators)

---

### 11. Database Layer (`src/database/`)

#### `DatabaseManager` (`db_manager.py`)
- **Connection Pool**: `asyncpg` with min/max sizes (5-20)
- **Auto-Reconnect**: Exponential backoff (max 10 attempts)
- **Bulk Insert**: `copy_records_to_table()` using PostgreSQL COPY protocol
- **Conflict Handling**: Falls back to `INSERT ... ON CONFLICT DO UPDATE`

#### Schema (`schema.sql`)
- TimescaleDB hypertable: `market_ticks(time, symbol, price, size, exchange)`
- Primary key: `(time, symbol)`
- Automatic partitioning by time

#### Models (`models.py`)
- `MarketTick`: Immutable Pydantic model for database records
- `TickSchema`: Validation model for incoming IBKR data
- `TickSchema.from_ibkr_ticker()`: Factory from `ib_insync.Ticker`

---

### 12. Backtest Engine (`src/backtest/engine.py`)

#### `BacktestEngine`
**Design**: Mimics `IBKRConnection` interface exactly — strategy code is unaware of live vs. backtest mode

**Capabilities**:
- Tick-by-tick replay from TimescaleDB
- Simulated order execution with configurable latency/slippage
- FIFO position tracking and P&L calculation
- Equity curve recording

**Performance Metrics Calculated**:
- Total/winning/losing trades
- Win rate, average win/loss
- Profit factor (gross profit / gross loss)
- Maximum drawdown (percentage and duration)
- Annualized Sharpe ratio

**Output**: JSON file with all trades and metrics

---

### 13. Observability

#### Health Check (`src/health.py`)
- HTTP server on port 8080
- Endpoints: `/health`, `/ready`, `/live`
- Returns JSON with: healthy, database_connected, broker_connected, queue_size, producer_tick_count, circuit_breaker_active, uptime_seconds

#### Prometheus Metrics (`src/metrics.py`)
| Metric Type | Name | Labels |
|-------------|------|--------|
| Counter | `trading_ticks_received_total` | symbol |
| Counter | `trading_ticks_inserted_total` | — |
| Counter | `trading_orders_submitted_total` | symbol, action |
| Counter | `trading_orders_filled_total` | symbol, action |
| Counter | `trading_orders_rejected_total` | reason |
| Counter | `trading_circuit_breaker_triggered_total` | — |
| Gauge | `trading_queue_size` | — |
| Gauge | `trading_active_orders` | — |
| Gauge | `trading_daily_pnl_usd` | — |
| Histogram | `trading_tick_processing_latency_seconds` | — |
| Histogram | `trading_order_fill_latency_seconds` | — |

---

### 14. Operational Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| **LIVE** | Real IBKR connection, real orders | Production trading |
| **SHADOW** | Real market data, simulated execution | Strategy validation |
| **PAPER** | IBKR paper trading infrastructure | Integration testing |
| **BACKTEST** | Historical data replay | Strategy development |

---

## Data Flow

```
IBKR Gateway → MarketDataProducer → Pandera Validation → Fat-Finger Check → AsyncQueue
                                                                               ↓
                                                              MarketDataConsumer → COPY → TimescaleDB
                                                                               ↓
                                                              Strategy.on_tick() → SignalEvent
                                                                               ↓
                                                              RiskManager.check_risk() → OrderEvent/RejectedSignal
                                                                               ↓
                                                              CircuitBreaker.check_price()
                                                                               ↓
                                                              OrderExecutor.execute_order() → IBKR
```

---

## Key Design Decisions

1. **Why TimescaleDB?** Hypertable partitioning, 10-20x compression, PostgreSQL compatibility
2. **Why Producer-Consumer?** Decoupled latency, backpressure handling, batch efficiency
3. **Why Pydantic + Pandera?** Runtime + DataFrame-level validation with statistical checks
4. **Why ABCs?** Fail-fast on missing methods at instantiation, not runtime
5. **Why asyncio?** Non-blocking I/O for high-frequency tick processing

---

## Limitations & Areas for Improvement

1. **Single Strategy Type**: Only Bollinger mean reversion implemented; framework supports others but no alternatives provided
2. **No Portfolio Optimization**: Position sizing is simple (signal_strength × max_order_size / price)
3. **No Multi-Asset Correlation**: Each symbol traded independently
4. **No Order Types Beyond Market**: Framework supports LIMIT/STOP but strategy only uses MARKET
5. **No Partial Fills Handling**: Assumes full fills
6. **No Commission Modeling**: Backtest ignores commissions
7. **Circuit Breaker Per-Symbol Only**: No portfolio-wide circuit breaker
8. **No Slippage Model in Live**: Only in SHADOW/BACKTEST modes
9. **Redis Optional**: Risk state defaults to JSON file (single-instance limitation)

---

## Test Coverage

Tests in `tests/` directory cover:
- Configuration loading (`test_config.py`)
- Database operations (`test_database.py`)
- Flash crash circuit breaker (`test_flash_crash.py`)
- Health check endpoint (`test_health.py`)
- Integration tests (`test_integration.py`)
- Logging redaction (`test_logging_redaction.py`)
- Market data consumer (`test_market_data_consumer.py`)
- Mean reversion math (`test_mean_reversion_math.py`)
- Prometheus metrics (`test_metrics.py`)
- Order executor (`test_order_executor.py`)
- Risk manager (`test_risk_manager.py`)

---

## Deployment

- **Docker**: Multi-stage build with `Dockerfile` and `docker-compose.yml`
- **Systemd**: Watchdog integration via `sdnotify`
- **Kubernetes**: Health/ready/live probes supported
- **Dashboard**: Streamlit dashboard in `dashboard/` (optional)

---

## Usage Examples

### Starting the Pipeline
```bash
# With default symbols
python -m src.main

# With custom symbols
TRADING_SYMBOLS="AAPL,MSFT,GOOGL" python -m src.main

# In SHADOW mode (simulated execution)
TRADING_MODE=SHADOW python -m src.main
```

### Running Backtest
```python
from src.backtest import BacktestEngine, BacktestConfig
from datetime import date

config = BacktestConfig(
    start_date=date(2024, 1, 1),
    end_date=date(2024, 6, 30),
    symbols=["AAPL", "MSFT"],
    initial_capital=100000.0,
    slippage_bps=1.0,
)

engine = BacktestEngine(db_manager=db, config=config)
await engine.connect()
engine.on_tick = strategy.process_tick
results = await engine.run_backtest()
results.save("backtest_results.json")
```

---

## Questions This Document Enables

This description provides sufficient context for an LLM to answer:

1. **Suitability Assessment**: "Is this system suitable for [HFT/swing trading/crypto/options]?"
2. **Feature Gaps**: "What would need to be added for [multi-strategy/portfolio optimization/ML integration]?"
3. **Architectural Changes**: "How would I modify this for [horizontal scaling/multiple brokers/cloud deployment]?"
4. **Code Understanding**: "How does [component X] work? Where is [feature Y] implemented?"
5. **Conversion Potential**: "Can this be converted to [Rust/Go/async Rust] for lower latency?"

