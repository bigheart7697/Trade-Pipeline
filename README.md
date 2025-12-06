# Titan Algorithmic Engine

<div align="center">

**High-Reliability Automated Trading System**

*Institutional-Grade Risk Management • Sub-Second Circuit Breakers • Real-Time Market Data Ingestion*

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![TimescaleDB](https://img.shields.io/badge/database-TimescaleDB-orange.svg)](https://www.timescale.com/)
[![Interactive Brokers](https://img.shields.io/badge/broker-IBKR-red.svg)](https://www.interactivebrokers.com/)

</div>

---

## ⚠️ DISCLAIMER

> **USE AT YOUR OWN RISK. This software executes real financial transactions.**
>
> This system is designed to interact with live financial markets through Interactive Brokers. Algorithmic trading involves substantial risk of loss and is not suitable for all investors. Past performance is not indicative of future results.
>
> **Before deploying in LIVE mode:**
> - Thoroughly test all strategies in PAPER and SHADOW modes
> - Understand all risk parameters and circuit breaker thresholds
> - Ensure compliance with all applicable regulations
> - Maintain human oversight at all times
>
> The authors and contributors assume no liability for financial losses incurred through the use of this software.

---

## Architecture Overview

The Titan Algorithmic Engine is built on a modular, fault-tolerant architecture designed for high-frequency data ingestion and low-latency trade execution with multiple layers of risk protection.

```mermaid
flowchart TB
    subgraph External["External Services"]
        IBKR["🏦 IBKR Gateway\n(TWS API)"]
        MARKET["📊 Market Data\n(Real-time Ticks)"]
    end

    subgraph Ingestion["Data Ingestion Layer"]
        PRODUCER["📡 Market Data Producer\n(Lightweight Listener)"]
        QUEUE["📬 Async Queue\n(Bounded Buffer)"]
        VALIDATOR["🔍 Pandera Validator\n(Schema + Fat Finger)"]
        CONSUMER["💾 Market Data Consumer\n(Batch Writer)"]
    end

    subgraph Storage["Persistence Layer"]
        TIMESCALE["🗄️ TimescaleDB\n(Hypertable Partitions)"]
        REDIS["⚡ Redis\n(Risk State Cache)"]
    end

    subgraph Engine["Strategy Engine"]
        STRATEGY["🧠 Strategy Engine\n(Bollinger Reversion)"]
        SIGNALS["📶 Signal Generation"]
    end

    subgraph Risk["Risk Gatekeeper"]
        RISKMAN["🛡️ Risk Manager\n(Pre-Trade Validation)"]
        CIRCUIT["⚡ Circuit Breaker\n(Flash Crash Detection)"]
        KILLSWITCH["🚨 Kill Switch\n(Emergency Stop)"]
    end

    subgraph Execution["Execution Layer"]
        ORDERMAN["📋 Order Manager\n(State Reconciliation)"]
        EXECUTOR["⚙️ Order Executor\n(Reliable Submission)"]
    end

    subgraph Monitoring["Monitoring & Observability"]
        DASHBOARD["📈 Streamlit Dashboard"]
        METRICS["📊 Prometheus Metrics"]
        HEALTH["❤️ Health Check Server"]
        LOGS["📝 Audit Logs\n(Redacted)"]
    end

    IBKR <--> MARKET
    MARKET --> PRODUCER
    PRODUCER --> VALIDATOR
    VALIDATOR --> QUEUE
    QUEUE --> CONSUMER
    CONSUMER --> TIMESCALE
    
    TIMESCALE --> STRATEGY
    STRATEGY --> SIGNALS
    SIGNALS --> RISKMAN
    
    RISKMAN <--> REDIS
    RISKMAN --> CIRCUIT
    CIRCUIT --> KILLSWITCH
    
    RISKMAN -->|Approved| ORDERMAN
    ORDERMAN --> EXECUTOR
    EXECUTOR --> IBKR
    
    TIMESCALE --> DASHBOARD
    REDIS --> DASHBOARD
    STRATEGY --> METRICS
    RISKMAN --> METRICS
    ORDERMAN --> HEALTH
    
    RISKMAN --> LOGS
    KILLSWITCH --> LOGS
    EXECUTOR --> LOGS

    style KILLSWITCH fill:#ff4444,stroke:#cc0000,color:#fff
    style CIRCUIT fill:#ff8800,stroke:#cc6600,color:#fff
    style RISKMAN fill:#ffcc00,stroke:#aa9900,color:#000
    style TIMESCALE fill:#4488ff,stroke:#2266cc,color:#fff
```

### Core Components

| Component | Description |
|-----------|-------------|
| **Market Data Producer** | Lightweight async listener subscribed to IBKR tick streams |
| **Pandera Validator** | Schema enforcement + rolling statistical anomaly detection |
| **TimescaleDB** | Time-series optimized PostgreSQL with automatic partitioning |
| **Strategy Engine** | Pluggable strategy framework with Bollinger Band mean reversion |
| **Risk Manager** | Pre-trade validation: position limits, daily loss, market hours |
| **Circuit Breaker** | Sub-500ms flash crash detection with automatic order cancellation |
| **Order Manager** | Reliable submission with timeout handling and state reconciliation |

---

## Quick Start (Docker)

### Prerequisites

- Docker Engine 20.10+
- Docker Compose V2
- Interactive Brokers account (Paper or Live)
- 4GB+ RAM recommended

### 1. Clone and Configure

```bash
git clone <repository-url>
cd trade-pipeline

# Copy environment template
cp config/docker-env-template.txt .env
```

### 2. Configure Environment Variables

Edit `.env` with your credentials:

```bash
# REQUIRED: IBKR Gateway credentials
TWS_USERID=your_ibkr_username
TWS_PASSWORD=your_ibkr_password
TRADING_MODE=paper  # paper | live

# REQUIRED: Database password
DB_PASSWORD=your_secure_password_here

# Risk limits (adjust to your risk tolerance)
TRADING_MAX_POSITION_SIZE=10000.0
TRADING_MAX_DAILY_LOSS=1000.0
```

### 3. Launch the Stack

```bash
# Build and start all services
docker-compose up --build -d

# View logs
docker-compose logs -f bot

# Check service health
docker-compose ps
```

### 4. Access the Dashboard

Open your browser to: **http://localhost:8501**

The Streamlit dashboard provides real-time monitoring of:
- Live price charts with trade markers
- P&L tracking and equity curves
- Risk state and circuit breaker status
- Monte Carlo risk analysis

---

## Configuration Reference

### Environment Variables

All configuration is managed via environment variables, loaded from `.env` file.

#### IBKR Gateway (Required)

| Variable | Description | Default |
|----------|-------------|---------|
| `TWS_USERID` | IBKR username | **Required** |
| `TWS_PASSWORD` | IBKR password | **Required** |
| `TRADING_MODE` | Gateway mode: `paper` or `live` | `paper` |
| `IBKR_CLIENT_ID` | Unique client identifier | `1` |
| `IBKR_ACCOUNT` | Account ID (leave empty for default) | `""` |
| `IBKR_READONLY` | Read-only mode (no order submission) | `false` |
| `IBKR_TIMEOUT` | Connection timeout (seconds) | `20.0` |

#### Database

| Variable | Description | Default |
|----------|-------------|---------|
| `DB_HOST` | PostgreSQL host | `localhost` |
| `DB_PORT` | PostgreSQL port | `5432` |
| `DB_USER` | Database username | `postgres` |
| `DB_PASSWORD` | Database password | **Required** |
| `DB_NAME` | Database name | `trading` |
| `DB_MIN_POOL_SIZE` | Min connection pool | `5` |
| `DB_MAX_POOL_SIZE` | Max connection pool | `20` |

#### Trading & Risk

| Variable | Description | Default |
|----------|-------------|---------|
| `TRADING_ENVIRONMENT` | `development` / `staging` / `production` | `development` |
| `TRADING_MODE` | `LIVE` (real IBKR) / `SHADOW` (mock) | `LIVE` |
| `TRADING_MAX_POSITION_SIZE` | Max position value (USD) | `10000.0` |
| `TRADING_MAX_DAILY_LOSS` | Daily loss limit (USD) | `1000.0` |
| `TRADING_ENABLE_TRADING` | Master trading enable flag | `false` |
| `TRADING_PAPER_TRADING` | Use paper trading account | `true` |

#### Risk Manager

| Variable | Description | Default |
|----------|-------------|---------|
| `RISK_MAX_ORDER_SIZE_USD` | Maximum single order value | `5000.0` |
| `RISK_MAX_DAILY_LOSS_PCT` | Daily loss as % of equity | `2.0` |
| `RISK_MARKET_OPEN_TIME` | Trading window start (ET) | `09:30` |
| `RISK_MARKET_CLOSE_TIME` | Trading window end (ET) | `15:55` |
| `RISK_KILL_SWITCH_TIMEOUT` | Kill switch verification timeout | `10.0` |

#### Strategy

| Variable | Description | Default |
|----------|-------------|---------|
| `STRATEGY_WINDOW` | Bollinger Band lookback period | `20` |
| `STRATEGY_STD_DEV` | Entry threshold (standard deviations) | `2.0` |
| `STRATEGY_EXIT_STD_DEV` | Exit threshold (standard deviations) | `0.5` |

#### Logging

| Variable | Description | Default |
|----------|-------------|---------|
| `LOG_LEVEL` | `TRACE`/`DEBUG`/`INFO`/`WARNING`/`ERROR` | `INFO` |
| `LOG_ROTATION` | File rotation size/time | `100 MB` |
| `LOG_RETENTION` | Log retention period | `30 days` |
| `LOG_COMPRESSION` | Compression format | `gz` |

---

## Operational Modes

### 🟢 LIVE Mode

**Real money execution against Interactive Brokers.**

```bash
TRADING_MODE=live
TRADING_ENABLE_TRADING=true
TRADING_PAPER_TRADING=false
```

- Connects to IBKR Gateway port 4001 (live)
- All orders submitted to real markets
- Full risk validation enforced
- **Requires human oversight**

### 🟡 SHADOW Mode

**Live market data, simulated execution.**

```bash
TRADING_MODE=SHADOW
TRADING_ENABLE_TRADING=true
```

- Receives real-time market data from IBKR
- Order execution simulated with configurable slippage/latency
- Perfect for strategy validation before live deployment
- Configure mock behavior:
  - `TRADING_MOCK_SLIPPAGE_BPS=1.0` (basis points)
  - `TRADING_MOCK_LATENCY_SECONDS=0.2`

### 🔵 PAPER Mode

**Paper trading through IBKR's simulated environment.**

```bash
TRADING_MODE=paper
TRADING_PAPER_TRADING=true
```

- Uses IBKR's paper trading infrastructure
- Orders execute in IBKR's simulation
- Simulated fills and market impact

### ⚪ BACKTEST Mode

**Historical data replay for strategy validation.**

```python
from src.backtest import BacktestEngine
from datetime import date

engine = BacktestEngine(
    db_manager=db,
    symbols=["AAPL", "MSFT"],
    start_date=date(2024, 1, 1),
    end_date=date(2024, 6, 30),
    initial_capital=100000.0,
    slippage_bps=1.0,
)

results = await engine.run_backtest()
results.save("backtest_results.json")
```

- Replays historical ticks from TimescaleDB
- Strategy receives identical interface to live trading
- Configurable slippage, latency, and commission models
- Generates comprehensive performance reports

---

## 🚨 CRITICAL: Risk Protocols

### The Emergency Manual

This section documents emergency procedures for risk events. **Review before deploying to production.**

---

### Kill Switch Activation

The kill switch immediately cancels all open orders and halts trading.

#### Automatic Triggers

The kill switch activates automatically when:

1. **Circuit Breaker Trip** - Price drops >5% within 1 second
2. **Daily Loss Limit** - Cumulative losses exceed `MAX_DAILY_LOSS`
3. **Connection Loss** - IBKR connection drops without reconnect

#### Manual Activation

**Option 1: Dashboard**
- Navigate to Risk Panel → Click "EMERGENCY STOP"

**Option 2: Container Stop**
```bash
# Stop all trading immediately
docker-compose down

# Or stop only the bot (preserves DB)
docker stop trading-bot
```

**Option 3: IBKR TWS/Gateway**
- Log into TWS → Cancel all orders manually
- Disable API connections in Configuration

---

### Circuit Breaker Behavior

The flash crash circuit breaker monitors all subscribed symbols for rapid price movements.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `price_drop_threshold_pct` | 5.0% | Trigger threshold |
| `lookback_window_seconds` | 1.0s | Detection window |
| `cooldown_seconds` | 300s | Manual reset delay |
| `max_response_time_ms` | 500ms | Target response time |

**When triggered:**
1. ⚡ All pending orders cancelled within 500ms
2. 🔒 New order submission blocked
3. 📝 Critical alert logged with full context
4. ⏳ 5-minute cooldown before manual reset allowed

**Manual Reset (after cooldown):**
```python
# Via Dashboard or programmatically
strategy_engine.reset_circuit_breaker()
```

**Force Reset (DANGER - bypasses cooldown):**
```python
strategy_engine.force_reset_circuit_breaker()
```

---

### Force Stop All Containers

```bash
# Graceful shutdown (recommended)
docker-compose down

# Force stop (if unresponsive)
docker-compose kill

# Nuclear option - stop all Docker containers
docker stop $(docker ps -q)
```

---

### Audit Log Location

All trading activity is logged with automatic secret redaction.

| Log File | Location | Contents |
|----------|----------|----------|
| **Main Log** | `logs/trade_pipeline_YYYY-MM-DD.log` | All INFO+ events |
| **Error Log** | `logs/errors_YYYY-MM-DD.log` | ERROR+ events (JSON) |
| **Database** | `trades` table | All executed trades |
| **Risk State** | `data/risk_state.json` | Kill switch state |

**Post-Mortem Analysis:**
```bash
# View recent errors
tail -100 logs/errors_$(date +%Y-%m-%d).log | jq .

# Query executed trades
docker exec -it trading-db psql -U postgres -d trading -c \
  "SELECT * FROM trades WHERE time > NOW() - INTERVAL '1 hour' ORDER BY time DESC;"

# Check circuit breaker history
grep -i "circuit.breaker" logs/trade_pipeline_*.log
```

**Log Retention:**
- Logs auto-rotate at 100MB
- Compressed with gzip after rotation
- Retained for 30 days (configurable)

---

## Development Workflow

### Local Setup (Without Docker)

```bash
# Install Poetry
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install --all-extras

# Activate virtual environment
poetry shell

# Copy and configure environment
cp config/env_template.txt .env
# Edit .env with your settings
```

### Running Tests

```bash
# Run full test suite
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test modules
pytest tests/test_risk_manager.py -v

# Run integration tests only
pytest tests/test_integration.py -v

# Run flash crash circuit breaker tests
pytest tests/test_flash_crash.py -v
```

### Code Formatting & Linting

This project uses **Ruff** for linting and formatting (replaces Black, isort, flake8).

```bash
# Check for linting issues
ruff check src/ tests/

# Auto-fix issues
ruff check --fix src/ tests/

# Format code
ruff format src/ tests/
```

### Type Checking

```bash
# Run mypy with strict mode
mypy src/

# Check specific module
mypy src/risk/risk_manager.py
```

### Updating Pandera Validation Schemas

Validation schemas are defined in `src/validation/market_schema.py`.

**To modify tick validation:**

```python
# src/validation/market_schema.py

class TickSchema(pa.DataFrameModel):
    """Modify field constraints here."""
    
    price: Series[float] = pa.Field(gt=0)  # Must be positive
    size: Series[int] = pa.Field(ge=0)     # Must be non-negative
    timestamp: Series[DateTime] = pa.Field()
    symbol: Series[str] = pa.Field(nullable=False)
    exchange: Series[str] = pa.Field(nullable=True)

    @pa.check("price", name="max_price")
    @classmethod
    def check_max_price(cls, series: Series[float]) -> Series[bool]:
        """Add custom validation: reject prices over $10,000."""
        return series < 10000
```

**To adjust fat-finger detection thresholds:**

```python
# In MarketDataProducer initialization or TickValidator
validator = TickValidator(
    window_size=50,           # Rolling window for mean calculation
    deviation_threshold=0.10, # Reject if >10% deviation from mean
)
```

---

## Folder Structure

```
src/
├── __init__.py
├── main.py                    # Application entry point & orchestration
├── config.py                  # Pydantic settings (env var loading)
├── interfaces.py              # Protocol definitions & data contracts
├── logging_setup.py           # Loguru config with secret redaction
├── health.py                  # HTTP health check server
├── metrics.py                 # Prometheus metrics export
│
├── brokers/                   # Broker connectivity layer
│   ├── __init__.py
│   ├── ib_connector.py        # IBKR connection with auto-reconnect
│   └── mock_broker.py         # Simulated broker for SHADOW mode
│
├── ingestion/                 # Market data pipeline
│   ├── __init__.py
│   └── pipeline.py            # Producer/Consumer pattern with async queue
│
├── validation/                # Data quality enforcement
│   ├── __init__.py
│   └── market_schema.py       # Pandera schemas + fat-finger detection
│
├── database/                  # Persistence layer
│   ├── __init__.py
│   ├── db_manager.py          # Async connection pool & batch operations
│   ├── models.py              # Pydantic models for DB records
│   └── schema.sql             # TimescaleDB hypertable definitions
│
├── strategies/                # Trading strategy implementations
│   ├── __init__.py
│   └── mean_reversion.py      # Bollinger Band mean reversion strategy
│
├── engine/                    # Strategy execution coordinator
│   ├── __init__.py
│   └── strategy_engine.py     # Tick processing + circuit breaker integration
│
├── risk/                      # Risk management & protection
│   ├── __init__.py
│   ├── risk_manager.py        # Pre-trade validation & kill switch
│   └── circuit_breaker.py     # Flash crash detection (<500ms response)
│
├── execution/                 # Order lifecycle management
│   ├── __init__.py
│   └── order_manager.py       # Reliable submission & state reconciliation
│
├── backtest/                  # Historical replay engine
│   ├── __init__.py
│   └── engine.py              # Tick replay with simulated execution
│
├── analysis/                  # Post-trade analytics
│   ├── __init__.py
│   ├── monte_carlo.py         # Monte Carlo risk simulation
│   └── reconciliation.py      # Position/trade reconciliation
│
├── data/                      # Data processing utilities
│   ├── __init__.py
│   └── corporate_actions.py   # Split/dividend detection & handling
│
└── utils/                     # Shared utilities
    ├── __init__.py
    ├── logger.py              # Contextualized logger factory
    └── watchdog.py            # Systemd watchdog integration
```

---

## Architecture Decisions

### Why TimescaleDB?

- **Hypertable Partitioning**: Automatic time-based chunking for optimal query performance
- **Compression**: 10-20x storage reduction for historical data
- **Retention Policies**: Automated data lifecycle management
- **PostgreSQL Compatible**: Full SQL support with time-series extensions

### Why Producer/Consumer Pattern?

- **Decoupled Latency**: Market data listener remains ultra-lightweight
- **Backpressure Handling**: Bounded queue prevents memory exhaustion
- **Batch Efficiency**: Consumer batches writes for database throughput

### Why Pydantic + Pandera?

- **Pydantic**: Runtime validation for configuration and internal data
- **Pandera**: DataFrame-level validation with statistical checks
- **Type Safety**: Full mypy strict mode compatibility

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Run tests: `pytest --cov`
4. Run linting: `ruff check --fix src/`
5. Submit a pull request

---

## License

MIT License - See [LICENSE](LICENSE) for details.

---

<div align="center">

**Built for reliability. Designed for performance. Operated with caution.**

</div>
