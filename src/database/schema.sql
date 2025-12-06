-- =============================================================================
-- Trade Pipeline Database Schema
-- TimescaleDB-enabled schema for high-performance time-series storage
-- =============================================================================

-- Enable TimescaleDB extension (must be run as superuser or extension owner)
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- =============================================================================
-- Market Ticks Table
-- Stores individual trade/tick data from market feeds
-- =============================================================================

-- Drop existing table if recreating (comment out in production)
-- DROP TABLE IF EXISTS market_ticks CASCADE;

CREATE TABLE IF NOT EXISTS market_ticks (
    -- Timestamp of the tick event (primary key component)
    time        TIMESTAMPTZ     NOT NULL,
    
    -- Trading symbol (e.g., 'AAPL', 'MSFT', 'ES')
    symbol      TEXT            NOT NULL,
    
    -- Trade price (double precision for accuracy)
    price       DOUBLE PRECISION NOT NULL,
    
    -- Trade size (number of shares/contracts)
    size        INTEGER         NOT NULL,
    
    -- Exchange where the trade occurred
    exchange    TEXT            NOT NULL,
    
    -- Composite primary key for hypertable
    PRIMARY KEY (time, symbol)
);

-- =============================================================================
-- Convert to TimescaleDB Hypertable
-- Partitions data by time for optimal time-series query performance
-- =============================================================================

-- Convert to hypertable partitioned by time
-- chunk_time_interval: 1 day chunks (adjust based on data volume)
-- if_not_exists: Safe to re-run without error
SELECT create_hypertable(
    'market_ticks',
    'time',
    chunk_time_interval => INTERVAL '1 day',
    if_not_exists => TRUE
);

-- =============================================================================
-- Indexes for Query Performance
-- =============================================================================

-- Index for symbol-based queries (most common access pattern)
CREATE INDEX IF NOT EXISTS idx_market_ticks_symbol_time 
    ON market_ticks (symbol, time DESC);

-- Index for exchange filtering
CREATE INDEX IF NOT EXISTS idx_market_ticks_exchange_time 
    ON market_ticks (exchange, time DESC);

-- =============================================================================
-- Compression Policy (Optional - for production)
-- Compresses chunks older than specified interval
-- =============================================================================

-- Enable compression on the hypertable
ALTER TABLE market_ticks SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'symbol',
    timescaledb.compress_orderby = 'time DESC'
);

-- Automatically compress chunks older than 7 days
SELECT add_compression_policy(
    'market_ticks', 
    INTERVAL '7 days',
    if_not_exists => TRUE
);

-- =============================================================================
-- Retention Policy (Optional - uncomment if needed)
-- Automatically drops chunks older than specified interval
-- =============================================================================

-- SELECT add_retention_policy(
--     'market_ticks',
--     INTERVAL '1 year',
--     if_not_exists => TRUE
-- );

-- =============================================================================
-- Trade Executions Table
-- Stores order executions with Buy/Sell markers for dashboard visualization
-- =============================================================================

CREATE TABLE IF NOT EXISTS trades (
    -- Timestamp of the execution
    time        TIMESTAMPTZ     NOT NULL,
    
    -- Order identifier
    order_id    INTEGER         NOT NULL,
    
    -- Trading symbol
    symbol      TEXT            NOT NULL,
    
    -- Trade action: 'BUY' or 'SELL'
    action      TEXT            NOT NULL CHECK (action IN ('BUY', 'SELL')),
    
    -- Execution price
    price       DOUBLE PRECISION NOT NULL,
    
    -- Quantity filled
    quantity    DOUBLE PRECISION NOT NULL,
    
    -- Commission paid
    commission  DOUBLE PRECISION DEFAULT 0.0,
    
    -- Exchange where executed
    exchange    TEXT            DEFAULT 'SMART',
    
    -- Permanent order ID from IBKR
    perm_id     INTEGER         DEFAULT 0,
    
    -- Composite primary key
    PRIMARY KEY (time, order_id)
);

-- Convert to hypertable for time-series performance
SELECT create_hypertable(
    'trades',
    'time',
    chunk_time_interval => INTERVAL '7 days',
    if_not_exists => TRUE
);

-- Index for symbol-based queries
CREATE INDEX IF NOT EXISTS idx_trades_symbol_time 
    ON trades (symbol, time DESC);

-- Index for action filtering (buy/sell queries)
CREATE INDEX IF NOT EXISTS idx_trades_action_time 
    ON trades (action, time DESC);

-- Enable compression
ALTER TABLE trades SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'symbol',
    timescaledb.compress_orderby = 'time DESC'
);

-- Compress chunks older than 30 days
SELECT add_compression_policy(
    'trades', 
    INTERVAL '30 days',
    if_not_exists => TRUE
);

-- =============================================================================
-- Helpful Queries (for reference)
-- =============================================================================

-- View chunk information:
-- SELECT * FROM timescaledb_information.chunks WHERE hypertable_name = 'market_ticks';

-- View compression status:
-- SELECT * FROM timescaledb_information.compressed_chunk_stats;

-- Get data size:
-- SELECT hypertable_detailed_size('market_ticks');

-- Get trades data size:
-- SELECT hypertable_detailed_size('trades');

