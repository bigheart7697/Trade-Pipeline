"""
Trade Pipeline Monitoring Dashboard.

Real-time monitoring dashboard using Streamlit with read-only connections
to TimescaleDB and Redis for visualization of trading system state.

Usage:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import psycopg2
import redis
import streamlit as st
from plotly.subplots import make_subplots

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis.monte_carlo import MonteCarloAnalyzer, MonteCarloResults

# =============================================================================
# Configuration
# =============================================================================

# Page configuration
st.set_page_config(
    page_title="Trade Pipeline Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Dark theme overrides */
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* KPI Card styling */
    .kpi-card {
        background: linear-gradient(145deg, #1e1e3f 0%, #2d2d5a 100%);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
    }
    
    .kpi-value {
        font-size: 2.5rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', 'Fira Code', monospace;
        margin: 8px 0;
    }
    
    .kpi-value.positive {
        color: #00ff88;
        text-shadow: 0 0 20px rgba(0, 255, 136, 0.4);
    }
    
    .kpi-value.negative {
        color: #ff4757;
        text-shadow: 0 0 20px rgba(255, 71, 87, 0.4);
    }
    
    .kpi-value.neutral {
        color: #74b9ff;
        text-shadow: 0 0 20px rgba(116, 185, 255, 0.4);
    }
    
    .kpi-label {
        font-size: 0.9rem;
        color: #a0a0c0;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-weight: 500;
    }
    
    /* Health indicator */
    .health-indicator {
        display: inline-flex;
        align-items: center;
        gap: 12px;
        padding: 16px 24px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1.1rem;
    }
    
    .health-healthy {
        background: linear-gradient(145deg, #00432e 0%, #004d34 100%);
        border: 2px solid #00ff88;
        color: #00ff88;
        box-shadow: 0 0 30px rgba(0, 255, 136, 0.2);
    }
    
    .health-unhealthy {
        background: linear-gradient(145deg, #4a1025 0%, #5c1530 100%);
        border: 2px solid #ff4757;
        color: #ff4757;
        box-shadow: 0 0 30px rgba(255, 71, 87, 0.2);
        animation: pulse-red 2s ease-in-out infinite;
    }
    
    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 0 30px rgba(255, 71, 87, 0.2); }
        50% { box-shadow: 0 0 50px rgba(255, 71, 87, 0.5); }
    }
    
    .health-dot {
        width: 14px;
        height: 14px;
        border-radius: 50%;
        animation: pulse 2s ease-in-out infinite;
    }
    
    .health-dot.green {
        background: #00ff88;
        box-shadow: 0 0 10px #00ff88;
    }
    
    .health-dot.red {
        background: #ff4757;
        box-shadow: 0 0 10px #ff4757;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.6; transform: scale(0.9); }
    }
    
    /* Header styling */
    .dashboard-header {
        text-align: center;
        padding: 20px 0 40px 0;
    }
    
    .dashboard-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 8px;
        letter-spacing: -1px;
    }
    
    .dashboard-subtitle {
        color: #808090;
        font-size: 1rem;
        letter-spacing: 1px;
    }
    
    /* Section headers */
    .section-header {
        color: #c0c0d0;
        font-size: 1.2rem;
        font-weight: 600;
        margin: 30px 0 20px 0;
        padding-bottom: 10px;
        border-bottom: 2px solid rgba(255, 255, 255, 0.1);
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Metric overrides */
    [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Database Connection Helpers
# =============================================================================

@st.cache_resource(ttl=300)
def get_db_connection_params() -> dict[str, Any]:
    """Get database connection parameters from environment or defaults."""
    import os
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5432")),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", ""),
        "dbname": os.getenv("DB_NAME", "trading"),
    }


@st.cache_resource(ttl=300)
def get_redis_url() -> str:
    """Get Redis URL from environment or default."""
    import os
    return os.getenv("RISK_REDIS_URL", os.getenv("REDIS_URL", "redis://localhost:6379/0"))


def get_readonly_db_connection():
    """
    Create a read-only PostgreSQL connection.
    
    Uses SET TRANSACTION READ ONLY for safety.
    """
    try:
        params = get_db_connection_params()
        conn = psycopg2.connect(**params)
        conn.set_session(readonly=True, autocommit=True)
        return conn
    except Exception as e:
        st.error(f"Database connection failed: {e}")
        return None


def get_redis_client():
    """Create a read-only Redis client."""
    try:
        url = get_redis_url()
        return redis.from_url(url, decode_responses=True)
    except Exception as e:
        st.error(f"Redis connection failed: {e}")
        return None


# =============================================================================
# Data Fetching Functions
# =============================================================================

@st.cache_data(ttl=5)
def fetch_risk_state() -> dict[str, Any]:
    """
    Fetch current risk state from Redis.
    
    Returns:
        Dictionary with risk state data or empty dict on error.
    """
    try:
        client = get_redis_client()
        if client is None:
            return {}
        
        data = client.get("risk_state")
        if data:
            return json.loads(data)
        return {}
    except Exception as e:
        st.warning(f"Could not fetch risk state: {e}")
        return {}


@st.cache_data(ttl=10)
def fetch_price_data(symbol: str, hours: float = 1.0) -> pd.DataFrame:
    """
    Fetch price data for the last N hours from TimescaleDB.
    
    Args:
        symbol: Trading symbol to fetch.
        hours: Number of hours of data to fetch.
    
    Returns:
        DataFrame with time and price columns.
    """
    conn = get_readonly_db_connection()
    if conn is None:
        return pd.DataFrame()
    
    try:
        query = """
            SELECT time, price, size
            FROM market_ticks
            WHERE symbol = %s
              AND time >= NOW() - INTERVAL '%s hours'
            ORDER BY time ASC
        """
        df = pd.read_sql(query, conn, params=(symbol, hours))
        return df
    except Exception as e:
        st.warning(f"Could not fetch price data: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


@st.cache_data(ttl=10)
def fetch_trades(symbol: str, hours: float = 1.0) -> pd.DataFrame:
    """
    Fetch trade executions (Buy/Sell markers) from the database.
    
    Looks for a trades table if it exists.
    
    Args:
        symbol: Trading symbol to fetch trades for.
        hours: Number of hours of data to fetch.
    
    Returns:
        DataFrame with trade data or empty DataFrame.
    """
    conn = get_readonly_db_connection()
    if conn is None:
        return pd.DataFrame()
    
    try:
        # Check if trades table exists
        cursor = conn.cursor()
        cursor.execute("""
            SELECT EXISTS (
                SELECT FROM information_schema.tables 
                WHERE table_name = 'trades'
            )
        """)
        table_exists = cursor.fetchone()[0]
        
        if not table_exists:
            # Try alternate table name
            cursor.execute("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables 
                    WHERE table_name = 'executions'
                )
            """)
            table_exists = cursor.fetchone()[0]
            if table_exists:
                query = """
                    SELECT time, symbol, action, price, quantity
                    FROM executions
                    WHERE symbol = %s
                      AND time >= NOW() - INTERVAL '%s hours'
                    ORDER BY time ASC
                """
            else:
                return pd.DataFrame()
        else:
            query = """
                SELECT time, symbol, action, price, quantity
                FROM trades
                WHERE symbol = %s
                  AND time >= NOW() - INTERVAL '%s hours'
                ORDER BY time ASC
            """
        
        df = pd.read_sql(query, conn, params=(symbol, hours))
        return df
    except Exception as e:
        # Silently fail - trades table may not exist
        return pd.DataFrame()
    finally:
        conn.close()


@st.cache_data(ttl=5)
def fetch_active_symbols() -> list[str]:
    """
    Fetch list of symbols with recent data.
    
    Returns:
        List of active symbol strings.
    """
    conn = get_readonly_db_connection()
    if conn is None:
        return []
    
    try:
        query = """
            SELECT DISTINCT symbol
            FROM market_ticks
            WHERE time >= NOW() - INTERVAL '24 hours'
            ORDER BY symbol
        """
        df = pd.read_sql(query, conn)
        return df["symbol"].tolist() if not df.empty else []
    except Exception as e:
        return []
    finally:
        conn.close()


@st.cache_data(ttl=5)
def fetch_watchdog_heartbeat() -> tuple[bool, datetime | None]:
    """
    Check if watchdog received heartbeat in the last 60 seconds.
    
    Checks Redis for a watchdog_heartbeat key or uses risk_state last_updated.
    
    Returns:
        Tuple of (is_healthy, last_heartbeat_time).
    """
    try:
        client = get_redis_client()
        if client is None:
            return False, None
        
        # Check for explicit watchdog heartbeat key
        heartbeat = client.get("watchdog_heartbeat")
        if heartbeat:
            try:
                last_beat = datetime.fromisoformat(heartbeat.replace("Z", "+00:00"))
                is_healthy = (datetime.now(timezone.utc) - last_beat).total_seconds() < 60
                return is_healthy, last_beat
            except (ValueError, TypeError):
                pass
        
        # Fall back to risk_state last_updated
        risk_state = client.get("risk_state")
        if risk_state:
            try:
                data = json.loads(risk_state)
                last_updated_str = data.get("last_updated")
                if last_updated_str:
                    last_beat = datetime.fromisoformat(last_updated_str.replace("Z", "+00:00"))
                    is_healthy = (datetime.now(timezone.utc) - last_beat).total_seconds() < 60
                    return is_healthy, last_beat
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        
        return False, None
    except Exception as e:
        return False, None


@st.cache_data(ttl=10)
def fetch_portfolio_summary() -> dict[str, Any]:
    """
    Fetch portfolio summary data.
    
    Combines data from Redis risk state and calculates summary metrics.
    
    Returns:
        Dictionary with portfolio summary.
    """
    risk_state = fetch_risk_state()
    
    return {
        "current_pnl": risk_state.get("current_daily_pnl", 0.0),
        "open_position_count": risk_state.get("open_position_count", 0),
        "margin_used": risk_state.get("margin_used", 0.0),
        "daily_pnl_date": risk_state.get("daily_pnl_date", "N/A"),
        "last_updated": risk_state.get("last_updated", "N/A"),
    }


# =============================================================================
# Visualization Components
# =============================================================================

def render_kpi_card(label: str, value: str, value_class: str = "neutral") -> str:
    """Render a KPI card HTML component."""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value {value_class}">{value}</div>
    </div>
    """


def render_health_indicator(is_healthy: bool, last_beat: datetime | None) -> str:
    """Render the health indicator HTML component."""
    if is_healthy:
        status_class = "health-healthy"
        dot_class = "green"
        status_text = "System Healthy"
        if last_beat:
            time_ago = (datetime.now(timezone.utc) - last_beat).total_seconds()
            status_text += f" ({int(time_ago)}s ago)"
    else:
        status_class = "health-unhealthy"
        dot_class = "red"
        status_text = "No Heartbeat"
        if last_beat:
            time_ago = (datetime.now(timezone.utc) - last_beat).total_seconds()
            status_text += f" (last: {int(time_ago)}s ago)"
    
    return f"""
    <div class="health-indicator {status_class}">
        <div class="health-dot {dot_class}"></div>
        <span>{status_text}</span>
    </div>
    """


def render_monte_carlo_card(label: str, value: str, sublabel: str = "", color: str = "neutral") -> str:
    """Render a Monte Carlo metric card HTML component."""
    color_map = {
        "positive": "#00ff88",
        "negative": "#ff4757",
        "warning": "#ffa502",
        "neutral": "#74b9ff",
        "purple": "#a55eea",
    }
    text_color = color_map.get(color, color_map["neutral"])
    
    return f"""
    <div style="
        background: linear-gradient(145deg, #1e1e3f 0%, #2d2d5a 100%);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
    ">
        <div style="
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: #a0a0c0;
            margin-bottom: 8px;
        ">{label}</div>
        <div style="
            font-size: 1.8rem;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            color: {text_color};
            text-shadow: 0 0 15px {text_color}40;
        ">{value}</div>
        {f'<div style="font-size: 0.75rem; color: #808090; margin-top: 4px;">{sublabel}</div>' if sublabel else ''}
    </div>
    """


def create_drawdown_distribution_chart(results: MonteCarloResults) -> go.Figure:
    """Create a histogram of max drawdowns from Monte Carlo simulation."""
    if not results.simulation_details:
        return go.Figure()
    
    drawdowns = [d["max_drawdown"] * 100 for d in results.simulation_details]
    
    fig = go.Figure()
    
    # Histogram
    fig.add_trace(go.Histogram(
        x=drawdowns,
        nbinsx=50,
        marker=dict(
            color="rgba(102, 126, 234, 0.7)",
            line=dict(color="rgba(102, 126, 234, 1)", width=1),
        ),
        hovertemplate="Drawdown: %{x:.1f}%<br>Count: %{y}<extra></extra>",
        name="Simulations",
    ))
    
    # Add ruin threshold line
    ruin_line = results.ruin_threshold * 100
    fig.add_vline(
        x=ruin_line,
        line=dict(color="#ff4757", width=2, dash="dash"),
        annotation_text=f"Ruin ({ruin_line:.0f}%)",
        annotation_position="top",
        annotation_font_color="#ff4757",
    )
    
    # Add median line
    median_line = results.median_max_drawdown * 100
    fig.add_vline(
        x=median_line,
        line=dict(color="#00ff88", width=2),
        annotation_text=f"Median ({median_line:.1f}%)",
        annotation_position="top",
        annotation_font_color="#00ff88",
    )
    
    fig.update_layout(
        title=dict(
            text="Max Drawdown Distribution",
            font=dict(color="#c0c0d0", size=14),
        ),
        xaxis_title="Maximum Drawdown (%)",
        yaxis_title="Frequency",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=50, r=30, t=50, b=50),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#a0a0c0"),
            ticksuffix="%",
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#a0a0c0"),
        ),
        showlegend=False,
    )
    
    return fig


def create_equity_paths_chart(
    trade_returns: list[float],
    initial_capital: float,
    num_paths: int = 100,
    ruin_threshold: float = -0.50,
) -> go.Figure:
    """Create a chart showing multiple simulated equity paths."""
    fig = go.Figure()
    
    # Generate sample paths
    ruin_paths = 0
    
    for i in range(num_paths):
        shuffled = trade_returns.copy()
        random.shuffle(shuffled)
        
        equity = [initial_capital]
        hit_ruin = False
        
        for pnl in shuffled:
            new_equity = equity[-1] + pnl
            equity.append(new_equity)
            
            # Check for ruin
            drawdown = (new_equity - initial_capital) / initial_capital
            if drawdown <= ruin_threshold:
                hit_ruin = True
        
        if hit_ruin:
            ruin_paths += 1
            color = "rgba(255, 71, 87, 0.3)"
        else:
            color = "rgba(0, 255, 136, 0.15)"
        
        fig.add_trace(go.Scatter(
            x=list(range(len(equity))),
            y=equity,
            mode="lines",
            line=dict(color=color, width=1),
            hoverinfo="skip",
            showlegend=False,
        ))
    
    # Add ruin threshold line
    ruin_equity = initial_capital * (1 + ruin_threshold)
    fig.add_hline(
        y=ruin_equity,
        line=dict(color="#ff4757", width=2, dash="dash"),
        annotation_text=f"Ruin Level (${ruin_equity:,.0f})",
        annotation_position="right",
        annotation_font_color="#ff4757",
    )
    
    # Add initial capital line
    fig.add_hline(
        y=initial_capital,
        line=dict(color="#74b9ff", width=1, dash="dot"),
        annotation_text=f"Initial (${initial_capital:,.0f})",
        annotation_position="right",
        annotation_font_color="#74b9ff",
    )
    
    fig.update_layout(
        title=dict(
            text=f"Sample Equity Paths ({num_paths} simulations, {ruin_paths} hit ruin)",
            font=dict(color="#c0c0d0", size=14),
        ),
        xaxis_title="Trade Number",
        yaxis_title="Equity ($)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=350,
        margin=dict(l=60, r=80, t=50, b=50),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#a0a0c0"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#a0a0c0"),
            tickprefix="$",
        ),
    )
    
    return fig


@st.cache_data(ttl=300)
def run_monte_carlo_cached(
    trade_returns: tuple[float, ...],
    simulations: int,
    ruin_threshold: float,
    initial_capital: float,
) -> dict[str, Any]:
    """Run Monte Carlo analysis with caching."""
    analyzer = MonteCarloAnalyzer(ruin_threshold=ruin_threshold)
    
    # Create data dict for analyzer
    data = {
        "trades": [{"pnl": r} for r in trade_returns],
        "initial_capital": initial_capital,
    }
    
    results = analyzer.analyze(data, simulations=simulations, store_details=True)
    return results.to_dict() | {"simulation_details": results.simulation_details}


def create_price_chart(
    price_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    symbol: str,
) -> go.Figure:
    """
    Create an interactive price chart with buy/sell markers.
    
    Args:
        price_df: DataFrame with time and price columns.
        trades_df: DataFrame with trade execution data.
        symbol: Symbol name for chart title.
    
    Returns:
        Plotly Figure object.
    """
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.75, 0.25],
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(f"{symbol} Price (Last Hour)", "Volume"),
    )
    
    # Color scheme
    colors = {
        "price_line": "#667eea",
        "price_fill": "rgba(102, 126, 234, 0.1)",
        "buy": "#00ff88",
        "sell": "#ff4757",
        "volume": "rgba(116, 185, 255, 0.5)",
        "grid": "rgba(255, 255, 255, 0.05)",
        "text": "#a0a0c0",
    }
    
    if not price_df.empty:
        # Price line
        fig.add_trace(
            go.Scatter(
                x=price_df["time"],
                y=price_df["price"],
                mode="lines",
                name="Price",
                line=dict(color=colors["price_line"], width=2),
                fill="tozeroy",
                fillcolor=colors["price_fill"],
                hovertemplate="<b>%{x}</b><br>Price: $%{y:.2f}<extra></extra>",
            ),
            row=1, col=1,
        )
        
        # Volume bars
        if "size" in price_df.columns:
            fig.add_trace(
                go.Bar(
                    x=price_df["time"],
                    y=price_df["size"],
                    name="Volume",
                    marker_color=colors["volume"],
                    hovertemplate="<b>%{x}</b><br>Volume: %{y:,.0f}<extra></extra>",
                ),
                row=2, col=1,
            )
    
    # Add buy/sell markers
    if not trades_df.empty:
        buys = trades_df[trades_df["action"].str.upper() == "BUY"]
        sells = trades_df[trades_df["action"].str.upper() == "SELL"]
        
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["time"],
                    y=buys["price"],
                    mode="markers",
                    name="Buy",
                    marker=dict(
                        symbol="triangle-up",
                        size=14,
                        color=colors["buy"],
                        line=dict(color="white", width=1),
                    ),
                    hovertemplate="<b>BUY</b><br>%{x}<br>$%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )
        
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["time"],
                    y=sells["price"],
                    mode="markers",
                    name="Sell",
                    marker=dict(
                        symbol="triangle-down",
                        size=14,
                        color=colors["sell"],
                        line=dict(color="white", width=1),
                    ),
                    hovertemplate="<b>SELL</b><br>%{x}<br>$%{y:.2f}<extra></extra>",
                ),
                row=1, col=1,
            )
    
    # Layout
    fig.update_layout(
        height=500,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=colors["text"]),
        ),
        hovermode="x unified",
    )
    
    # Axes styling
    fig.update_xaxes(
        gridcolor=colors["grid"],
        zerolinecolor=colors["grid"],
        tickfont=dict(color=colors["text"]),
    )
    fig.update_yaxes(
        gridcolor=colors["grid"],
        zerolinecolor=colors["grid"],
        tickfont=dict(color=colors["text"]),
        tickprefix="$",
        row=1, col=1,
    )
    fig.update_yaxes(
        gridcolor=colors["grid"],
        zerolinecolor=colors["grid"],
        tickfont=dict(color=colors["text"]),
        row=2, col=1,
    )
    
    return fig


# =============================================================================
# Main Dashboard
# =============================================================================

def main():
    """Main dashboard entry point."""
    
    # Header
    st.markdown("""
    <div class="dashboard-header">
        <div class="dashboard-title">Trade Pipeline</div>
        <div class="dashboard-subtitle">Real-time Monitoring Dashboard</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Fetch data
    portfolio = fetch_portfolio_summary()
    is_healthy, last_beat = fetch_watchdog_heartbeat()
    active_symbols = fetch_active_symbols()
    
    # ==========================================================================
    # KPI Banner
    # ==========================================================================
    
    st.markdown('<div class="section-header">📊 Key Performance Indicators</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        pnl = portfolio["current_pnl"]
        pnl_str = f"${pnl:+,.2f}" if pnl != 0 else "$0.00"
        pnl_class = "positive" if pnl > 0 else "negative" if pnl < 0 else "neutral"
        st.markdown(render_kpi_card("Current P&L", pnl_str, pnl_class), unsafe_allow_html=True)
    
    with col2:
        positions = portfolio["open_position_count"]
        st.markdown(render_kpi_card("Open Positions", str(positions), "neutral"), unsafe_allow_html=True)
    
    with col3:
        margin = portfolio["margin_used"]
        margin_str = f"${margin:,.2f}" if margin > 0 else "$0.00"
        st.markdown(render_kpi_card("Margin Used", margin_str, "neutral"), unsafe_allow_html=True)
    
    with col4:
        # Health check indicator
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">System Health</div>
            <div style="margin-top: 12px;">
        """ + render_health_indicator(is_healthy, last_beat) + """
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ==========================================================================
    # Live Price Chart
    # ==========================================================================
    
    st.markdown('<div class="section-header">📈 Live Price Chart</div>', unsafe_allow_html=True)
    
    # Symbol selector
    col_symbol, col_refresh = st.columns([3, 1])
    
    with col_symbol:
        if active_symbols:
            selected_symbol = st.selectbox(
                "Select Symbol",
                options=active_symbols,
                index=0,
                label_visibility="collapsed",
            )
        else:
            selected_symbol = st.text_input(
                "Enter Symbol",
                value="AAPL",
                label_visibility="collapsed",
            )
    
    with col_refresh:
        if st.button("🔄 Refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    
    # Fetch and display chart data
    if selected_symbol:
        price_df = fetch_price_data(selected_symbol, hours=1.0)
        trades_df = fetch_trades(selected_symbol, hours=1.0)
        
        if not price_df.empty:
            chart = create_price_chart(price_df, trades_df, selected_symbol)
            st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
            
            # Price stats
            latest_price = price_df["price"].iloc[-1] if not price_df.empty else 0
            price_change = price_df["price"].iloc[-1] - price_df["price"].iloc[0] if len(price_df) > 1 else 0
            price_change_pct = (price_change / price_df["price"].iloc[0] * 100) if len(price_df) > 1 and price_df["price"].iloc[0] != 0 else 0
            
            stat_cols = st.columns(4)
            with stat_cols[0]:
                st.metric("Latest Price", f"${latest_price:.2f}")
            with stat_cols[1]:
                st.metric("1H Change", f"${price_change:+.2f}", f"{price_change_pct:+.2f}%")
            with stat_cols[2]:
                st.metric("High", f"${price_df['price'].max():.2f}")
            with stat_cols[3]:
                st.metric("Low", f"${price_df['price'].min():.2f}")
        else:
            st.info(f"No price data available for {selected_symbol} in the last hour.")
    
    # ==========================================================================
    # Monte Carlo Risk of Ruin Analysis
    # ==========================================================================
    
    st.markdown('<div class="section-header">🎲 Monte Carlo Risk Analysis</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <p style="color: #808090; font-size: 0.9rem; margin-bottom: 20px;">
        Upload your backtest results to analyze Risk of Ruin through Monte Carlo simulation.
        The analysis shuffles trade order 1,000 times to estimate the probability of hitting -50% drawdown.
    </p>
    """, unsafe_allow_html=True)
    
    # File upload and settings
    mc_col1, mc_col2 = st.columns([2, 1])
    
    with mc_col1:
        uploaded_file = st.file_uploader(
            "Upload backtest_results.json",
            type=["json"],
            help="Upload your backtest results JSON file containing trade data",
        )
    
    with mc_col2:
        mc_simulations = st.number_input(
            "Simulations",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100,
            help="Number of Monte Carlo simulations to run",
        )
        
        mc_ruin_threshold = st.slider(
            "Ruin Threshold",
            min_value=-0.90,
            max_value=-0.10,
            value=-0.50,
            step=0.05,
            format="%.0f%%",
            help="Account drawdown level that defines 'ruin'",
        )
    
    # Process uploaded file or use sample data
    if uploaded_file is not None:
        try:
            backtest_data = json.load(uploaded_file)
            
            # Extract trade returns
            trade_returns = []
            initial_capital = backtest_data.get("initial_capital", 100000.0)
            
            if "trades" in backtest_data:
                for trade in backtest_data["trades"]:
                    if isinstance(trade, dict):
                        pnl = trade.get("pnl") or trade.get("profit") or trade.get("return") or 0.0
                        if pnl != 0:
                            trade_returns.append(float(pnl))
            elif "returns" in backtest_data:
                trade_returns = [float(r) for r in backtest_data["returns"]]
            
            if trade_returns:
                # Run Monte Carlo analysis
                with st.spinner(f"Running {mc_simulations:,} Monte Carlo simulations..."):
                    mc_results = run_monte_carlo_cached(
                        trade_returns=tuple(trade_returns),
                        simulations=mc_simulations,
                        ruin_threshold=mc_ruin_threshold,
                        initial_capital=initial_capital,
                    )
                
                # Display results
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Main Risk of Ruin indicator
                ror = mc_results["risk_of_ruin"]
                ror_color = "positive" if ror < 0.05 else "warning" if ror < 0.20 else "negative"
                
                st.markdown(f"""
                <div style="
                    background: linear-gradient(145deg, #1a1a2e 0%, #2d2d5a 100%);
                    border-radius: 20px;
                    padding: 30px;
                    text-align: center;
                    border: 2px solid {'#00ff88' if ror < 0.05 else '#ffa502' if ror < 0.20 else '#ff4757'};
                    margin-bottom: 20px;
                    box-shadow: 0 0 30px {'rgba(0,255,136,0.2)' if ror < 0.05 else 'rgba(255,165,2,0.2)' if ror < 0.20 else 'rgba(255,71,87,0.2)'};
                ">
                    <div style="font-size: 0.9rem; color: #a0a0c0; text-transform: uppercase; letter-spacing: 2px; margin-bottom: 10px;">
                        Risk of Ruin
                    </div>
                    <div style="
                        font-size: 4rem;
                        font-weight: 800;
                        font-family: 'JetBrains Mono', monospace;
                        color: {'#00ff88' if ror < 0.05 else '#ffa502' if ror < 0.20 else '#ff4757'};
                        text-shadow: 0 0 30px {'rgba(0,255,136,0.5)' if ror < 0.05 else 'rgba(255,165,2,0.5)' if ror < 0.20 else 'rgba(255,71,87,0.5)'};
                        line-height: 1;
                    ">
                        {ror:.1%}
                    </div>
                    <div style="font-size: 0.85rem; color: #808090; margin-top: 10px;">
                        Probability of hitting {mc_ruin_threshold:.0%} drawdown 
                        ({mc_results['ruin_count']:,} of {mc_results['simulations']:,} simulations)
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Metric cards row
                mc_metrics_cols = st.columns(4)
                
                with mc_metrics_cols[0]:
                    st.markdown(render_monte_carlo_card(
                        "Median Max DD",
                        f"{mc_results['median_max_drawdown']:.1%}",
                        "50th percentile",
                        "neutral",
                    ), unsafe_allow_html=True)
                
                with mc_metrics_cols[1]:
                    st.markdown(render_monte_carlo_card(
                        "Worst Drawdown",
                        f"{mc_results['worst_drawdown']:.1%}",
                        "Across all sims",
                        "negative",
                    ), unsafe_allow_html=True)
                
                with mc_metrics_cols[2]:
                    st.markdown(render_monte_carlo_card(
                        "95th Pctl DD",
                        f"{mc_results['percentile_95_drawdown']:.1%}",
                        "5% worse than this",
                        "warning",
                    ), unsafe_allow_html=True)
                
                with mc_metrics_cols[3]:
                    st.markdown(render_monte_carlo_card(
                        "Trade Count",
                        str(mc_results['original_trade_count']),
                        f"Return: {mc_results['original_total_return']:+.1%}",
                        "purple",
                    ), unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Charts row
                chart_cols = st.columns(2)
                
                with chart_cols[0]:
                    # Drawdown distribution histogram
                    if mc_results.get("simulation_details"):
                        # Recreate MonteCarloResults for charting
                        from src.analysis.monte_carlo import MonteCarloResults as MCR
                        temp_results = MCR(
                            simulations=mc_results["simulations"],
                            ruin_threshold=mc_results["ruin_threshold"],
                            risk_of_ruin=mc_results["risk_of_ruin"],
                            ruin_count=mc_results["ruin_count"],
                            median_max_drawdown=mc_results["median_max_drawdown"],
                            avg_max_drawdown=mc_results["avg_max_drawdown"],
                            worst_drawdown=mc_results["worst_drawdown"],
                            percentile_5_drawdown=mc_results["percentile_5_drawdown"],
                            percentile_95_drawdown=mc_results["percentile_95_drawdown"],
                            best_final_equity_pct=mc_results["best_final_equity_pct"],
                            worst_final_equity_pct=mc_results["worst_final_equity_pct"],
                            median_final_equity_pct=mc_results["median_final_equity_pct"],
                            original_trade_count=mc_results["original_trade_count"],
                            original_total_return=mc_results["original_total_return"],
                            simulation_details=mc_results["simulation_details"],
                        )
                        dd_chart = create_drawdown_distribution_chart(temp_results)
                        st.plotly_chart(dd_chart, use_container_width=True, config={"displayModeBar": False})
                
                with chart_cols[1]:
                    # Equity paths visualization
                    paths_chart = create_equity_paths_chart(
                        trade_returns=trade_returns,
                        initial_capital=initial_capital,
                        num_paths=100,
                        ruin_threshold=mc_ruin_threshold,
                    )
                    st.plotly_chart(paths_chart, use_container_width=True, config={"displayModeBar": False})
                
                # Additional stats expander
                with st.expander("📊 Detailed Statistics"):
                    detail_cols = st.columns(3)
                    
                    with detail_cols[0]:
                        st.markdown("**Drawdown Statistics**")
                        st.markdown(f"- Average Max DD: `{mc_results['avg_max_drawdown']:.2%}`")
                        st.markdown(f"- Median Max DD: `{mc_results['median_max_drawdown']:.2%}`")
                        st.markdown(f"- 5th Percentile: `{mc_results['percentile_5_drawdown']:.2%}`")
                        st.markdown(f"- 95th Percentile: `{mc_results['percentile_95_drawdown']:.2%}`")
                    
                    with detail_cols[1]:
                        st.markdown("**Final Equity**")
                        st.markdown(f"- Best Case: `{mc_results['best_final_equity_pct']:+.2%}`")
                        st.markdown(f"- Median: `{mc_results['median_final_equity_pct']:+.2%}`")
                        st.markdown(f"- Worst Case: `{mc_results['worst_final_equity_pct']:+.2%}`")
                    
                    with detail_cols[2]:
                        st.markdown("**Simulation Info**")
                        st.markdown(f"- Simulations: `{mc_results['simulations']:,}`")
                        st.markdown(f"- Ruin Hits: `{mc_results['ruin_count']:,}`")
                        st.markdown(f"- Trade Count: `{mc_results['original_trade_count']}`")
                        st.markdown(f"- Original Return: `{mc_results['original_total_return']:+.2%}`")
            else:
                st.warning("No trade data found in the uploaded file. Expected 'trades' or 'returns' field.")
                
        except json.JSONDecodeError:
            st.error("Invalid JSON file. Please upload a valid backtest_results.json file.")
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        # Show placeholder/instructions
        st.markdown("""
        <div style="
            background: linear-gradient(145deg, #1a1a2e 0%, #252540 100%);
            border-radius: 16px;
            padding: 40px;
            text-align: center;
            border: 2px dashed rgba(255, 255, 255, 0.1);
        ">
            <div style="font-size: 3rem; margin-bottom: 15px;">📁</div>
            <div style="color: #a0a0c0; font-size: 1.1rem; margin-bottom: 10px;">
                Upload your <code>backtest_results.json</code> file
            </div>
            <div style="color: #606080; font-size: 0.85rem;">
                The file should contain a list of trades with P&L values.
                <br>Expected format: <code>{"trades": [{"pnl": 100}, {"pnl": -50}, ...]}</code>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # ==========================================================================
    # Footer with timestamps
    # ==========================================================================
    
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="text-align: center; color: #606080; font-size: 0.85rem;">
            Dashboard refreshes every 10 seconds • 
            Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC •
            P&L Date: {portfolio.get('daily_pnl_date', 'N/A')}
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Auto-refresh
    st.markdown(
        """
        <script>
            setTimeout(function() {
                window.location.reload();
            }, 10000);
        </script>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

