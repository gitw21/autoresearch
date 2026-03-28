"""
Kalshi 15-minute BTC binary contract backtest harness.
Fixed harness -- do NOT modify this file. The optimization agent modifies strategy.py only.

Usage:
    python backtest.py              # run on validation split (default)
    python backtest.py --split train
    python backtest.py --split all
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_MINUTES = 15
CONTRACTS_PER_TRADE = 10
STARTING_BALANCE = 1000.0
MIN_TRADES = 50
DATA_FILE = "data/btcusdt_1m.parquet"
HISTORY_MINUTES = 500
TRAIN_FRAC = 0.70
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Fee calculation (Kalshi taker fee)
# ---------------------------------------------------------------------------

def kalshi_fee_per_contract(entry_price: float) -> float:
    """Kalshi taker fee: 0.07 * price * (1 - price), capped at $0.02."""
    return min(0.07 * entry_price * (1.0 - entry_price), 0.02)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(data_file: str) -> pd.DataFrame:
    """Load 1-minute BTC candle data from parquet."""
    path = Path(__file__).parent / data_file
    if not path.exists():
        print(f"ERROR: Data file not found: {path}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_parquet(path)
    # Ensure expected columns exist
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: Missing columns in data: {missing}", file=sys.stderr)
        sys.exit(1)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

# ---------------------------------------------------------------------------
# Train/val split
# ---------------------------------------------------------------------------

def split_data(df: pd.DataFrame, split: str):
    """Split data into train/val. Returns the selected portion."""
    n = len(df)
    train_end = int(n * TRAIN_FRAC)
    if split == "train":
        return df.iloc[:train_end].reset_index(drop=True)
    elif split == "val":
        return df.iloc[train_end:].reset_index(drop=True)
    else:  # "all"
        return df

# ---------------------------------------------------------------------------
# Window generation
# ---------------------------------------------------------------------------

def generate_windows(df: pd.DataFrame, full_df: pd.DataFrame):
    """
    Yield (history_df, window_open_price, window_close_price, window_start_ts)
    for each non-overlapping 15-minute window in df.

    history_df: the last HISTORY_MINUTES candles available before this window.
    full_df: the complete dataset (for pulling history that may precede df).
    """
    # Build an index map from timestamp to position in full_df for fast lookups
    full_df_ts = full_df["timestamp"].values.astype("datetime64[ns]")

    # Find where df starts in full_df
    df_start_ts = np.datetime64(df["timestamp"].iloc[0])
    df_start_idx_in_full = np.searchsorted(full_df_ts, df_start_ts)

    n = len(df)
    window_start = 0
    while window_start + WINDOW_MINUTES <= n:
        window_end = window_start + WINDOW_MINUTES

        window_open_price = float(df.iloc[window_start]["open"])
        window_close_price = float(df.iloc[window_end - 1]["close"])
        window_start_ts = df.iloc[window_start]["timestamp"]

        # Compute history: grab from full_df up to (but not including) current window
        abs_idx = df_start_idx_in_full + window_start
        hist_start = max(0, abs_idx - HISTORY_MINUTES)
        hist_end = abs_idx
        if hist_end > hist_start:
            history_df = full_df.iloc[hist_start:hist_end].copy()
        else:
            history_df = pd.DataFrame(columns=full_df.columns)

        yield history_df, window_open_price, window_close_price, window_start_ts

        window_start = window_end

# ---------------------------------------------------------------------------
# PnL calculation
# ---------------------------------------------------------------------------

def compute_trade_pnl(direction: str, confidence: float,
                      window_open: float, window_close: float) -> dict:
    """
    Compute trade outcome for a single 15-min window.

    Returns dict with: direction, confidence, entry_price, outcome, pnl, fee
    """
    entry_price = confidence
    fee_per = kalshi_fee_per_contract(entry_price)
    total_fee = fee_per * CONTRACTS_PER_TRADE

    # Did BTC move in the predicted direction?
    price_change = window_close - window_open
    if direction == "UP":
        correct = price_change > 0
    else:  # DOWN
        correct = price_change < 0

    # Handle exactly flat (no change) as a loss
    if price_change == 0:
        correct = False

    if correct:
        pnl = (1.0 - entry_price) * CONTRACTS_PER_TRADE - total_fee
        outcome = "win"
    else:
        pnl = -(entry_price * CONTRACTS_PER_TRADE + total_fee)
        outcome = "loss"

    return {
        "direction": direction,
        "confidence": confidence,
        "entry_price": entry_price,
        "outcome": outcome,
        "pnl": pnl,
        "fee": total_fee,
    }

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(trades: list[dict]) -> dict:
    """Compute performance metrics from trade list."""
    if not trades:
        return {
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_pnl": 0.0,
            "num_trades": 0,
            "avg_pnl_per_trade": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
        }

    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    win_rate = len(wins) / len(pnls) if pnls else 0.0
    gross_profit = sum(wins) if wins else 0.0
    gross_loss = abs(sum(losses)) if losses else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
    total_pnl = sum(pnls)
    avg_pnl = total_pnl / len(pnls) if pnls else 0.0

    # Max drawdown from cumulative PnL curve
    cum_pnl = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cum_pnl)
    drawdowns = cum_pnl - running_max
    max_drawdown = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Sharpe ratio (annualized, assuming 15-min periods)
    # ~35,040 fifteen-minute periods per year
    periods_per_year = 365.25 * 24 * 4
    pnl_arr = np.array(pnls)
    if len(pnl_arr) > 1 and np.std(pnl_arr) > 0:
        sharpe = (np.mean(pnl_arr) / np.std(pnl_arr)) * np.sqrt(periods_per_year)
    else:
        sharpe = 0.0

    return {
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "total_pnl": total_pnl,
        "num_trades": len(pnls),
        "avg_pnl_per_trade": avg_pnl,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe,
    }

# ---------------------------------------------------------------------------
# Main backtest
# ---------------------------------------------------------------------------

def run_backtest(split: str = "val") -> dict:
    """Run the full backtest and return metrics dict."""
    np.random.seed(RANDOM_SEED)

    # Import strategy
    try:
        from strategy import predict
    except ImportError as e:
        print(f"ERROR: Cannot import strategy module: {e}", file=sys.stderr)
        sys.exit(1)

    # Load data
    full_df = load_data(DATA_FILE)
    eval_df = split_data(full_df, split)
    print(f"Data loaded: {len(full_df)} total candles, {len(eval_df)} in '{split}' split")

    trades = []
    skips = 0
    errors = 0
    t0 = time.time()

    for history_df, window_open, window_close, window_ts in generate_windows(eval_df, full_df):
        # Call strategy with exception handling
        try:
            result = predict(history_df, window_open)
            if isinstance(result, tuple) and len(result) == 2:
                direction, confidence = result
            else:
                errors += 1
                continue
        except Exception:
            traceback.print_exc()
            errors += 1
            continue

        # Validate direction
        if not isinstance(direction, str):
            errors += 1
            continue
        direction = direction.upper()
        if direction == "SKIP" or direction not in ("UP", "DOWN"):
            skips += 1
            continue

        # Validate confidence
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            errors += 1
            continue
        confidence = max(0.01, min(0.99, confidence))

        # Compute trade
        trade = compute_trade_pnl(direction, confidence, window_open, window_close)
        trade["timestamp"] = window_ts
        trade["window_open"] = window_open
        trade["window_close"] = window_close
        trades.append(trade)

    elapsed = time.time() - t0

    # Compute metrics
    metrics = compute_metrics(trades)

    # Print summary
    print(f"\nBacktest complete in {elapsed:.1f}s")
    print(f"Windows evaluated: {len(trades) + skips + errors}")
    print(f"Trades taken: {len(trades)}, Skipped: {skips}, Errors: {errors}")

    if metrics["num_trades"] < MIN_TRADES:
        print(f"\nWARNING: Only {metrics['num_trades']} trades taken "
              f"(minimum {MIN_TRADES} required for statistical validity)")

    # Write trade log
    log_path = Path(__file__).parent / "trade_log.csv"
    if trades:
        log_df = pd.DataFrame(trades)
        log_df.to_csv(log_path, index=False)
        print(f"Trade log written to {log_path}")
    else:
        print("No trades to log.")

    # Print results in autoresearch-compatible format
    pf_display = f"{metrics['profit_factor']:.4f}"
    if metrics["profit_factor"] == float("inf"):
        pf_display = "inf"

    print("---")
    print(f"win_rate:          {metrics['win_rate']:.4f}")
    print(f"profit_factor:     {pf_display}")
    print(f"total_pnl:         {metrics['total_pnl']:.2f}")
    print(f"num_trades:        {metrics['num_trades']}")
    print(f"avg_pnl_per_trade: {metrics['avg_pnl_per_trade']:.4f}")
    print(f"max_drawdown:      {metrics['max_drawdown']:.2f}")
    print(f"sharpe_ratio:      {metrics['sharpe_ratio']:.4f}")

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kalshi 15-min BTC backtest harness")
    parser.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="val",
        help="Which data split to evaluate on (default: val)",
    )
    args = parser.parse_args()
    run_backtest(split=args.split)
