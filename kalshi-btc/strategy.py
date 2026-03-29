# This file is modified by the autoresearch optimization agent

import numpy as np
import pandas as pd


def _compute_rsi(closes, period=14):
    """Calculate RSI over a series of close prices."""
    deltas = closes.diff()
    gains = deltas.clip(lower=0)
    losses = (-deltas).clip(lower=0)
    avg_gain = gains.rolling(window=period, min_periods=period).mean()
    avg_loss = losses.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_momentum(closes, period):
    """Calculate percentage change over the given period."""
    if len(closes) < period + 1:
        return 0.0
    base = closes.iloc[-1 - period]
    if base == 0:
        return 0.0
    return (closes.iloc[-1] - base) / base


def predict(history_df, current_price):
    """
    Predict BTC direction for the next 15-minute window.

    Returns:
        tuple: (direction, confidence) — direction is "UP", "DOWN", or "SKIP"
    """
    closes = history_df["close"]

    if len(closes) < 20:
        return ("SKIP", 0.51)

    rsi_series = _compute_rsi(closes, period=14)
    rsi = rsi_series.iloc[-1] if not rsi_series.empty and not np.isnan(rsi_series.iloc[-1]) else 50.0

    mom_5 = _compute_momentum(closes, 5)

    # Detect trading session from last bar's UTC timestamp
    try:
        hour_utc = pd.to_datetime(history_df["timestamp"].iloc[-1]).hour
    except Exception:
        hour_utc = 12  # default to non-US session on error

    # Session boundaries (UTC)
    us_session = 13 <= hour_utc <= 21       # US: 13-21 UTC
    europe_session = 7 <= hour_utc < 13     # Europe: 7-13 UTC
    # Asia: 22+ or <7 UTC (implied)

    # DOWN: RSI extreme overbought + short-term reversal + prior 15-min window was up
    # Skip DOWN during US session — historically ~14% win rate there
    if rsi > 75 and mom_5 < 0 and not us_session:
        if len(closes) >= 15:
            prev_window_up = closes.iloc[-1] > history_df["open"].iloc[-15]
            if prev_window_up:
                return ("DOWN", 0.55)

    # UP: RSI extreme oversold + short-term reversal
    # Skip UP during Europe session — historically ~40% win rate there
    # Relax RSI threshold to 28 for Asia/US (73-74% quality)
    # Relax mom_60 filter slightly (0.002 instead of 0.001) to pick up borderline trades
    if not europe_session:
        if rsi < 28 and rsi > 10 and mom_5 > 0:
            mom_60 = _compute_momentum(closes, 60)
            if mom_60 < 0.002:
                return ("UP", 0.55)

    return ("SKIP", 0.51)
