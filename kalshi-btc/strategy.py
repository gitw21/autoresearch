# This file is modified by the autoresearch optimization agent

import numpy as np
import pandas as pd


def _compute_rsi(closes, period=14):
    """Calculate RSI (Relative Strength Index) over a series of close prices."""
    deltas = closes.diff()
    gains = deltas.clip(lower=0)
    losses = (-deltas).clip(lower=0)

    avg_gain = gains.rolling(window=period, min_periods=period).mean()
    avg_loss = losses.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _compute_momentum(closes, period):
    """Calculate momentum as percentage change over the given period."""
    if len(closes) < period + 1:
        return 0.0
    base = closes.iloc[-1 - period]
    if base == 0:
        return 0.0
    return (closes.iloc[-1] - base) / base


def _compute_volatility(closes, period=30):
    """Calculate volatility as the standard deviation of 1-minute returns."""
    returns = closes.pct_change().dropna()
    if len(returns) < period:
        return returns.std() if len(returns) > 1 else 0.0
    return returns.iloc[-period:].std()


def predict(history_df, current_price):
    """
    Predict BTC direction for the next 15-minute window.

    Args:
        history_df: pandas DataFrame with columns [timestamp, open, high, low, close, volume]
                    Contains the last 500 minutes of 1-minute candle data.
                    Sorted chronologically (oldest first).
        current_price: float, BTC price at the start of the 15-min window

    Returns:
        tuple: (direction, confidence)
            - direction: "UP", "DOWN", or "SKIP"
            - confidence: float between 0.51 and 0.99
    """
    closes = history_df["close"]

    # --- Technical indicators ---
    mom_5 = _compute_momentum(closes, 5)
    mom_15 = _compute_momentum(closes, 15)
    mom_60 = _compute_momentum(closes, 60)

    rsi_series = _compute_rsi(closes, period=14)
    rsi = rsi_series.iloc[-1] if not rsi_series.empty and not np.isnan(rsi_series.iloc[-1]) else 50.0

    volatility = _compute_volatility(closes, period=30)

    # --- Decision logic ---

    # Signal 1: Momentum agreement with RSI confirmation
    if mom_5 > 0 and mom_15 > 0 and rsi > 60:
        return ("UP", 0.55)

    if mom_5 < 0 and mom_15 < 0 and rsi < 40:
        return ("DOWN", 0.55)

    # Signal 2: Mean reversion on extreme RSI
    # RSI extremely overbought but price starting to turn down
    if rsi > 75 and mom_5 < 0:
        return ("DOWN", 0.53)

    # RSI extremely oversold but price starting to turn up
    if rsi < 25 and mom_5 > 0:
        return ("UP", 0.53)

    # No clear signal — skip
    return ("SKIP", 0.51)
