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
    # DOWN skips hr12 (Europe/US transition - most chaotic, 0% quality historically)
    us_session = 12 <= hour_utc <= 21       # US+transition: 12-21 UTC
    europe_session = 7 <= hour_utc < 13     # Europe: 7-13 UTC
    asia_session = not us_session and not europe_session  # 22+ or <7 UTC

    # Volume ratio: current bar vs 20-bar rolling average
    volumes = history_df["volume"]
    if len(volumes) >= 20:
        vol_mean = volumes.rolling(window=20, min_periods=20).mean().iloc[-1]
        vol_ratio = float(volumes.iloc[-1] / vol_mean) if vol_mean > 0 else 1.0
    else:
        vol_ratio = 1.0

    # DOWN: RSI extreme overbought + short-term reversal + prior 15-min window was up
    # Skip DOWN during US session — historically ~14% win rate there
    # Skip DOWN on high-volume bars (vol_ratio > 1.5) — all historical wins had vol_ratio < 1.0
    # Asia session: relax RSI threshold to 72; further to 71 in quiet (vol<1.0) conditions
    # Skip DOWN when borderline RSI (< 76) + last 3 bars rising = reversal not confirmed
    rsi_down_thresh = 71 if (asia_session and vol_ratio < 1.0) else (72 if asia_session else 75)
    mom_3 = _compute_momentum(closes, 3)
    if rsi > rsi_down_thresh and mom_5 < 0 and not us_session and vol_ratio < 1.5:
        if rsi >= 76 or mom_3 <= 0:  # Strong RSI or confirmed reversal in last 3 bars
            if len(closes) >= 15:
                prev_window_up = closes.iloc[-1] > history_df["open"].iloc[-15]
                if prev_window_up:
                    return ("DOWN", 0.55)

    # Secondary DOWN: extreme RSI exhaustion (>90) even when mom5 still positive
    # At RSI>90 the market is so overbought reversal is near-certain; quiet markets (vol<1.0) only
    if rsi > 90 and not us_session and vol_ratio < 1.0:
        if len(closes) >= 15:
            prev_window_up = closes.iloc[-1] > history_df["open"].iloc[-15]
            if prev_window_up:
                return ("DOWN", 0.55)

    # UP: RSI extreme oversold + short-term reversal
    # Skip UP during Europe session — historically ~40% win rate there
    # Skip UP at hr13 (US market open, 9am NY) — volatile continuation, not reversal
    # Skip UP if 30-bar momentum < -1.5% — catching a falling knife, not a reversal
    # Skip UP if price is >0.2% above its 30-bar low — RSI is stale (price already bounced from true bottom)
    # Skip UP when ER7 < 0.01: frozen or actively-choppy market = no directional info in last 7 bars
    if len(closes) >= 7:
        er7_net = abs(float(closes.iloc[-1]) - float(closes.iloc[-7]))
        er7_moves = sum(abs(float(closes.iloc[i]) - float(closes.iloc[i - 1])) for i in range(-6, 0))
        er7 = er7_net / er7_moves if er7_moves > 0 else 0.0
    else:
        er7 = 1.0

    if not europe_session and hour_utc != 13:
        if rsi < 28 and rsi > 10 and mom_5 > 0 and er7 >= 0.01:
            low30 = closes.iloc[-30:].min() if len(closes) >= 30 else closes.min()
            price_vs_low30 = (closes.iloc[-1] - low30) / low30 if low30 > 0 else 0.0
            mom_30 = _compute_momentum(closes, 30)
            mom_60 = _compute_momentum(closes, 60)
            if mom_60 < 0.002 and mom_30 > -0.015 and price_vs_low30 < 0.002:
                return ("UP", 0.55)

    return ("SKIP", 0.51)
