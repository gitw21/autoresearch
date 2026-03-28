"""
Phase 2 -- Live Paper Trading Harness for Kalshi 15-minute BTC prediction markets.

Connects to Binance WebSocket for real-time BTC/USDT 1-minute candles,
runs the strategy on each 15-minute boundary, and logs simulated trades.
Optionally polls Kalshi REST API for live contract prices.

Usage:
    python live_harness.py                        # run forever
    python live_harness.py --duration 120         # run for 2 hours
    python live_harness.py --no-kalshi            # skip Kalshi polling
    python live_harness.py --duration 60 --no-kalshi
"""

import argparse
import asyncio
import json
import os
import signal
import sys
import time
from collections import deque
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import websockets

from strategy import predict

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BINANCE_WS_URL = "wss://stream.binance.com:9443/ws/btcusdt@kline_1m"
KALSHI_MARKETS_URL = (
    "https://api.elections.kalshi.com/trade-api/v2/markets"
    "?series_ticker=KXBTC15M&status=open"
)

BUFFER_SIZE = 500          # rolling 1-min candle buffer
WS_MAX_RETRIES = 5         # reconnection attempts before giving up
WS_RETRY_DELAY = 5         # seconds between reconnect attempts
KALSHI_POLL_INTERVAL = 30   # seconds between Kalshi API polls

CONTRACTS_PER_TRADE = 10
PAYOUT = 1.00               # payout on win


def kalshi_fee_per_contract(entry_price: float) -> float:
    """Kalshi taker fee: 0.07 * price * (1 - price), capped at $0.02."""
    return min(0.07 * entry_price * (1.0 - entry_price), 0.02)

RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(RESULTS_DIR, "live_results.tsv")

# ---------------------------------------------------------------------------
# Candle buffer
# ---------------------------------------------------------------------------


class CandleBuffer:
    """Fixed-size rolling buffer of 1-minute OHLCV candles."""

    def __init__(self, maxlen=BUFFER_SIZE):
        self._buf = deque(maxlen=maxlen)

    def append(self, candle: dict):
        """Append a finalized candle. Expects keys: timestamp, open, high, low, close, volume."""
        self._buf.append(candle)

    def __len__(self):
        return len(self._buf)

    def to_dataframe(self) -> pd.DataFrame:
        if not self._buf:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(list(self._buf))
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df


# ---------------------------------------------------------------------------
# Trade ledger
# ---------------------------------------------------------------------------


class Ledger:
    """Tracks paper trades and running statistics."""

    def __init__(self):
        self.trades = []
        self.wins = 0
        self.losses = 0
        self.total_pnl = 0.0
        self.gross_profit = 0.0
        self.gross_loss = 0.0

    @property
    def num_trades(self):
        return self.wins + self.losses

    @property
    def win_rate(self):
        return self.wins / self.num_trades if self.num_trades > 0 else 0.0

    @property
    def profit_factor(self):
        if self.gross_loss == 0:
            return float("inf") if self.gross_profit > 0 else 0.0
        return self.gross_profit / abs(self.gross_loss)

    def record(self, ts, direction, confidence, entry_price, exit_price, actual_direction):
        """Record a completed trade and compute PnL."""
        won = (direction == actual_direction)

        # PnL model: matches backtest.py Kalshi fee model
        fee_per = kalshi_fee_per_contract(confidence)
        total_fee = fee_per * CONTRACTS_PER_TRADE
        if won:
            pnl = (PAYOUT - confidence) * CONTRACTS_PER_TRADE - total_fee
            self.wins += 1
            self.gross_profit += pnl
        else:
            pnl = -(confidence * CONTRACTS_PER_TRADE + total_fee)
            self.losses += 1
            self.gross_loss += pnl  # negative value

        self.total_pnl += pnl

        trade = {
            "timestamp": ts.isoformat(),
            "direction": direction,
            "confidence": round(confidence, 4),
            "entry_price": round(entry_price, 2),
            "exit_price": round(exit_price, 2),
            "actual": actual_direction,
            "won": int(won),
            "pnl": round(pnl, 4),
            "cumulative_pnl": round(self.total_pnl, 4),
        }
        self.trades.append(trade)
        return trade

    def summary_str(self):
        lines = [
            "---",
            f"win_rate:         {self.win_rate:.4f}",
            f"profit_factor:    {self.profit_factor:.4f}" if self.profit_factor != float("inf")
            else "profit_factor:    inf",
            f"total_pnl:        {self.total_pnl:.2f}",
            f"num_trades:        {self.num_trades}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Results file I/O
# ---------------------------------------------------------------------------


def _init_results_file():
    """Create the TSV results file with a header if it does not already exist."""
    if not os.path.exists(RESULTS_FILE):
        header = "\t".join([
            "timestamp", "direction", "confidence", "entry_price",
            "exit_price", "actual", "won", "pnl", "cumulative_pnl",
        ])
        with open(RESULTS_FILE, "w") as f:
            f.write(header + "\n")


def _append_result(trade: dict):
    """Append one trade row to the TSV results file."""
    row = "\t".join(str(trade[k]) for k in [
        "timestamp", "direction", "confidence", "entry_price",
        "exit_price", "actual", "won", "pnl", "cumulative_pnl",
    ])
    with open(RESULTS_FILE, "a") as f:
        f.write(row + "\n")


# ---------------------------------------------------------------------------
# Kalshi poller (synchronous, run in executor)
# ---------------------------------------------------------------------------


def poll_kalshi():
    """Fetch current open KXBTC15M markets from Kalshi. Returns dict or None."""
    try:
        resp = requests.get(KALSHI_MARKETS_URL, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        markets = data.get("markets", [])
        if markets:
            return markets
    except Exception as exc:
        _log(f"Kalshi poll error (non-fatal): {exc}")
    return None


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _log(msg):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Main async harness
# ---------------------------------------------------------------------------


class LiveHarness:
    def __init__(self, duration_minutes=None, poll_kalshi=True):
        self.duration_minutes = duration_minutes
        self.poll_kalshi = poll_kalshi
        self.buffer = CandleBuffer(maxlen=BUFFER_SIZE)
        self.ledger = Ledger()
        self.running = True
        self.kalshi_data = None

        # Track the current pending prediction awaiting resolution
        self._pending = None  # dict with keys: ts, direction, confidence, entry_price

    # -- shutdown --------------------------------------------------------

    def request_stop(self):
        self.running = False

    def print_summary(self):
        print("\n" + self.ledger.summary_str(), flush=True)

    # -- Kalshi background poller ----------------------------------------

    async def _kalshi_loop(self):
        """Poll Kalshi every KALSHI_POLL_INTERVAL seconds."""
        loop = asyncio.get_running_loop()
        while self.running:
            try:
                data = await loop.run_in_executor(None, poll_kalshi)
                if data is not None:
                    self.kalshi_data = data
            except Exception:
                pass
            await asyncio.sleep(KALSHI_POLL_INTERVAL)

    # -- duration watchdog -----------------------------------------------

    async def _duration_watchdog(self):
        if self.duration_minutes is None:
            return
        await asyncio.sleep(self.duration_minutes * 60)
        _log(f"Duration limit reached ({self.duration_minutes} min). Stopping.")
        self.request_stop()

    # -- process a finalized 1-min candle --------------------------------

    def _on_candle(self, candle: dict):
        """Handle a finalized 1-minute candle."""
        self.buffer.append(candle)

        ts = candle["timestamp"]
        minute = ts.minute

        # --- Resolve pending prediction at the boundary ---
        if self._pending is not None:
            pending_ts = self._pending["ts"]
            # Check if we've reached or passed the 15-min window close
            elapsed = (ts - pending_ts).total_seconds()
            if elapsed >= 15 * 60 - 60:
                # This candle is at or past the window close -- resolve.
                exit_price = candle["close"]
                entry_price = self._pending["entry_price"]
                actual = "UP" if exit_price > entry_price else "DOWN"
                trade = self.ledger.record(
                    pending_ts,
                    self._pending["direction"],
                    self._pending["confidence"],
                    entry_price,
                    exit_price,
                    actual,
                )
                _append_result(trade)
                result_tag = " WIN " if trade["won"] else " LOSS"
                pnl_sign = "+" if trade["pnl"] >= 0 else ""
                _log(
                    f"RESULT:  {result_tag} | PnL: {pnl_sign}${trade['pnl']:.2f} | "
                    f"Running: W:{self.ledger.wins} L:{self.ledger.losses} | "
                    f"Win Rate: {self.ledger.win_rate * 100:.1f}%"
                )
                self._pending = None

        # --- Trigger new prediction on 15-minute boundary ---
        if minute % 15 == 0 and self._pending is None:
            df = self.buffer.to_dataframe()
            if len(df) < 30:
                _log(f"Buffer warming up ({len(df)}/{BUFFER_SIZE} candles). Skipping.")
                return

            current_price = candle["close"]
            try:
                direction, confidence = predict(df, current_price)
            except Exception as exc:
                _log(f"Strategy error (non-fatal): {exc}")
                return

            # Validate and normalize (matches backtest.py behavior)
            if not isinstance(direction, str):
                _log(f"Strategy returned non-string direction: {direction}")
                return
            direction = direction.upper()
            confidence = max(0.01, min(0.99, float(confidence)))

            if direction == "SKIP":
                _log(
                    f"SKIP @ {confidence:.2f} confidence | "
                    f"BTC: ${current_price:,.2f}"
                )
                return

            _log(
                f"PREDICT: {direction} @ {confidence:.2f} confidence | "
                f"BTC: ${current_price:,.2f}"
            )
            self._pending = {
                "ts": ts,
                "direction": direction,
                "confidence": confidence,
                "entry_price": current_price,
            }

    # -- WebSocket listener ----------------------------------------------

    async def _ws_listen(self):
        """Connect to Binance WebSocket and process kline messages."""
        retries = 0
        while self.running and retries < WS_MAX_RETRIES:
            try:
                _log(f"Connecting to Binance WebSocket ...")
                async with websockets.connect(
                    BINANCE_WS_URL,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=10,
                ) as ws:
                    retries = 0  # reset on successful connection
                    _log("Connected. Streaming 1-minute candles.")
                    while self.running:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=60)
                        except asyncio.TimeoutError:
                            # No message in 60s -- send a pong to keep alive
                            continue

                        msg = json.loads(raw)
                        if msg.get("e") != "kline":
                            continue

                        k = msg["k"]
                        if not k.get("x"):
                            # Candle not yet closed -- ignore partial updates
                            continue

                        candle = {
                            "timestamp": datetime.fromtimestamp(
                                k["t"] / 1000, tz=timezone.utc
                            ),
                            "open": float(k["o"]),
                            "high": float(k["h"]),
                            "low": float(k["l"]),
                            "close": float(k["c"]),
                            "volume": float(k["v"]),
                        }
                        self._on_candle(candle)

            except websockets.ConnectionClosed as exc:
                retries += 1
                _log(f"WebSocket closed: {exc}. Retry {retries}/{WS_MAX_RETRIES} "
                     f"in {WS_RETRY_DELAY}s ...")
                await asyncio.sleep(WS_RETRY_DELAY)
            except Exception as exc:
                retries += 1
                _log(f"WebSocket error: {exc}. Retry {retries}/{WS_MAX_RETRIES} "
                     f"in {WS_RETRY_DELAY}s ...")
                await asyncio.sleep(WS_RETRY_DELAY)

        if retries >= WS_MAX_RETRIES:
            _log(f"Max WebSocket retries ({WS_MAX_RETRIES}) exceeded. Shutting down.")
            self.request_stop()

    # -- orchestrator -----------------------------------------------------

    async def run(self):
        _init_results_file()
        _log("Live paper trading harness starting.")
        _log(f"Kalshi polling: {'ON' if self.poll_kalshi else 'OFF'}")
        if self.duration_minutes:
            _log(f"Auto-stop after {self.duration_minutes} minutes.")

        tasks = [asyncio.create_task(self._ws_listen())]

        if self.poll_kalshi:
            tasks.append(asyncio.create_task(self._kalshi_loop()))

        if self.duration_minutes is not None:
            tasks.append(asyncio.create_task(self._duration_watchdog()))

        # Wait until the harness is told to stop
        while self.running:
            await asyncio.sleep(1)

        # Cancel background tasks
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        self.print_summary()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Live paper trading harness for Kalshi 15-min BTC markets."
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=None,
        metavar="MINUTES",
        help="Auto-stop after this many minutes (default: run forever).",
    )
    parser.add_argument(
        "--no-kalshi",
        action="store_true",
        help="Skip Kalshi REST API polling.",
    )
    args = parser.parse_args()

    harness = LiveHarness(
        duration_minutes=args.duration,
        poll_kalshi=not args.no_kalshi,
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # Graceful shutdown on SIGINT / SIGTERM
    def _shutdown_handler(signum, frame):
        _log("Shutdown signal received. Finishing up ...")
        harness.request_stop()

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    try:
        loop.run_until_complete(harness.run())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
