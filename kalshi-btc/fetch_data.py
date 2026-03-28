"""
Download historical 1-minute BTC/USDT candle data from Binance for backtesting.

Sources:
- Bulk data: data.binance.vision (monthly ZIP archives)
- REST API fallback: api.binance.com (for current/recent month)
"""

import io
import os
import time
import zipfile
from datetime import datetime, timezone

import pandas as pd
import requests

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_FILE = os.path.join(DATA_DIR, "btcusdt_1m.parquet")

COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "count",
    "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]

BULK_URL = (
    "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/"
    "BTCUSDT-1m-{year}-{month:02d}.zip"
)

API_URL = "https://api.binance.com/api/v3/klines"

# Binance switched spot timestamps from milliseconds to microseconds on 2025-01-01.
MICRO_CUTOFF_MS = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds


def _request_with_retries(url, params=None, stream=False):
    """GET with retries on network/server errors."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, stream=stream, timeout=60)
            resp.raise_for_status()
            return resp
        except (requests.RequestException, IOError) as e:
            # Don't retry client errors (4xx) — they won't resolve on retry
            if hasattr(e, "response") and e.response is not None and 400 <= e.response.status_code < 500:
                raise
            if attempt == MAX_RETRIES:
                raise
            print(f"  Retry {attempt}/{MAX_RETRIES} after error: {e}")
            time.sleep(RETRY_DELAY * attempt)


def _normalize_timestamps(df):
    """Convert open_time/close_time to milliseconds, handling the 2025+ microsecond format."""
    for col in ("open_time", "close_time"):
        # Microsecond timestamps are ~1000x larger than millisecond ones.
        # A millisecond timestamp for 2025-01-01 is ~1.735e12; a microsecond one is ~1.735e15.
        mask = df[col] > 1e13
        df.loc[mask, col] = df.loc[mask, col] // 1000
    return df


def _parse_csv(raw_bytes):
    """Parse a kline CSV (no header) into a DataFrame."""
    df = pd.read_csv(io.BytesIO(raw_bytes), header=None, names=COLUMNS)
    df = _normalize_timestamps(df)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume",
                "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"):
        df[col] = df[col].astype(float)
    df["count"] = df["count"].astype(int)
    df = df.drop(columns=["ignore"])
    df = df.set_index("open_time")
    return df


def download_monthly_zip(year, month):
    """Download and parse a monthly ZIP from data.binance.vision. Returns DataFrame or None."""
    url = BULK_URL.format(year=year, month=month)
    print(f"  Downloading {url}")
    try:
        resp = _request_with_retries(url)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            print(f"  Not available (404), will use API fallback.")
            return None
        raise

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        raw = zf.read(csv_name)

    return _parse_csv(raw)


def download_via_api(start_dt, end_dt):
    """Fetch 1m klines from Binance REST API, paginating in 1000-candle chunks."""
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    all_rows = []
    cursor = start_ms

    print(f"  Fetching from API: {start_dt.date()} to {end_dt.date()}")
    while cursor < end_ms:
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": cursor,
            "endTime": end_ms,
            "limit": 1000,
        }
        resp = _request_with_retries(API_URL, params=params)
        rows = resp.json()
        if not rows:
            break
        all_rows.extend(rows)
        # Next page starts after the last candle's open_time.
        cursor = rows[-1][0] + 1
        if len(rows) < 1000:
            break
        # Be polite to the public API.
        time.sleep(0.25)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=COLUMNS)
    # API always returns numbers (not strings for times), but ensure int.
    df["open_time"] = df["open_time"].astype(int)
    df["close_time"] = df["close_time"].astype(int)
    df = _normalize_timestamps(df)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume",
                "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"):
        df[col] = df[col].astype(float)
    df["count"] = df["count"].astype(int)
    df = df.drop(columns=["ignore"])
    df = df.set_index("open_time")
    return df


def _month_range(start_year, start_month, end_year, end_month):
    """Yield (year, month) tuples from start to end inclusive."""
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


def fetch_data(months_back=6):
    """Download BTC/USDT 1m data for the last `months_back` months and save to parquet."""
    os.makedirs(DATA_DIR, exist_ok=True)

    now = datetime.now(timezone.utc)
    # Calculate start date: go back `months_back` months.
    start_month = now.month - months_back
    start_year = now.year
    while start_month <= 0:
        start_month += 12
        start_year -= 1

    print(f"Fetching data from {start_year}-{start_month:02d} to {now.year}-{now.month:02d}")

    frames = []
    api_needed_from = None

    for year, month in _month_range(start_year, start_month, now.year, now.month):
        print(f"[{year}-{month:02d}]")
        df = download_monthly_zip(year, month)
        if df is not None and not df.empty:
            frames.append(df)
            print(f"  Got {len(df):,} rows")
        else:
            # This month's bulk data isn't available; fall back to API from here.
            api_needed_from = datetime(year, month, 1, tzinfo=timezone.utc)
            break

    # Fill remaining period with API data.
    if api_needed_from is not None:
        print(f"[API fallback from {api_needed_from.date()}]")
        df_api = download_via_api(api_needed_from, now)
        if not df_api.empty:
            frames.append(df_api)
            print(f"  Got {len(df_api):,} rows from API")

    if not frames:
        print("No data downloaded.")
        return pd.DataFrame()

    combined = pd.concat(frames)
    combined = combined[~combined.index.duplicated(keep="last")]
    combined = combined.sort_index()

    # Reset index so open_time becomes a regular column, rename to match backtest.py
    combined = combined.reset_index().rename(columns={"open_time": "timestamp"})
    # Keep only the columns the backtest harness needs
    combined = combined[["timestamp", "open", "high", "low", "close", "volume"]]
    combined.to_parquet(OUTPUT_FILE, engine="pyarrow", index=False)
    print(f"\nSaved {len(combined):,} rows to {OUTPUT_FILE}")
    print(f"Range: {combined['timestamp'].min()} -> {combined['timestamp'].max()}")
    return combined


if __name__ == "__main__":
    fetch_data()
