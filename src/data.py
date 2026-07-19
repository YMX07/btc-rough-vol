"""
BTC OHLCV fetcher via Binance public REST API (no key required).
Run locally — this sandbox's network allowlist doesn't include
api.binance.com, so this module is untested in this environment.
Verify against your usual Binance connectivity before trusting output.
"""

from __future__ import annotations
import requests
import pandas as pd

BINANCE_BASE = "https://api.binance.com/api/v3/klines"


def fetch_klines(symbol: str = "BTCUSDT", interval: str = "1m",
                  limit: int = 1000, start_ms: int | None = None) -> pd.DataFrame:
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_ms:
        params["startTime"] = start_ms

    resp = requests.get(BINANCE_BASE, params=params, timeout=15)
    resp.raise_for_status()
    raw = resp.json()

    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "n_trades",
            "taker_buy_base", "taker_buy_quote", "ignore"]
    df = pd.DataFrame(raw, columns=cols)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.set_index("open_time")[["open", "high", "low", "close", "volume"]]


def fetch_klines_range(symbol: str, interval: str, start: str, end: str) -> pd.DataFrame:
    """Paginate through Binance's 1000-row cap to cover [start, end)."""
    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    end_ms = int(pd.Timestamp(end).timestamp() * 1000)
    frames = []
    cursor = start_ms
    n_requests = 0
    while cursor < end_ms:
        chunk = fetch_klines(symbol, interval, limit=1000, start_ms=cursor)
        if chunk.empty:
            break
        frames.append(chunk)
        cursor = int(chunk.index[-1].timestamp() * 1000) + 1
        n_requests += 1
        if n_requests % 10 == 0:
            print(f"  ...fetched {n_requests} batches, up to {chunk.index[-1]}", flush=True)
    print(f"  done: {n_requests} batches, {sum(len(f) for f in frames)} rows", flush=True)
    return pd.concat(frames).sort_index() if frames else pd.DataFrame()