#!/usr/bin/env python3
"""
yfinance fallback data provider for Market Top Detector.

Returns data in FMP-compatible dict format so calculators receive
identical structures regardless of data source.

Used as a third-tier fallback when both FMP stable and v3 endpoints fail.
"""

import sys
from datetime import datetime, timedelta
from typing import Optional

try:
    import yfinance as yf
except ImportError:
    yf = None


def is_available() -> bool:
    """Check if yfinance is importable."""
    return yf is not None


def get_quote(symbol: str) -> Optional[list[dict]]:
    """
    Fetch quote for a single symbol via yfinance.

    Returns data in FMP quote format:
        [{"symbol": "^GSPC", "price": 5500.0, "yearHigh": 6100.0,
          "previousClose": 5480.0, "volume": 3500000000, ...}]

    Returns None on failure.
    """
    if not yf:
        return None
    try:
        ticker = yf.Ticker(symbol)
        fast = ticker.fast_info
        info = ticker.info or {}

        price = getattr(fast, "last_price", None)
        if price is None:
            price = info.get("regularMarketPrice", 0)
        if not price:
            return None

        previous_close = getattr(fast, "previous_close", None) or info.get("previousClose", 0)
        year_high = getattr(fast, "year_high", None) or info.get("fiftyTwoWeekHigh", 0)
        year_low = getattr(fast, "year_low", None) or info.get("fiftyTwoWeekLow", 0)
        volume = getattr(fast, "last_volume", None) or info.get("volume", 0)

        return [
            {
                "symbol": symbol,
                "price": float(price),
                "yearHigh": float(year_high) if year_high else 0,
                "yearLow": float(year_low) if year_low else 0,
                "previousClose": float(previous_close) if previous_close else 0,
                "volume": int(volume) if volume else 0,
            }
        ]
    except Exception as e:
        print(f"WARNING: yfinance fallback failed for {symbol}: {e}", file=sys.stderr)
        return None


def get_historical_prices(symbol: str, days: int = 365) -> Optional[dict]:
    """
    Fetch historical daily OHLCV via yfinance.

    Returns data in FMP historical format:
        {"symbol": "^GSPC", "historical": [
            {"date": "2026-03-27", "open": 5490.0, "high": 5520.0,
             "low": 5460.0, "close": 5500.0, "volume": 3500000000},
            ...
        ]}

    History is returned most-recent-first (matching FMP convention).
    Returns None on failure.
    """
    if not yf:
        return None
    try:
        ticker = yf.Ticker(symbol)
        # Request extra calendar days to account for weekends/holidays
        calendar_days = int(days * 1.5) + 10
        end = datetime.now()
        start = end - timedelta(days=calendar_days)

        hist = ticker.history(
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval="1d",
        )

        if hist is None or hist.empty:
            return None

        historical = []
        for idx, row in hist.iterrows():
            historical.append(
                {
                    "date": idx.strftime("%Y-%m-%d"),
                    "open": float(row.get("Open", 0)),
                    "high": float(row.get("High", 0)),
                    "low": float(row.get("Low", 0)),
                    "close": float(row.get("Close", 0)),
                    "volume": int(row.get("Volume", 0)),
                }
            )

        # FMP returns most-recent-first; yfinance returns chronological
        historical.reverse()

        if not historical:
            return None

        return {
            "symbol": symbol,
            "historical": historical,
        }
    except Exception as e:
        print(
            f"WARNING: yfinance history fallback failed for {symbol}: {e}",
            file=sys.stderr,
        )
        return None


def get_batch_quotes(symbols: list[str]) -> dict[str, dict]:
    """
    Fetch quotes for multiple symbols, returning {symbol: quote_dict}.

    This mirrors FMPClient.get_batch_quotes return format.
    """
    results = {}
    for symbol in symbols:
        quote_list = get_quote(symbol)
        if quote_list:
            results[symbol] = quote_list[0]
    return results


def get_batch_historical(symbols: list[str], days: int = 50) -> dict[str, list[dict]]:
    """
    Fetch historical prices for multiple symbols.

    Returns {symbol: [bar_dicts]} matching FMPClient.get_batch_historical format.
    """
    results = {}
    for symbol in symbols:
        data = get_historical_prices(symbol, days=days)
        if data and "historical" in data:
            results[symbol] = data["historical"]
    return results
