#!/usr/bin/env python3
"""
Data Provider for FTD Detector

Fetches OHLCV market data using Financial Datasets API (Dexter) as primary
source with yfinance as fallback. Returns data in the same format consumed
by rally_tracker.py and post_ftd_monitor.py.

Fallback strategy:
    Dexter (paid, OHLCV + volume) → yfinance (free, OHLCV + volume)
"""

import os
import sys
from datetime import datetime, timedelta
from typing import Optional

try:
    import requests
except ImportError:
    print("ERROR: requests library not found. Install with: pip install requests", file=sys.stderr)
    sys.exit(1)

try:
    import yfinance as yf
except ImportError:
    yf = None

# Logical name → (Dexter ticker, yfinance ticker)
SYMBOL_MAP = {
    "SP500": ("SPY", "^GSPC"),
    "QQQ": ("QQQ", "QQQ"),
}

FD_BASE_URL = "https://api.financialdatasets.ai"
FD_PRICES_ENDPOINT = "/prices/"
FD_SNAPSHOT_ENDPOINT = "/prices/snapshot/"

# HTTP status codes that trigger fallback
FALLBACK_STATUS_CODES = {402, 403, 429, 500, 502, 503}


class DataProvider:
    """Data provider with Financial Datasets API primary + yfinance fallback."""

    def __init__(self, fd_api_key: Optional[str] = None):
        self.fd_api_key = fd_api_key or os.getenv("FINANCIAL_DATASETS_API_KEY")
        if not self.fd_api_key:
            raise ValueError(
                "Financial Datasets API key required. Set FINANCIAL_DATASETS_API_KEY "
                "environment variable or pass fd_api_key parameter."
            )
        self.session = requests.Session()
        self.session.headers.update({"X-API-Key": self.fd_api_key})
        self.cache = {}
        self.api_calls_made = 0
        self._providers_used = set()

    def _resolve_ticker(self, symbol: str, source: str) -> str:
        """Resolve logical name to source-specific ticker."""
        if symbol in SYMBOL_MAP:
            idx = 0 if source == "dexter" else 1
            return SYMBOL_MAP[symbol][idx]
        return symbol

    def _fetch_dexter_historical(
        self, symbol: str, start_date: str, end_date: str
    ) -> Optional[list[dict]]:
        """Fetch historical OHLCV from Financial Datasets API."""
        ticker = self._resolve_ticker(symbol, "dexter")
        url = f"{FD_BASE_URL}{FD_PRICES_ENDPOINT}"
        params = {
            "ticker": ticker,
            "interval": "day",
            "start_date": start_date,
            "end_date": end_date,
        }

        try:
            response = self.session.get(url, params=params, timeout=15)
            self.api_calls_made += 1

            if response.status_code == 200:
                data = response.json()
                raw_bars = data.get("data", [])
                if not raw_bars:
                    return None

                bars = []
                for bar in raw_bars:
                    bars.append(
                        {
                            "date": bar["time"][:10],  # "2026-03-30T00:00:00Z" -> "2026-03-30"
                            "open": float(bar["open"]),
                            "high": float(bar["high"]),
                            "low": float(bar["low"]),
                            "close": float(bar["close"]),
                            "volume": int(bar["volume"]),
                        }
                    )
                self._providers_used.add("dexter")
                return bars

            if response.status_code in FALLBACK_STATUS_CODES:
                print(
                    f"WARNING: Dexter API returned {response.status_code} for {ticker}, "
                    f"falling back to yfinance",
                    file=sys.stderr,
                )
                return None

            print(
                f"WARNING: Dexter API returned {response.status_code}: {response.text[:200]}",
                file=sys.stderr,
            )
            return None

        except requests.exceptions.RequestException as e:
            print(
                f"WARNING: Dexter request failed for {ticker}: {e}, falling back to yfinance",
                file=sys.stderr,
            )
            return None

    def _fetch_yfinance_historical(
        self, symbol: str, start_date: str, end_date: str
    ) -> Optional[list[dict]]:
        """Fetch historical OHLCV from yfinance."""
        if yf is None:
            print("WARNING: yfinance not available", file=sys.stderr)
            return None

        ticker_symbol = self._resolve_ticker(symbol, "yfinance")
        try:
            ticker = yf.Ticker(ticker_symbol)
            hist = ticker.history(start=start_date, end=end_date, interval="1d")

            if hist is None or hist.empty:
                return None

            bars = []
            for idx, row in hist.iterrows():
                bars.append(
                    {
                        "date": idx.strftime("%Y-%m-%d"),
                        "open": float(row.get("Open", 0)),
                        "high": float(row.get("High", 0)),
                        "low": float(row.get("Low", 0)),
                        "close": float(row.get("Close", 0)),
                        "volume": int(row.get("Volume", 0)),
                    }
                )

            self._providers_used.add("yfinance")
            return bars

        except Exception as e:
            print(f"WARNING: yfinance fallback failed for {ticker_symbol}: {e}", file=sys.stderr)
            return None

    def get_historical_prices(self, symbol: str, days: int = 365) -> Optional[dict]:
        """
        Fetch historical daily OHLCV data.

        Returns data in the same format as FMPClient:
            {"symbol": symbol, "historical": [bars]}

        Bars are most-recent-first and contain:
            {"date", "open", "high", "low", "close", "volume"}
        """
        cache_key = f"prices_{symbol}_{days}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        # Calculate date range
        calendar_days = int(days * 1.5) + 10
        end = datetime.now()
        start = end - timedelta(days=calendar_days)
        start_date = start.strftime("%Y-%m-%d")
        end_date = end.strftime("%Y-%m-%d")

        # Try Dexter first
        bars = self._fetch_dexter_historical(symbol, start_date, end_date)

        # Fallback to yfinance
        if bars is None:
            bars = self._fetch_yfinance_historical(symbol, start_date, end_date)

        if bars is None:
            return None

        # Sort most-recent-first (Dexter returns chronological, yfinance too)
        bars.sort(key=lambda b: b["date"], reverse=True)

        result = {"symbol": symbol, "historical": bars}
        self.cache[cache_key] = result
        return result

    def _fetch_dexter_quote(self, symbol: str) -> Optional[float]:
        """Fetch current price from Financial Datasets API snapshot."""
        ticker = self._resolve_ticker(symbol, "dexter")
        url = f"{FD_BASE_URL}{FD_SNAPSHOT_ENDPOINT}"
        params = {"ticker": ticker}

        try:
            response = self.session.get(url, params=params, timeout=15)
            self.api_calls_made += 1

            if response.status_code == 200:
                data = response.json()
                snapshot = data.get("snapshot", {})
                price = snapshot.get("price")
                if price is not None:
                    self._providers_used.add("dexter")
                    return float(price)
                return None

            if response.status_code in FALLBACK_STATUS_CODES:
                print(
                    f"WARNING: Dexter snapshot returned {response.status_code} for {ticker}, "
                    f"falling back to yfinance",
                    file=sys.stderr,
                )
                return None

            return None

        except requests.exceptions.RequestException as e:
            print(f"WARNING: Dexter snapshot failed for {ticker}: {e}", file=sys.stderr)
            return None

    def _fetch_yfinance_quote(self, symbol: str) -> Optional[float]:
        """Fetch current price from yfinance."""
        if yf is None:
            return None

        ticker_symbol = self._resolve_ticker(symbol, "yfinance")
        try:
            ticker = yf.Ticker(ticker_symbol)
            fast = ticker.fast_info
            price = getattr(fast, "last_price", None)
            if price is not None:
                self._providers_used.add("yfinance")
                return float(price)
            return None
        except Exception as e:
            print(f"WARNING: yfinance quote failed for {ticker_symbol}: {e}", file=sys.stderr)
            return None

    def get_quote(self, symbol: str) -> Optional[list[dict]]:
        """
        Fetch current price quote.

        Returns data in FMPClient-compatible format:
            [{"symbol": symbol, "price": float}]
        """
        cache_key = f"quote_{symbol}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        # Try Dexter first
        price = self._fetch_dexter_quote(symbol)

        # Fallback to yfinance
        if price is None:
            price = self._fetch_yfinance_quote(symbol)

        if price is None:
            return None

        result = [{"symbol": symbol, "price": price}]
        self.cache[cache_key] = result
        return result

    def get_api_stats(self) -> dict:
        """Return API usage statistics."""
        providers = self._providers_used
        if len(providers) == 0:
            provider = "none"
        elif len(providers) == 1:
            provider = next(iter(providers))
        else:
            provider = "mixed"

        return {
            "cache_entries": len(self.cache),
            "api_calls_made": self.api_calls_made,
            "provider": provider,
        }
