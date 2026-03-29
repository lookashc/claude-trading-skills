"""Tests for yfinance fallback client — FMP-compatible data format."""

import os
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _make_mock_fast_info(
    last_price=150.0,
    year_high=180.0,
    year_low=100.0,
    previous_close=148.0,
    last_volume=50_000_000,
):
    """Create a mock fast_info object with given attributes."""
    fi = MagicMock()
    fi.last_price = last_price
    fi.year_high = year_high
    fi.year_low = year_low
    fi.previous_close = previous_close
    fi.last_volume = last_volume
    return fi


def _make_mock_history_df(days=5, base_close=150.0):
    """Create a mock DataFrame matching yfinance ticker.history() output."""
    dates = pd.date_range(end=datetime(2026, 3, 27), periods=days, freq="B")
    data = {
        "Open": [base_close - 1 + i for i in range(days)],
        "High": [base_close + 2 + i for i in range(days)],
        "Low": [base_close - 3 + i for i in range(days)],
        "Close": [base_close + i for i in range(days)],
        "Volume": [50_000_000 + i * 1_000_000 for i in range(days)],
    }
    return pd.DataFrame(data, index=dates)


class TestGetQuote:
    """Test get_quote returns FMP-compatible format."""

    @patch("yfinance_client.yf")
    def test_returns_fmp_format(self, mock_yf):
        import yfinance_client

        ticker = MagicMock()
        ticker.fast_info = _make_mock_fast_info(
            last_price=5500.0,
            year_high=6100.0,
            year_low=4800.0,
            previous_close=5480.0,
            last_volume=3_500_000_000,
        )
        ticker.info = {}
        mock_yf.Ticker.return_value = ticker

        result = yfinance_client.get_quote("^GSPC")

        assert result is not None
        assert isinstance(result, list)
        assert len(result) == 1
        q = result[0]
        assert q["symbol"] == "^GSPC"
        assert q["price"] == 5500.0
        assert q["yearHigh"] == 6100.0
        assert q["yearLow"] == 4800.0
        assert q["previousClose"] == 5480.0
        assert q["volume"] == 3_500_000_000

    @patch("yfinance_client.yf")
    def test_returns_none_on_no_price(self, mock_yf):
        import yfinance_client

        ticker = MagicMock()
        ticker.fast_info = _make_mock_fast_info(last_price=None)
        ticker.info = {}
        mock_yf.Ticker.return_value = ticker

        result = yfinance_client.get_quote("INVALID")
        assert result is None

    def test_returns_none_when_yfinance_unavailable(self):
        import yfinance_client

        with patch.object(yfinance_client, "yf", None):
            result = yfinance_client.get_quote("^GSPC")
            assert result is None


class TestGetHistoricalPrices:
    """Test get_historical_prices returns FMP-compatible format."""

    @patch("yfinance_client.yf")
    def test_returns_fmp_format(self, mock_yf):
        import yfinance_client

        ticker = MagicMock()
        ticker.history.return_value = _make_mock_history_df(days=5)
        mock_yf.Ticker.return_value = ticker

        result = yfinance_client.get_historical_prices("^GSPC", days=5)

        assert result is not None
        assert "symbol" in result
        assert result["symbol"] == "^GSPC"
        assert "historical" in result
        assert len(result["historical"]) == 5

        bar = result["historical"][0]
        assert "date" in bar
        assert "open" in bar
        assert "high" in bar
        assert "low" in bar
        assert "close" in bar
        assert "volume" in bar
        assert isinstance(bar["date"], str)
        assert isinstance(bar["close"], float)
        assert isinstance(bar["volume"], int)

    @patch("yfinance_client.yf")
    def test_most_recent_first(self, mock_yf):
        """FMP convention: historical[0] is most recent."""
        import yfinance_client

        ticker = MagicMock()
        ticker.history.return_value = _make_mock_history_df(days=10)
        mock_yf.Ticker.return_value = ticker

        result = yfinance_client.get_historical_prices("^GSPC", days=10)

        dates = [bar["date"] for bar in result["historical"]]
        assert dates == sorted(dates, reverse=True)

    @patch("yfinance_client.yf")
    def test_returns_none_on_empty(self, mock_yf):
        import yfinance_client

        ticker = MagicMock()
        ticker.history.return_value = pd.DataFrame()
        mock_yf.Ticker.return_value = ticker

        result = yfinance_client.get_historical_prices("INVALID", days=30)
        assert result is None


class TestBatchOperations:
    """Test batch quote and historical functions."""

    @patch("yfinance_client.yf")
    def test_batch_quotes(self, mock_yf):
        import yfinance_client

        def make_ticker(symbol, price, year_high):
            t = MagicMock()
            t.fast_info = _make_mock_fast_info(last_price=price, year_high=year_high)
            t.info = {}
            return t

        mock_yf.Ticker.side_effect = lambda s: {
            "ARKK": make_ticker("ARKK", 64.0, 80.0),
            "SMH": make_ticker("SMH", 200.0, 280.0),
        }.get(s, make_ticker(s, 100.0, 120.0))

        result = yfinance_client.get_batch_quotes(["ARKK", "SMH"])

        assert "ARKK" in result
        assert "SMH" in result
        assert result["ARKK"]["price"] == 64.0
        assert result["SMH"]["price"] == 200.0

    @patch("yfinance_client.yf")
    def test_batch_historical(self, mock_yf):
        import yfinance_client

        ticker = MagicMock()
        ticker.history.return_value = _make_mock_history_df(days=5)
        mock_yf.Ticker.return_value = ticker

        result = yfinance_client.get_batch_historical(["ARKK", "SMH"], days=5)

        assert "ARKK" in result
        assert "SMH" in result
        assert len(result["ARKK"]) == 5
        assert len(result["SMH"]) == 5


class TestAvailability:
    """Test is_available check."""

    def test_is_available_true(self):
        import yfinance_client

        assert yfinance_client.is_available() is True

    def test_is_available_false_when_yf_none(self):
        import yfinance_client

        with patch.object(yfinance_client, "yf", None):
            assert yfinance_client.is_available() is False
