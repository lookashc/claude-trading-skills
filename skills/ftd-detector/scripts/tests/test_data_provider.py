"""Tests for DataProvider (Dexter primary + yfinance fallback).

Tier A: Dexter primary path (4 tests)
Tier B: Fallback logic (4 tests)
Tier C: yfinance path (2 tests)
Tier D: Caller regression (2 tests)
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

# Ensure scripts directory is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data_provider import DataProvider


def _make_provider():
    """Create a DataProvider with a fake API key."""
    return DataProvider(fd_api_key="test_key")


def _mock_response(status_code, json_data=None):
    """Create a mock response object."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.text = f"HTTP {status_code}"
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    return resp


# Sample Dexter responses
DEXTER_HIST_RESPONSE = {
    "data": [
        {
            "ticker": "SPY",
            "open": 640.11,
            "close": 631.97,
            "high": 640.37,
            "low": 629.28,
            "volume": 99275851,
            "time": "2026-03-30T00:00:00Z",
            "time_milliseconds": 1774828800000,
        },
        {
            "ticker": "SPY",
            "open": 638.94,
            "close": 650.34,
            "high": 651.54,
            "low": 637.98,
            "volume": 152534102,
            "time": "2026-03-31T00:00:00Z",
            "time_milliseconds": 1774915200000,
        },
    ]
}

DEXTER_SNAPSHOT_RESPONSE = {
    "snapshot": {
        "ticker": "SPY",
        "price": 655.83,
        "day_change": 0.09,
        "day_change_pct": 0.014,
    }
}


# =========================================================================
# Tier A — Dexter primary path
# =========================================================================


class TestDexterPrimary:
    """Tier A: Dexter returns valid data."""

    def test_historical_dexter_success(self):
        """Dexter 200 returns bars in most-recent-first order."""
        provider = _make_provider()
        resp = _mock_response(200, DEXTER_HIST_RESPONSE)
        provider.session.get = MagicMock(return_value=resp)

        result = provider.get_historical_prices("SP500", days=80)

        assert result is not None
        assert "historical" in result
        bars = result["historical"]
        assert len(bars) == 2
        # Most-recent-first (reversed from Dexter chronological)
        assert bars[0]["date"] == "2026-03-31"
        assert bars[1]["date"] == "2026-03-30"

    def test_quote_dexter_success(self):
        """Dexter snapshot 200 returns quote list."""
        provider = _make_provider()
        resp = _mock_response(200, DEXTER_SNAPSHOT_RESPONSE)
        provider.session.get = MagicMock(return_value=resp)

        result = provider.get_quote("SP500")

        assert result is not None
        assert len(result) == 1
        assert result[0]["price"] == 655.83

    def test_historical_correct_fields(self):
        """Bars contain exactly date/open/high/low/close/volume."""
        provider = _make_provider()
        resp = _mock_response(200, DEXTER_HIST_RESPONSE)
        provider.session.get = MagicMock(return_value=resp)

        result = provider.get_historical_prices("SP500", days=80)
        bar = result["historical"][0]

        expected_keys = {"date", "open", "high", "low", "close", "volume"}
        assert set(bar.keys()) == expected_keys
        assert isinstance(bar["volume"], int)
        assert isinstance(bar["close"], float)

    def test_dexter_uses_spy_for_sp500(self):
        """SP500 logical name maps to SPY ticker in Dexter HTTP request."""
        provider = _make_provider()
        resp = _mock_response(200, DEXTER_HIST_RESPONSE)
        provider.session.get = MagicMock(return_value=resp)

        provider.get_historical_prices("SP500", days=80)

        call_args = provider.session.get.call_args
        call_params = call_args.kwargs.get("params", {}) if call_args.kwargs else {}
        assert call_params.get("ticker") == "SPY"


# =========================================================================
# Tier B — Fallback logic
# =========================================================================


class TestFallbackLogic:
    """Tier B: Dexter fails, falls back to yfinance."""

    def test_historical_dexter_403_falls_back_to_yfinance(self):
        """Dexter 403 triggers yfinance fallback for historical."""
        provider = _make_provider()
        dexter_resp = _mock_response(403)

        import pandas as pd

        mock_hist = pd.DataFrame(
            {
                "Open": [640.0],
                "High": [641.0],
                "Low": [639.0],
                "Close": [640.5],
                "Volume": [80000000],
            },
            index=pd.to_datetime(["2026-03-30"]),
        )

        provider.session.get = MagicMock(return_value=dexter_resp)

        with patch("data_provider.yf") as mock_yf:
            mock_ticker = MagicMock()
            mock_ticker.history.return_value = mock_hist
            mock_yf.Ticker.return_value = mock_ticker

            result = provider.get_historical_prices("SP500", days=80)

        assert result is not None
        assert len(result["historical"]) == 1
        assert result["historical"][0]["close"] == 640.5

    def test_historical_dexter_timeout_falls_back_to_yfinance(self):
        """Dexter timeout triggers yfinance fallback."""
        import pandas as pd
        import requests as req

        provider = _make_provider()
        provider.session.get = MagicMock(side_effect=req.exceptions.Timeout("timeout"))

        mock_hist = pd.DataFrame(
            {
                "Open": [640.0],
                "High": [641.0],
                "Low": [639.0],
                "Close": [640.5],
                "Volume": [80000000],
            },
            index=pd.to_datetime(["2026-03-30"]),
        )

        with patch("data_provider.yf") as mock_yf:
            mock_ticker = MagicMock()
            mock_ticker.history.return_value = mock_hist
            mock_yf.Ticker.return_value = mock_ticker

            result = provider.get_historical_prices("SP500", days=80)

        assert result is not None
        assert result["historical"][0]["close"] == 640.5

    def test_quote_dexter_402_falls_back_to_yfinance(self):
        """Dexter 402 (payment required) triggers yfinance fallback for quote."""
        provider = _make_provider()
        dexter_resp = _mock_response(402)
        provider.session.get = MagicMock(return_value=dexter_resp)

        with patch("data_provider.yf") as mock_yf:
            mock_ticker = MagicMock()
            mock_fast_info = MagicMock()
            mock_fast_info.last_price = 655.83
            mock_ticker.fast_info = mock_fast_info
            mock_yf.Ticker.return_value = mock_ticker

            result = provider.get_quote("SP500")

        assert result is not None
        assert result[0]["price"] == 655.83

    def test_both_fail_returns_none(self):
        """Dexter 500 + yfinance exception -> None."""
        provider = _make_provider()
        dexter_resp = _mock_response(500)
        provider.session.get = MagicMock(return_value=dexter_resp)

        with patch("data_provider.yf") as mock_yf:
            mock_ticker = MagicMock()
            mock_ticker.history.side_effect = Exception("yfinance down")
            mock_yf.Ticker.return_value = mock_ticker

            result = provider.get_historical_prices("SP500", days=80)

        assert result is None


# =========================================================================
# Tier C — yfinance path
# =========================================================================


class TestYfinancePath:
    """Tier C: yfinance-specific behavior."""

    def test_yfinance_uses_gspc_for_sp500(self):
        """yfinance fallback uses ^GSPC ticker for SP500."""
        provider = _make_provider()
        dexter_resp = _mock_response(403)
        provider.session.get = MagicMock(return_value=dexter_resp)

        import pandas as pd

        mock_hist = pd.DataFrame(
            {
                "Open": [5500.0],
                "High": [5520.0],
                "Low": [5480.0],
                "Close": [5510.0],
                "Volume": [3000000000],
            },
            index=pd.to_datetime(["2026-03-30"]),
        )

        with patch("data_provider.yf") as mock_yf:
            mock_ticker = MagicMock()
            mock_ticker.history.return_value = mock_hist
            mock_yf.Ticker.return_value = mock_ticker

            provider.get_historical_prices("SP500", days=80)

            # yfinance should be called with ^GSPC, not SPY
            mock_yf.Ticker.assert_called_with("^GSPC")

    def test_yfinance_historical_format_matches(self):
        """yfinance path returns same bar format as Dexter path."""
        provider = _make_provider()
        dexter_resp = _mock_response(403)
        provider.session.get = MagicMock(return_value=dexter_resp)

        import pandas as pd

        mock_hist = pd.DataFrame(
            {
                "Open": [640.0, 650.0],
                "High": [641.0, 651.0],
                "Low": [639.0, 649.0],
                "Close": [640.5, 650.5],
                "Volume": [80000000, 90000000],
            },
            index=pd.to_datetime(["2026-03-30", "2026-03-31"]),
        )

        with patch("data_provider.yf") as mock_yf:
            mock_ticker = MagicMock()
            mock_ticker.history.return_value = mock_hist
            mock_yf.Ticker.return_value = mock_ticker

            result = provider.get_historical_prices("QQQ", days=80)

        assert result is not None
        bar = result["historical"][0]
        expected_keys = {"date", "open", "high", "low", "close", "volume"}
        assert set(bar.keys()) == expected_keys
        # Most-recent-first
        assert result["historical"][0]["date"] == "2026-03-31"
        assert result["historical"][1]["date"] == "2026-03-30"


# =========================================================================
# Tier D — Caller regression
# =========================================================================


class TestCallerRegression:
    """Tier D: Verify ftd_detector.main() handles DataProvider failures correctly."""

    def test_ftd_detector_exits_on_historical_failure(self):
        """get_historical_prices -> None => main() calls sys.exit(1) (fatal)."""
        with (
            patch.dict(
                os.environ,
                {"FINANCIAL_DATASETS_API_KEY": "test_key"},  # pragma: allowlist secret
            ),
            patch("sys.argv", ["ftd_detector.py"]),
        ):
            import ftd_detector

            with (
                patch.object(DataProvider, "get_historical_prices", return_value=None),
                patch.object(
                    DataProvider,
                    "get_quote",
                    return_value=[{"symbol": "SP500", "price": 5000.0}],
                ),
            ):
                with pytest.raises(SystemExit) as exc_info:
                    ftd_detector.main()
                assert exc_info.value.code == 1

    def test_ftd_detector_continues_on_quote_failure(self):
        """get_quote -> None => main() continues with warning (non-fatal)."""
        with (
            patch.dict(
                os.environ,
                {"FINANCIAL_DATASETS_API_KEY": "test_key"},  # pragma: allowlist secret
            ),
            patch("sys.argv", ["ftd_detector.py"]),
        ):
            import ftd_detector

            sp500_hist = {
                "historical": [
                    {
                        "date": f"2026-03-{20 - i:02d}",
                        "open": 5000.0,
                        "high": 5010.0,
                        "low": 4990.0,
                        "close": 5000.0 - i * 10,
                        "volume": 3_000_000_000,
                    }
                    for i in range(80)
                ]
            }
            qqq_hist = {
                "historical": [
                    {
                        "date": f"2026-03-{20 - i:02d}",
                        "open": 450.0,
                        "high": 455.0,
                        "low": 445.0,
                        "close": 450.0 - i,
                        "volume": 50_000_000,
                    }
                    for i in range(80)
                ]
            }

            def mock_hist(symbol, days=365):
                if symbol == "SP500":
                    return sp500_hist
                elif symbol == "QQQ":
                    return qqq_hist
                return None

            with (
                patch.object(DataProvider, "get_historical_prices", side_effect=mock_hist),
                patch.object(DataProvider, "get_quote", return_value=None),
                patch.object(ftd_detector, "generate_json_report"),
                patch.object(ftd_detector, "generate_markdown_report"),
            ):
                # Should NOT raise SystemExit — quote failure is non-fatal
                ftd_detector.main()
