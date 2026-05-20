"""Tests for the technical analysis module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gidfx_trader.config import TechnicalConfig
from gidfx_trader.technical_analysis import (
    TechnicalAnalyzer,
    compute_atr,
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
    compute_stochastic,
    ema,
    sma,
)


def _make_ohlcv(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data for testing."""
    rng = np.random.default_rng(seed)
    close = 1000 + np.cumsum(rng.normal(0, 1, n))
    high = close + rng.uniform(0.5, 2, n)
    low = close - rng.uniform(0.5, 2, n)
    open_ = close + rng.normal(0, 0.5, n)
    volume = rng.integers(100, 10000, n)
    return pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


class TestMovingAverages:
    def test_ema_length(self) -> None:
        s = pd.Series(range(50), dtype=float)
        result = ema(s, 10)
        assert len(result) == 50

    def test_sma_length(self) -> None:
        s = pd.Series(range(50), dtype=float)
        result = sma(s, 10)
        assert len(result) == 50
        assert pd.isna(result.iloc[0])
        assert pd.notna(result.iloc[9])

    def test_sma_accuracy(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = sma(s, 3)
        assert result.iloc[2] == pytest.approx(2.0)
        assert result.iloc[4] == pytest.approx(4.0)


class TestRSI:
    def test_rsi_range(self) -> None:
        df = _make_ohlcv()
        rsi = compute_rsi(df["close"], 14)
        valid = rsi.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_rsi_elevated_on_uptrend(self) -> None:
        rng = np.random.default_rng(99)
        prices = pd.Series(np.linspace(100, 300, 100) + rng.normal(0, 0.5, 100))
        rsi = compute_rsi(prices, 14)
        assert rsi.iloc[-1] > 50


class TestMACD:
    def test_macd_returns_three_series(self) -> None:
        df = _make_ohlcv()
        line, signal, hist = compute_macd(df["close"])
        assert len(line) == len(df)
        assert len(signal) == len(df)
        assert len(hist) == len(df)

    def test_histogram_is_difference(self) -> None:
        df = _make_ohlcv()
        line, signal, hist = compute_macd(df["close"])
        diff = line - signal
        np.testing.assert_array_almost_equal(hist.values, diff.values)


class TestBollingerBands:
    def test_upper_above_lower(self) -> None:
        df = _make_ohlcv()
        upper, middle, lower = compute_bollinger_bands(df["close"])
        valid_idx = upper.dropna().index
        assert (upper[valid_idx] >= lower[valid_idx]).all()

    def test_middle_is_sma(self) -> None:
        df = _make_ohlcv()
        _, middle, _ = compute_bollinger_bands(df["close"], period=20)
        expected = sma(df["close"], 20)
        pd.testing.assert_series_equal(middle, expected)


class TestATR:
    def test_atr_positive(self) -> None:
        df = _make_ohlcv()
        atr = compute_atr(df["high"], df["low"], df["close"])
        valid = atr.dropna()
        assert (valid > 0).all()


class TestStochastic:
    def test_stochastic_range(self) -> None:
        df = _make_ohlcv()
        k, d = compute_stochastic(df["high"], df["low"], df["close"])
        valid_k = k.dropna()
        assert (valid_k >= 0).all()
        assert (valid_k <= 100).all()


class TestTechnicalAnalyzer:
    def test_analyze_returns_all_keys(self) -> None:
        df = _make_ohlcv()
        cfg = TechnicalConfig()
        analyzer = TechnicalAnalyzer(cfg)
        result = analyzer.analyze(df)
        expected_keys = {
            "ema_fast", "ema_slow", "ema_trend",
            "rsi", "macd_line", "macd_signal", "macd_hist",
            "bb_upper", "bb_middle", "bb_lower",
            "atr", "stoch_k", "stoch_d", "adx",
        }
        assert set(result.keys()) == expected_keys

    def test_get_latest_signals_returns_floats(self) -> None:
        df = _make_ohlcv()
        cfg = TechnicalConfig()
        analyzer = TechnicalAnalyzer(cfg)
        latest = analyzer.get_latest_signals(df)
        for key, val in latest.items():
            assert isinstance(val, float), f"{key} is not float: {type(val)}"
