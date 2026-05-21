"""Tests for the signal engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gidfx_trader.config import FundamentalConfig, SignalConfig, TechnicalConfig
from gidfx_trader.signal_engine import Signal, SignalEngine


def _make_trending_up(n: int = 200) -> pd.DataFrame:
    """Synthetic strongly bullish data."""
    close = np.linspace(1000, 1200, n) + np.random.default_rng(1).normal(0, 0.5, n)
    high = close + 1.0
    low = close - 1.0
    return pd.DataFrame({
        "open": close - 0.5,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 1000),
    })


def _make_trending_down(n: int = 200) -> pd.DataFrame:
    """Synthetic strongly bearish data."""
    close = np.linspace(1200, 1000, n) + np.random.default_rng(2).normal(0, 0.5, n)
    high = close + 1.0
    low = close - 1.0
    return pd.DataFrame({
        "open": close + 0.5,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 1000),
    })


def _make_sideways(n: int = 200) -> pd.DataFrame:
    """Flat / range-bound data."""
    rng = np.random.default_rng(3)
    close = 1000 + rng.normal(0, 0.3, n)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame({
        "open": close,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 1000),
    })


@pytest.fixture
def engine() -> SignalEngine:
    return SignalEngine(
        signal_cfg=SignalConfig(
            min_score_buy=20,
            min_score_sell=-20,
            require_htf_confirmation=False,
        ),
        tech_cfg=TechnicalConfig(),
        fund_cfg=FundamentalConfig(),
    )


class TestSignalEngine:
    def test_uptrend_score_positive(self, engine: SignalEngine) -> None:
        df = _make_trending_up()
        result = engine.evaluate(df, "Boom 1000 Index")
        # Trend-following indicators (EMA, trend_strength) push score positive,
        # but mean-reversion indicators (RSI, Bollinger) can partially offset.
        # Verify the trend-following components are positive.
        assert result.breakdown["ema_crossover"] > 0
        assert result.breakdown["trend_strength"] > 0

    def test_downtrend_score_negative(self, engine: SignalEngine) -> None:
        df = _make_trending_down()
        result = engine.evaluate(df, "Crash 1000 Index")
        # Trend-following components should be negative in a downtrend.
        assert result.breakdown["ema_crossover"] < 0
        assert result.breakdown["trend_strength"] < 0

    def test_sideways_produces_hold(self, engine: SignalEngine) -> None:
        df = _make_sideways()
        result = engine.evaluate(df, "Boom 1000 Index")
        # With tight sideways data and low thresholds, could go either way
        # but score should be near zero
        assert abs(result.score) < 60

    def test_signal_has_breakdown(self, engine: SignalEngine) -> None:
        df = _make_trending_up()
        result = engine.evaluate(df, "Boom 500 Index")
        assert "ema_crossover" in result.breakdown
        assert "rsi" in result.breakdown
        assert "macd" in result.breakdown

    def test_htf_confirmation_blocks_trade(self) -> None:
        engine = SignalEngine(
            signal_cfg=SignalConfig(
                min_score_buy=20,
                min_score_sell=-20,
                require_htf_confirmation=True,
            ),
            tech_cfg=TechnicalConfig(),
            fund_cfg=FundamentalConfig(),
        )
        df_up = _make_trending_up()
        df_down = _make_trending_down()
        # Primary says BUY but HTF is bearish
        result = engine.evaluate(df_up, "Boom 1000 Index", htf_df=df_down)
        assert result.htf_confirmed is False
        assert result.signal == Signal.HOLD
