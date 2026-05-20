"""Signal engine that combines technical and fundamental analysis into BUY/SELL decisions.

Each indicator produces a normalised score in [-100, +100]:
  - Positive = bullish (favour BUY)
  - Negative = bearish (favour SELL)

Scores are weighted and summed to produce a composite signal score.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from gidfx_trader.config import FundamentalConfig, SignalConfig, TechnicalConfig
from gidfx_trader.fundamental_analysis import FundamentalAnalyzer
from gidfx_trader.technical_analysis import TechnicalAnalyzer


class Signal(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class TradeSignal:
    signal: Signal
    score: float
    symbol: str
    breakdown: dict[str, float]
    htf_confirmed: bool
    reason: str


def _score_ema_crossover(latest: dict[str, float]) -> float:
    """Score based on EMA fast/slow crossover and trend position."""
    fast = latest.get("ema_fast", 0)
    slow = latest.get("ema_slow", 0)
    trend = latest.get("ema_trend", 0)

    if fast == 0 or slow == 0:
        return 0.0

    cross_pct = (fast - slow) / slow * 100
    score = np.clip(cross_pct * 20, -100, 100)

    # Bonus if price is above the long-term trend EMA
    if trend > 0:
        if fast > trend:
            score = min(score + 20, 100)
        else:
            score = max(score - 20, -100)

    return float(score)


def _score_rsi(latest: dict[str, float], cfg: TechnicalConfig) -> float:
    """Score based on RSI — oversold is bullish, overbought is bearish."""
    rsi = latest.get("rsi", 50.0)

    if rsi <= cfg.rsi_oversold:
        return 80.0  # Strong buy
    if rsi >= cfg.rsi_overbought:
        return -80.0  # Strong sell
    # Linear interpolation between zones
    mid = (cfg.rsi_overbought + cfg.rsi_oversold) / 2
    return float(np.clip((mid - rsi) / (mid - cfg.rsi_oversold) * 50, -60, 60))


def _score_macd(latest: dict[str, float]) -> float:
    """Score based on MACD histogram direction and magnitude."""
    hist = latest.get("macd_hist", 0)
    macd_line = latest.get("macd_line", 0)

    if hist == 0:
        return 0.0

    # Histogram sign indicates momentum direction
    direction = 1.0 if hist > 0 else -1.0
    magnitude = min(abs(hist) * 500, 80.0)  # Scale up for small values

    # Bonus if MACD line confirms
    if (macd_line > 0 and hist > 0) or (macd_line < 0 and hist < 0):
        magnitude = min(magnitude + 15, 100.0)

    return float(direction * magnitude)


def _score_bollinger(latest: dict[str, float], close: float) -> float:
    """Score based on Bollinger Band position — mean-reversion bias."""
    upper = latest.get("bb_upper", 0)
    lower = latest.get("bb_lower", 0)
    middle = latest.get("bb_middle", 0)

    if upper == lower or upper == 0:
        return 0.0

    # Position within bands: -1 (at lower) to +1 (at upper)
    position = (close - middle) / ((upper - lower) / 2)

    # Mean-reversion: price at upper band → sell, at lower → buy
    return float(np.clip(-position * 60, -100, 100))


def _score_stochastic(latest: dict[str, float], cfg: TechnicalConfig) -> float:
    """Score based on Stochastic K/D crossover and zones."""
    k = latest.get("stoch_k", 50.0)
    d = latest.get("stoch_d", 50.0)

    if k <= cfg.stoch_oversold and k > d:
        return 70.0  # Oversold with bullish cross
    if k >= cfg.stoch_overbought and k < d:
        return -70.0  # Overbought with bearish cross

    # Moderate signal from zone position
    mid = 50.0
    return float(np.clip((mid - k) / mid * 40, -60, 60))


class SignalEngine:
    """Combines all analysis into a single trade decision."""

    def __init__(
        self,
        signal_cfg: SignalConfig,
        tech_cfg: TechnicalConfig,
        fund_cfg: FundamentalConfig,
    ) -> None:
        self.cfg = signal_cfg
        self.tech = TechnicalAnalyzer(tech_cfg)
        self.fund = FundamentalAnalyzer(fund_cfg)
        self.tech_cfg = tech_cfg

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        htf_df: pd.DataFrame | None = None,
    ) -> TradeSignal:
        """Produce a TradeSignal for the given OHLCV data and symbol."""
        latest = self.tech.get_latest_signals(df)
        fund_result = self.fund.analyze(df, symbol)

        close = float(df["close"].iloc[-1])
        w = self.cfg.weights

        breakdown: dict[str, float] = {
            "ema_crossover": _score_ema_crossover(latest) * w.ema_crossover,
            "rsi": _score_rsi(latest, self.tech_cfg) * w.rsi,
            "macd": _score_macd(latest) * w.macd,
            "bollinger": _score_bollinger(latest, close) * w.bollinger,
            "stochastic": _score_stochastic(latest, self.tech_cfg) * w.stochastic,
            "spike_pattern": fund_result["spike_direction"] * w.spike_pattern,
            "trend_strength": fund_result["trend_bias"] * 100 * w.trend_strength,
        }

        composite = sum(breakdown.values())

        # Higher-timeframe confirmation
        htf_confirmed = True
        if self.cfg.require_htf_confirmation and htf_df is not None and len(htf_df) > 0:
            htf_latest = self.tech.get_latest_signals(htf_df)
            htf_trend = _score_ema_crossover(htf_latest)
            # Require HTF trend to agree with signal direction
            if (composite > 0 and htf_trend < -20) or (composite < 0 and htf_trend > 20):
                htf_confirmed = False

        # Decision
        if composite >= self.cfg.min_score_buy and htf_confirmed:
            signal = Signal.BUY
            reason = f"Bullish composite score {composite:.1f} (threshold {self.cfg.min_score_buy})"
        elif composite <= self.cfg.min_score_sell and htf_confirmed:
            signal = Signal.SELL
            thr = self.cfg.min_score_sell
            reason = f"Bearish composite score {composite:.1f} (threshold {thr})"
        elif not htf_confirmed:
            signal = Signal.HOLD
            reason = f"Score {composite:.1f} but HTF trend disagrees — holding"
        else:
            signal = Signal.HOLD
            reason = f"Composite score {composite:.1f} — no clear edge"

        return TradeSignal(
            signal=signal,
            score=composite,
            symbol=symbol,
            breakdown=breakdown,
            htf_confirmed=htf_confirmed,
            reason=reason,
        )
