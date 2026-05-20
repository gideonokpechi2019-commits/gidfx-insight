"""Fundamental / statistical analysis for Boom & Crash synthetic assets.

Boom indices spike UP; Crash indices spike DOWN.  This module detects
spike patterns, measures volatility regimes, and evaluates trend strength
to produce directional bias scores.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd

from gidfx_trader.config import FundamentalConfig


class VolatilityRegime(Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class AssetType(Enum):
    BOOM = "boom"
    CRASH = "crash"
    UNKNOWN = "unknown"


def detect_asset_type(symbol: str) -> AssetType:
    """Classify a symbol as Boom, Crash, or Unknown."""
    name = symbol.lower()
    if "boom" in name:
        return AssetType.BOOM
    if "crash" in name:
        return AssetType.CRASH
    return AssetType.UNKNOWN


def compute_returns(close: pd.Series) -> pd.Series:
    """Percentage returns."""
    return close.pct_change()


def compute_volatility(close: pd.Series, window: int = 50) -> pd.Series:
    """Rolling standard deviation of returns (annualized)."""
    returns = compute_returns(close)
    return returns.rolling(window=window).std() * np.sqrt(252)


def classify_volatility(
    close: pd.Series, window: int = 50
) -> tuple[pd.Series, VolatilityRegime]:
    """Classify current volatility as low / normal / high."""
    vol = compute_volatility(close, window)
    current_vol = vol.iloc[-1]

    vol_mean = vol.mean()
    vol_std = vol.std()

    if pd.isna(current_vol) or pd.isna(vol_mean) or pd.isna(vol_std) or vol_std == 0:
        return vol, VolatilityRegime.NORMAL

    z_score = (current_vol - vol_mean) / vol_std

    if z_score > 1.0:
        regime = VolatilityRegime.HIGH
    elif z_score < -1.0:
        regime = VolatilityRegime.LOW
    else:
        regime = VolatilityRegime.NORMAL

    return vol, regime


def detect_spikes(
    close: pd.Series,
    lookback: int = 100,
    threshold: float = 3.0,
) -> dict[str, float | int]:
    """Detect spike candles in recent history.

    Returns counts of up-spikes, down-spikes, and spike frequency score.
    """
    returns = compute_returns(close).tail(lookback)
    mean_ret = returns.mean()
    std_ret = returns.std()

    if pd.isna(std_ret) or std_ret == 0:
        return {"up_spikes": 0, "down_spikes": 0, "spike_score": 0.0}

    z_scores = (returns - mean_ret) / std_ret

    up_spikes = int((z_scores > threshold).sum())
    down_spikes = int((z_scores < -threshold).sum())

    total = len(returns)
    spike_freq = (up_spikes + down_spikes) / total if total > 0 else 0.0

    return {
        "up_spikes": up_spikes,
        "down_spikes": down_spikes,
        "spike_score": spike_freq,
    }


def compute_trend_bias(close: pd.Series, window: int = 50) -> float:
    """Compute linear regression slope as a normalised trend score in [-1, 1]."""
    data = close.tail(window).dropna()
    if len(data) < 10:
        return 0.0

    x = np.arange(len(data), dtype=float)
    y = data.values.astype(float)

    # Normalise price to [0, 1] range
    y_range = y.max() - y.min()
    if y_range == 0:
        return 0.0
    y_norm = (y - y.min()) / y_range

    slope = np.polyfit(x, y_norm, 1)[0]
    # Clamp to [-1, 1]
    return float(np.clip(slope * len(data), -1.0, 1.0))


class FundamentalAnalyzer:
    """Statistical / fundamental analysis engine for synthetic indices."""

    def __init__(self, cfg: FundamentalConfig) -> None:
        self.cfg = cfg

    def analyze(self, df: pd.DataFrame, symbol: str) -> dict:
        """Run all fundamental analysis and return a result dictionary."""
        close = df["close"]
        asset_type = detect_asset_type(symbol)

        vol_series, vol_regime = classify_volatility(close, self.cfg.volatility_window)

        spike_info = detect_spikes(close, self.cfg.spike_lookback, self.cfg.spike_threshold)

        trend_bias = compute_trend_bias(close, self.cfg.volatility_window)

        # Spike-based directional bias
        # Boom assets spike UP → after a cluster of up-spikes, expect continuation
        # Crash assets spike DOWN → after down-spikes, expect continuation
        spike_direction = 0.0
        if asset_type == AssetType.BOOM:
            # More up-spikes = bullish continuation for Boom
            spike_direction = (spike_info["up_spikes"] - spike_info["down_spikes"]) * 10.0
        elif asset_type == AssetType.CRASH:
            # More down-spikes = bearish continuation for Crash
            spike_direction = (spike_info["down_spikes"] - spike_info["up_spikes"]) * -10.0

        spike_direction = float(np.clip(spike_direction, -100.0, 100.0))

        return {
            "asset_type": asset_type,
            "volatility_regime": vol_regime,
            "volatility_current": (
                float(vol_series.iloc[-1]) if pd.notna(vol_series.iloc[-1]) else 0.0
            ),
            "spike_info": spike_info,
            "spike_direction": spike_direction,
            "trend_bias": trend_bias,
        }
