"""Technical analysis indicators for Boom & Crash synthetic assets.

Provides RSI, MACD, Bollinger Bands, EMA, ATR, Stochastic, and ADX
computed over pandas DataFrames of OHLCV data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gidfx_trader.config import TechnicalConfig


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=period).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    # When avg_loss is zero (pure uptrend), RSI = 100
    rs = avg_gain / avg_loss
    rsi = pd.Series(np.where(avg_loss == 0, 100.0, 100.0 - (100.0 / (1.0 + rs))), index=close.index)
    # Preserve NaN for warmup period
    rsi[avg_gain.isna()] = np.nan
    return rsi


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, and histogram."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal_period)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands: upper, middle (SMA), lower."""
    middle = sma(close, period)
    std = close.rolling(window=period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    return upper, middle, lower


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def compute_stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Stochastic Oscillator (%K and %D)."""
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()

    raw_k = 100.0 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    k = raw_k.rolling(window=smooth).mean()
    d = k.rolling(window=d_period).mean()
    return k, d


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average Directional Index (trend strength)."""
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    plus_dm = (high - prev_high).clip(lower=0)
    minus_dm = (prev_low - low).clip(lower=0)

    # Zero out +DM when -DM is larger and vice versa
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0)

    atr = compute_atr(high, low, close, period)

    smooth_plus_dm = plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    smooth_minus_dm = minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    plus_di = 100.0 * smooth_plus_dm / atr.replace(0, np.nan)
    minus_di = 100.0 * smooth_minus_dm / atr.replace(0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx


class TechnicalAnalyzer:
    """Runs all technical indicators on an OHLCV DataFrame.

    Expects a DataFrame with columns: open, high, low, close, volume (optional).
    """

    def __init__(self, cfg: TechnicalConfig) -> None:
        self.cfg = cfg

    def analyze(self, df: pd.DataFrame) -> dict[str, pd.Series | tuple]:
        """Compute all indicators and return them in a dictionary."""
        close = df["close"]
        high = df["high"]
        low = df["low"]

        ema_fast = ema(close, self.cfg.ema_fast)
        ema_slow = ema(close, self.cfg.ema_slow)
        ema_trend = ema(close, self.cfg.ema_trend)

        rsi = compute_rsi(close, self.cfg.rsi_period)
        macd_line, macd_signal, macd_hist = compute_macd(
            close, self.cfg.macd_fast, self.cfg.macd_slow, self.cfg.macd_signal
        )
        bb_upper, bb_middle, bb_lower = compute_bollinger_bands(
            close, self.cfg.bb_period, self.cfg.bb_std_dev
        )
        atr = compute_atr(high, low, close, self.cfg.atr_period)
        stoch_k, stoch_d = compute_stochastic(
            high, low, close, self.cfg.stoch_k, self.cfg.stoch_d, self.cfg.stoch_smooth
        )
        adx = compute_adx(high, low, close)

        return {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "ema_trend": ema_trend,
            "rsi": rsi,
            "macd_line": macd_line,
            "macd_signal": macd_signal,
            "macd_hist": macd_hist,
            "bb_upper": bb_upper,
            "bb_middle": bb_middle,
            "bb_lower": bb_lower,
            "atr": atr,
            "stoch_k": stoch_k,
            "stoch_d": stoch_d,
            "adx": adx,
        }

    def get_latest_signals(self, df: pd.DataFrame) -> dict[str, float]:
        """Return the latest value for each indicator."""
        indicators = self.analyze(df)
        latest: dict[str, float] = {}
        for name, series in indicators.items():
            if isinstance(series, pd.Series):
                val = series.iloc[-1]
                latest[name] = float(val) if pd.notna(val) else 0.0
        return latest
