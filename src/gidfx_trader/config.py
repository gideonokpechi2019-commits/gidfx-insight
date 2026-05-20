"""Configuration loader for GidFX Trader."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class MT5Config:
    terminal_path: str = ""
    login: int = 0
    password: str = ""
    server: str = ""


@dataclass
class TechnicalConfig:
    ema_fast: int = 9
    ema_slow: int = 21
    ema_trend: int = 50
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std_dev: float = 2.0
    atr_period: int = 14
    stoch_k: int = 14
    stoch_d: int = 3
    stoch_smooth: int = 3
    stoch_overbought: float = 80.0
    stoch_oversold: float = 20.0


@dataclass
class FundamentalConfig:
    spike_lookback: int = 100
    spike_threshold: float = 3.0
    volatility_window: int = 50
    adx_period: int = 14
    adx_strong_trend: float = 25.0


@dataclass
class SignalWeights:
    ema_crossover: float = 0.20
    rsi: float = 0.15
    macd: float = 0.20
    bollinger: float = 0.10
    stochastic: float = 0.10
    spike_pattern: float = 0.10
    trend_strength: float = 0.15


@dataclass
class SignalConfig:
    min_score_buy: float = 40.0
    min_score_sell: float = -40.0
    weights: SignalWeights = field(default_factory=SignalWeights)
    require_htf_confirmation: bool = True


@dataclass
class RiskConfig:
    risk_per_trade: float = 1.0
    max_open_trades: int = 3
    max_daily_loss: float = 5.0
    max_drawdown: float = 10.0
    sl_atr_multiplier: float = 2.0
    tp_atr_multiplier: float = 3.0
    trailing_stop_enabled: bool = True
    trailing_stop_atr_multiplier: float = 1.5
    sizing_method: str = "fixed_risk"
    fixed_lot_size: float = 0.01
    min_lot: float = 0.01
    loss_cooldown: int = 300


@dataclass
class TradingHours:
    enabled: bool = False
    start_hour: int = 0
    end_hour: int = 24


@dataclass
class BotConfig:
    poll_interval: int = 10
    trading_hours: TradingHours = field(default_factory=TradingHours)
    log_level: str = "INFO"
    log_file: str = "logs/gidfx_trader.log"


@dataclass
class Settings:
    mt5: MT5Config = field(default_factory=MT5Config)
    symbols: list[str] = field(
        default_factory=lambda: [
            "Boom 1000 Index",
            "Boom 500 Index",
            "Crash 1000 Index",
            "Crash 500 Index",
        ]
    )
    primary_timeframe: int = 5
    higher_timeframe: int = 60
    technical: TechnicalConfig = field(default_factory=TechnicalConfig)
    fundamental: FundamentalConfig = field(default_factory=FundamentalConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    bot: BotConfig = field(default_factory=BotConfig)


def _apply_dict(obj: object, data: dict) -> None:
    """Recursively apply dictionary values to a dataclass instance."""
    for key, value in data.items():
        if not hasattr(obj, key):
            continue
        current = getattr(obj, key)
        if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
            _apply_dict(current, value)
        else:
            setattr(obj, key, value)


def load_settings(config_path: str | None = None) -> Settings:
    """Load settings from YAML file, falling back to defaults."""
    settings = Settings()

    if config_path is None:
        config_path = os.environ.get("GIDFX_CONFIG", "config/settings.yaml")

    path = Path(config_path)
    if path.exists():
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        _apply_dict(settings, data)

    return settings
