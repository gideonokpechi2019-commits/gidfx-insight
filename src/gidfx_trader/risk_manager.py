"""Risk management module for GidFX Trader.

Handles:
- Dynamic position sizing (risk-based or fixed lot)
- Stop-loss and take-profit calculation using ATR
- Trailing stop management
- Maximum drawdown protection
- Daily loss limits
- Trade cooldown after losses
- Open trade count limits
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from gidfx_trader.config import RiskConfig

logger = logging.getLogger("gidfx_trader.risk")


@dataclass
class TradeParameters:
    lot_size: float
    stop_loss: float
    take_profit: float
    risk_amount: float
    risk_reward_ratio: float


@dataclass
class RiskState:
    """Mutable state tracked by the risk manager across the session."""

    starting_balance: float = 0.0
    current_balance: float = 0.0
    daily_pnl: float = 0.0
    peak_balance: float = 0.0
    open_trade_count: int = 0
    last_loss_time: float = 0.0
    open_positions: dict[str, dict] = field(default_factory=dict)
    is_shutdown: bool = False
    shutdown_reason: str = ""


class RiskManager:
    """Enforces risk rules and computes trade sizing."""

    def __init__(self, cfg: RiskConfig) -> None:
        self.cfg = cfg
        self.state = RiskState()

    def initialize(self, balance: float) -> None:
        """Set starting balance at bot startup."""
        self.state.starting_balance = balance
        self.state.current_balance = balance
        self.state.peak_balance = balance
        self.state.daily_pnl = 0.0
        self.state.is_shutdown = False
        self.state.shutdown_reason = ""
        logger.info("Risk manager initialized — balance: %.2f", balance)

    def update_balance(self, balance: float) -> None:
        """Update current balance and check drawdown limits."""
        self.state.current_balance = balance
        if balance > self.state.peak_balance:
            self.state.peak_balance = balance

        # Check max drawdown
        drawdown_pct = self._current_drawdown_pct()
        if drawdown_pct >= self.cfg.max_drawdown:
            self.state.is_shutdown = True
            self.state.shutdown_reason = (
                f"Max drawdown {drawdown_pct:.1f}% exceeded limit {self.cfg.max_drawdown}%"
            )
            logger.critical(self.state.shutdown_reason)

    def update_daily_pnl(self, pnl_change: float) -> None:
        """Track daily P&L and enforce daily loss limit."""
        self.state.daily_pnl += pnl_change

        daily_loss_pct = abs(self.state.daily_pnl) / self.state.starting_balance * 100
        if self.state.daily_pnl < 0 and daily_loss_pct >= self.cfg.max_daily_loss:
            self.state.is_shutdown = True
            self.state.shutdown_reason = (
                f"Daily loss {daily_loss_pct:.1f}% exceeded limit {self.cfg.max_daily_loss}%"
            )
            logger.critical(self.state.shutdown_reason)

    def reset_daily(self) -> None:
        """Reset daily P&L counters (call at the start of each trading day)."""
        self.state.daily_pnl = 0.0
        if self.state.is_shutdown and "Daily loss" in self.state.shutdown_reason:
            self.state.is_shutdown = False
            self.state.shutdown_reason = ""
            logger.info("Daily reset — trading resumed")

    def can_trade(self) -> tuple[bool, str]:
        """Check if a new trade is allowed under current risk rules."""
        if self.state.is_shutdown:
            return False, f"Shutdown: {self.state.shutdown_reason}"

        if self.state.open_trade_count >= self.cfg.max_open_trades:
            return False, f"Max open trades ({self.cfg.max_open_trades}) reached"

        # Cooldown after loss
        if self.state.last_loss_time > 0:
            elapsed = time.time() - self.state.last_loss_time
            if elapsed < self.cfg.loss_cooldown:
                remaining = int(self.cfg.loss_cooldown - elapsed)
                return False, f"Loss cooldown — {remaining}s remaining"

        return True, "OK"

    def record_loss(self) -> None:
        """Record a losing trade timestamp for cooldown tracking."""
        self.state.last_loss_time = time.time()

    def calculate_trade_params(
        self,
        current_price: float,
        atr: float,
        is_buy: bool,
        symbol_info: dict | None = None,
    ) -> TradeParameters:
        """Calculate lot size, SL, and TP for a trade.

        Args:
            current_price: Current market price.
            atr: Current ATR value.
            is_buy: True for BUY, False for SELL.
            symbol_info: Optional dict with 'trade_tick_size', 'trade_tick_value',
                         'volume_min', 'volume_max', 'volume_step'.
        """
        sl_distance = atr * self.cfg.sl_atr_multiplier
        tp_distance = atr * self.cfg.tp_atr_multiplier

        if is_buy:
            stop_loss = current_price - sl_distance
            take_profit = current_price + tp_distance
        else:
            stop_loss = current_price + sl_distance
            take_profit = current_price - tp_distance

        # Position sizing
        if self.cfg.sizing_method == "fixed_lot":
            lot_size = self.cfg.fixed_lot_size
            risk_amount = sl_distance * lot_size
        else:
            # Risk-based sizing
            risk_amount = self.state.current_balance * (self.cfg.risk_per_trade / 100.0)

            if symbol_info and symbol_info.get("trade_tick_size", 0) > 0:
                tick_size = symbol_info["trade_tick_size"]
                tick_value = symbol_info.get("trade_tick_value", tick_size)
                sl_ticks = sl_distance / tick_size
                if sl_ticks > 0:
                    lot_size = risk_amount / (sl_ticks * tick_value)
                else:
                    lot_size = self.cfg.min_lot
            else:
                if sl_distance > 0:
                    lot_size = risk_amount / sl_distance
                else:
                    lot_size = self.cfg.min_lot

        # Enforce lot constraints
        lot_size = max(lot_size, self.cfg.min_lot)
        if symbol_info:
            vol_max = symbol_info.get("volume_max", 100.0)
            vol_step = symbol_info.get("volume_step", 0.01)
            lot_size = min(lot_size, vol_max)
            if vol_step > 0:
                lot_size = round(lot_size / vol_step) * vol_step

        lot_size = round(lot_size, 2)

        rr_ratio = tp_distance / sl_distance if sl_distance > 0 else 0.0

        return TradeParameters(
            lot_size=lot_size,
            stop_loss=round(stop_loss, 5),
            take_profit=round(take_profit, 5),
            risk_amount=round(risk_amount, 2),
            risk_reward_ratio=round(rr_ratio, 2),
        )

    def compute_trailing_stop(
        self,
        entry_price: float,
        current_price: float,
        atr: float,
        is_buy: bool,
        current_sl: float,
    ) -> float | None:
        """Compute a new trailing stop level. Returns None if no adjustment needed."""
        if not self.cfg.trailing_stop_enabled:
            return None

        trail_distance = atr * self.cfg.trailing_stop_atr_multiplier

        if is_buy:
            new_sl = current_price - trail_distance
            if new_sl > current_sl and new_sl > entry_price:
                return round(new_sl, 5)
        else:
            new_sl = current_price + trail_distance
            if new_sl < current_sl and new_sl < entry_price:
                return round(new_sl, 5)

        return None

    def register_open_trade(self, ticket: int, symbol: str, is_buy: bool) -> None:
        """Track a newly opened position."""
        self.state.open_positions[str(ticket)] = {
            "symbol": symbol,
            "is_buy": is_buy,
            "opened_at": time.time(),
        }
        self.state.open_trade_count = len(self.state.open_positions)

    def register_closed_trade(self, ticket: int, pnl: float) -> None:
        """Track a closed position and update P&L."""
        key = str(ticket)
        if key in self.state.open_positions:
            del self.state.open_positions[key]
        self.state.open_trade_count = len(self.state.open_positions)

        self.update_daily_pnl(pnl)
        if pnl < 0:
            self.record_loss()

    def get_status(self) -> dict:
        """Return current risk state as a dictionary."""
        return {
            "balance": self.state.current_balance,
            "peak_balance": self.state.peak_balance,
            "drawdown_pct": round(self._current_drawdown_pct(), 2),
            "daily_pnl": round(self.state.daily_pnl, 2),
            "open_trades": self.state.open_trade_count,
            "is_shutdown": self.state.is_shutdown,
            "shutdown_reason": self.state.shutdown_reason,
        }

    def _current_drawdown_pct(self) -> float:
        if self.state.peak_balance == 0:
            return 0.0
        diff = self.state.peak_balance - self.state.current_balance
        return diff / self.state.peak_balance * 100
