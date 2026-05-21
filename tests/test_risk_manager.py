"""Tests for the risk management module."""

from __future__ import annotations

import time

import pytest

from gidfx_trader.config import RiskConfig
from gidfx_trader.risk_manager import RiskManager


@pytest.fixture
def risk() -> RiskManager:
    cfg = RiskConfig(
        risk_per_trade=1.0,
        max_open_trades=3,
        max_daily_loss=5.0,
        max_drawdown=10.0,
        sl_atr_multiplier=2.0,
        tp_atr_multiplier=3.0,
        trailing_stop_enabled=True,
        trailing_stop_atr_multiplier=1.5,
        sizing_method="fixed_risk",
        min_lot=0.01,
        loss_cooldown=2,  # Short cooldown for testing
    )
    rm = RiskManager(cfg)
    rm.initialize(10_000.0)
    return rm


class TestCanTrade:
    def test_can_trade_initially(self, risk: RiskManager) -> None:
        ok, reason = risk.can_trade()
        assert ok is True

    def test_max_open_trades(self, risk: RiskManager) -> None:
        for i in range(3):
            risk.register_open_trade(i, f"Symbol{i}", True)
        ok, reason = risk.can_trade()
        assert ok is False
        assert "Max open trades" in reason

    def test_loss_cooldown(self, risk: RiskManager) -> None:
        risk.record_loss()
        ok, reason = risk.can_trade()
        assert ok is False
        assert "cooldown" in reason.lower()

    def test_cooldown_expires(self, risk: RiskManager) -> None:
        risk.record_loss()
        time.sleep(2.1)
        ok, _ = risk.can_trade()
        assert ok is True


class TestDrawdown:
    def test_max_drawdown_shutdown(self, risk: RiskManager) -> None:
        risk.update_balance(8_900.0)  # 11% drawdown
        assert risk.state.is_shutdown is True
        ok, reason = risk.can_trade()
        assert ok is False
        assert "drawdown" in reason.lower()

    def test_no_shutdown_within_limit(self, risk: RiskManager) -> None:
        risk.update_balance(9_500.0)  # 5% drawdown
        assert risk.state.is_shutdown is False


class TestDailyLoss:
    def test_daily_loss_limit(self, risk: RiskManager) -> None:
        risk.update_daily_pnl(-510.0)  # 5.1% loss
        assert risk.state.is_shutdown is True

    def test_daily_reset(self, risk: RiskManager) -> None:
        risk.update_daily_pnl(-510.0)
        risk.reset_daily()
        assert risk.state.is_shutdown is False
        assert risk.state.daily_pnl == 0.0


class TestPositionSizing:
    def test_fixed_risk_sizing(self, risk: RiskManager) -> None:
        params = risk.calculate_trade_params(
            current_price=1000.0,
            atr=5.0,
            is_buy=True,
        )
        # Risk = 1% of 10000 = 100
        # SL distance = 5 * 2 = 10
        # Lot = 100 / 10 = 10
        assert params.lot_size == 10.0
        assert params.stop_loss == 990.0
        assert params.take_profit == 1015.0
        assert params.risk_reward_ratio == 1.5

    def test_buy_sl_below_price(self, risk: RiskManager) -> None:
        params = risk.calculate_trade_params(1000.0, 5.0, is_buy=True)
        assert params.stop_loss < 1000.0
        assert params.take_profit > 1000.0

    def test_sell_sl_above_price(self, risk: RiskManager) -> None:
        params = risk.calculate_trade_params(1000.0, 5.0, is_buy=False)
        assert params.stop_loss > 1000.0
        assert params.take_profit < 1000.0

    def test_min_lot_enforced(self, risk: RiskManager) -> None:
        # Very large ATR → tiny lot
        params = risk.calculate_trade_params(1000.0, 50000.0, is_buy=True)
        assert params.lot_size >= risk.cfg.min_lot


class TestTrailingStop:
    def test_trailing_stop_buy(self, risk: RiskManager) -> None:
        new_sl = risk.compute_trailing_stop(
            entry_price=1000.0,
            current_price=1050.0,
            atr=5.0,
            is_buy=True,
            current_sl=990.0,
        )
        assert new_sl is not None
        assert new_sl > 990.0
        assert new_sl < 1050.0

    def test_trailing_stop_no_adjust_below_entry(self, risk: RiskManager) -> None:
        new_sl = risk.compute_trailing_stop(
            entry_price=1000.0,
            current_price=999.0,
            atr=5.0,
            is_buy=True,
            current_sl=990.0,
        )
        assert new_sl is None

    def test_trailing_stop_sell(self, risk: RiskManager) -> None:
        new_sl = risk.compute_trailing_stop(
            entry_price=1000.0,
            current_price=950.0,
            atr=5.0,
            is_buy=False,
            current_sl=1010.0,
        )
        assert new_sl is not None
        assert new_sl < 1010.0
        assert new_sl > 950.0


class TestTradeTracking:
    def test_register_and_close(self, risk: RiskManager) -> None:
        risk.register_open_trade(100, "Boom 1000 Index", True)
        assert risk.state.open_trade_count == 1

        risk.register_closed_trade(100, pnl=50.0)
        assert risk.state.open_trade_count == 0
        assert risk.state.daily_pnl == 50.0

    def test_losing_trade_triggers_cooldown(self, risk: RiskManager) -> None:
        risk.register_closed_trade(100, pnl=-25.0)
        ok, reason = risk.can_trade()
        assert ok is False

    def test_get_status(self, risk: RiskManager) -> None:
        status = risk.get_status()
        assert status["balance"] == 10_000.0
        assert status["is_shutdown"] is False
        assert "drawdown_pct" in status
