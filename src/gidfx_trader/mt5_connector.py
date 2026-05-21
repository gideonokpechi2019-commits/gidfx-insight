"""MetaTrader 5 connector for GidFX Trader.

Handles MT5 initialization, data retrieval, and order execution.
Requires the MetaTrader5 Python package and a running MT5 terminal on Windows.

When running on a non-Windows platform or without MT5 installed, this module
exposes a stub interface so the rest of the codebase can be tested.
"""

from __future__ import annotations

import logging
from typing import Protocol

import pandas as pd

from gidfx_trader.config import MT5Config

logger = logging.getLogger("gidfx_trader.mt5")

# Map integer timeframe codes to MT5 constants (set after import)
_TF_MAP: dict[int, int] = {}

# Try importing MetaTrader5; fall back to a stub on unsupported platforms.
try:
    import MetaTrader5 as mt5  # type: ignore[import-untyped]

    MT5_AVAILABLE = True
    _TF_MAP = {
        1: mt5.TIMEFRAME_M1,
        5: mt5.TIMEFRAME_M5,
        15: mt5.TIMEFRAME_M15,
        30: mt5.TIMEFRAME_M30,
        60: mt5.TIMEFRAME_H1,
        240: mt5.TIMEFRAME_H4,
        1440: mt5.TIMEFRAME_D1,
    }
except ImportError:
    mt5 = None  # type: ignore[assignment]
    MT5_AVAILABLE = False
    logger.warning("MetaTrader5 package not available — running in stub mode")


class MT5ConnectionError(Exception):
    """Raised when MT5 connection fails."""


class OrderExecutor(Protocol):
    """Protocol for executing orders (real or paper)."""

    def connect(self) -> bool: ...
    def disconnect(self) -> None: ...
    def get_balance(self) -> float: ...
    def get_ohlcv(self, symbol: str, timeframe: int, bars: int) -> pd.DataFrame: ...
    def get_symbol_info(self, symbol: str) -> dict | None: ...
    def open_order(
        self,
        symbol: str,
        is_buy: bool,
        lot: float,
        sl: float,
        tp: float,
        comment: str,
    ) -> int | None: ...
    def modify_sl(self, ticket: int, symbol: str, new_sl: float) -> bool: ...
    def close_order(self, ticket: int, symbol: str, lot: float) -> bool: ...
    def get_open_positions(self) -> list[dict]: ...


class MT5Connector:
    """Real MetaTrader 5 connector."""

    def __init__(self, cfg: MT5Config) -> None:
        self.cfg = cfg

    def connect(self) -> bool:
        if not MT5_AVAILABLE:
            raise MT5ConnectionError("MetaTrader5 package not installed")

        kwargs: dict = {}
        if self.cfg.terminal_path:
            kwargs["path"] = self.cfg.terminal_path
        if self.cfg.login:
            kwargs["login"] = self.cfg.login
        if self.cfg.password:
            kwargs["password"] = self.cfg.password
        if self.cfg.server:
            kwargs["server"] = self.cfg.server

        if not mt5.initialize(**kwargs):
            error = mt5.last_error()
            raise MT5ConnectionError(f"MT5 init failed: {error}")

        info = mt5.account_info()
        if info is None:
            raise MT5ConnectionError("Cannot retrieve account info")

        logger.info(
            "Connected to MT5 — Account: %s, Server: %s, Balance: %.2f",
            info.login,
            info.server,
            info.balance,
        )
        return True

    def disconnect(self) -> None:
        if MT5_AVAILABLE:
            mt5.shutdown()
            logger.info("MT5 disconnected")

    def get_balance(self) -> float:
        info = mt5.account_info()
        if info is None:
            raise MT5ConnectionError("Cannot retrieve account info")
        return float(info.balance)

    def get_ohlcv(self, symbol: str, timeframe: int, bars: int = 500) -> pd.DataFrame:
        tf = _TF_MAP.get(timeframe, timeframe)
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)
        if rates is None or len(rates) == 0:
            raise ValueError(f"No data returned for {symbol} TF={timeframe}")

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.rename(
            columns={
                "time": "datetime",
                "tick_volume": "volume",
            },
            inplace=True,
        )
        return df[["datetime", "open", "high", "low", "close", "volume"]]

    def get_symbol_info(self, symbol: str) -> dict | None:
        info = mt5.symbol_info(symbol)
        if info is None:
            return None
        return {
            "trade_tick_size": info.trade_tick_size,
            "trade_tick_value": info.trade_tick_value,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
            "point": info.point,
            "digits": info.digits,
            "spread": info.spread,
        }

    def open_order(
        self,
        symbol: str,
        is_buy: bool,
        lot: float,
        sl: float,
        tp: float,
        comment: str = "GidFX",
    ) -> int | None:
        order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.error("Cannot get tick for %s", symbol)
            return None

        price = tick.ask if is_buy else tick.bid

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 20,
            "magic": 202500,
            "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            err = result.comment if result else "Unknown"
            logger.error("Order failed for %s: %s", symbol, err)
            return None

        logger.info(
            "Order opened — ticket=%d, %s %s %.2f lots @ %.5f",
            result.order,
            "BUY" if is_buy else "SELL",
            symbol,
            lot,
            price,
        )
        return int(result.order)

    def modify_sl(self, ticket: int, symbol: str, new_sl: float) -> bool:
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": symbol,
            "sl": new_sl,
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            comment = result.comment if result else ""
            logger.error("SL modify failed for ticket %d: %s", ticket, comment)
            return False
        logger.info("Trailing SL updated — ticket=%d, new_sl=%.5f", ticket, new_sl)
        return True

    def close_order(self, ticket: int, symbol: str, lot: float) -> bool:
        position = mt5.positions_get(ticket=ticket)
        if not position:
            logger.warning("Position %d not found", ticket)
            return False

        pos = position[0]
        close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return False

        price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lot,
            "type": close_type,
            "position": ticket,
            "price": price,
            "deviation": 20,
            "magic": 202500,
            "comment": "GidFX Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error("Close failed for ticket %d: %s", ticket, getattr(result, "comment", ""))
            return False

        logger.info("Position closed — ticket=%d", ticket)
        return True

    def get_open_positions(self) -> list[dict]:
        positions = mt5.positions_get()
        if positions is None:
            return []
        result = []
        for p in positions:
            result.append({
                "ticket": p.ticket,
                "symbol": p.symbol,
                "type": "BUY" if p.type == mt5.ORDER_TYPE_BUY else "SELL",
                "volume": p.volume,
                "price_open": p.price_open,
                "sl": p.sl,
                "tp": p.tp,
                "profit": p.profit,
                "comment": p.comment,
            })
        return result


class PaperConnector:
    """Paper-trading connector for testing without a live MT5 terminal."""

    def __init__(self, initial_balance: float = 10_000.0) -> None:
        self._balance = initial_balance
        self._next_ticket = 1000
        self._positions: dict[int, dict] = {}

    def connect(self) -> bool:
        logger.info("Paper connector initialised — balance: %.2f", self._balance)
        return True

    def disconnect(self) -> None:
        logger.info("Paper connector disconnected")

    def get_balance(self) -> float:
        return self._balance

    def get_ohlcv(self, symbol: str, timeframe: int, bars: int = 500) -> pd.DataFrame:
        raise NotImplementedError(
            "PaperConnector does not provide market data. "
            "Supply OHLCV data from a CSV or external API."
        )

    def get_symbol_info(self, symbol: str) -> dict | None:
        return {
            "trade_tick_size": 0.01,
            "trade_tick_value": 0.01,
            "volume_min": 0.20,
            "volume_max": 100.0,
            "volume_step": 0.01,
            "point": 0.01,
            "digits": 2,
            "spread": 5,
        }

    def open_order(
        self,
        symbol: str,
        is_buy: bool,
        lot: float,
        sl: float,
        tp: float,
        comment: str = "GidFX Paper",
    ) -> int | None:
        ticket = self._next_ticket
        self._next_ticket += 1
        self._positions[ticket] = {
            "symbol": symbol,
            "is_buy": is_buy,
            "lot": lot,
            "sl": sl,
            "tp": tp,
            "comment": comment,
        }
        logger.info(
            "[PAPER] Order opened — ticket=%d, %s %s %.2f lots",
            ticket,
            "BUY" if is_buy else "SELL",
            symbol,
            lot,
        )
        return ticket

    def modify_sl(self, ticket: int, symbol: str, new_sl: float) -> bool:
        if ticket in self._positions:
            self._positions[ticket]["sl"] = new_sl
            logger.info("[PAPER] SL modified — ticket=%d, new_sl=%.5f", ticket, new_sl)
            return True
        return False

    def close_order(self, ticket: int, symbol: str, lot: float) -> bool:
        if ticket in self._positions:
            del self._positions[ticket]
            logger.info("[PAPER] Position closed — ticket=%d", ticket)
            return True
        return False

    def get_open_positions(self) -> list[dict]:
        result = []
        for ticket, pos in self._positions.items():
            result.append({
                "ticket": ticket,
                "symbol": pos["symbol"],
                "type": "BUY" if pos["is_buy"] else "SELL",
                "volume": pos["lot"],
                "sl": pos["sl"],
                "tp": pos["tp"],
                "profit": 0.0,
                "comment": pos["comment"],
            })
        return result
