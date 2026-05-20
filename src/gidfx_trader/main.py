"""Main trading bot orchestrator for GidFX Trader.

Ties together the signal engine, risk manager, and MT5 connector
into a continuous polling loop that analyses the market and executes trades.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from gidfx_trader.config import Settings, load_settings
from gidfx_trader.mt5_connector import MT5_AVAILABLE, MT5Connector, PaperConnector
from gidfx_trader.risk_manager import RiskManager
from gidfx_trader.signal_engine import Signal, SignalEngine

logger = logging.getLogger("gidfx_trader")


def _setup_logging(settings: Settings) -> None:
    """Configure logging to file and console."""
    log_dir = Path(settings.bot.log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(settings.bot.log_file),
    ]

    logging.basicConfig(
        level=getattr(logging, settings.bot.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def _is_trading_hours(settings: Settings) -> bool:
    """Check if current UTC hour falls within configured trading hours."""
    if not settings.bot.trading_hours.enabled:
        return True  # No restriction
    now_hour = datetime.now(timezone.utc).hour
    start = settings.bot.trading_hours.start_hour
    end = settings.bot.trading_hours.end_hour
    if start <= end:
        return start <= now_hour < end
    # Wraps past midnight
    return now_hour >= start or now_hour < end


def _print_banner(settings: Settings) -> None:
    print(
        r"""
   _____ _     _ ______ __   __  _______            _
  / ____(_)   | |  ____|\ \ / / |__   __|          | |
 | |  __ _  __| | |__    \ V /     | |_ __ __ _  __| | ___ _ __
 | | |_ | |/ _` |  __|    > <      | | '__/ _` |/ _` |/ _ \ '__|
 | |__| | | (_| | |      / . \     | | | | (_| | (_| |  __/ |
  \_____|_|\__,_|_|     /_/ \_\    |_|_|  \__,_|\__,_|\___|_|

  MT5 Trading Tool for Boom & Crash Synthetic Assets
  ===================================================
"""
    )
    print(f"  Symbols : {', '.join(settings.symbols)}")
    htf_h = settings.higher_timeframe // 60
    print(f"  Timeframe : M{settings.primary_timeframe} (confirm on H{htf_h})")
    print(f"  Risk/trade: {settings.risk.risk_per_trade}%")
    print(f"  Max DD    : {settings.risk.max_drawdown}%")
    print(f"  Mode      : {'Live (MT5)' if MT5_AVAILABLE else 'Paper Trading'}")
    print()


def run_bot(settings: Settings) -> None:
    """Main bot loop."""
    _print_banner(settings)

    # Initialise connector
    if MT5_AVAILABLE and settings.mt5.login:
        connector = MT5Connector(settings.mt5)
    else:
        logger.info("Using paper-trading connector (MT5 not available or not configured)")
        connector = PaperConnector()  # type: ignore[assignment]

    connector.connect()

    # Initialise subsystems
    risk = RiskManager(settings.risk)
    risk.initialize(connector.get_balance())

    engine = SignalEngine(settings.signals, settings.technical, settings.fundamental)

    logger.info("Bot started — entering main loop")

    try:
        _main_loop(settings, connector, risk, engine)
    except KeyboardInterrupt:
        logger.info("Shutdown requested by user")
    finally:
        connector.disconnect()
        logger.info("Bot stopped")


def _main_loop(
    settings: Settings,
    connector: MT5Connector | PaperConnector,
    risk: RiskManager,
    engine: SignalEngine,
) -> None:
    """Core polling loop."""
    last_day = -1

    while True:
        now = datetime.now(timezone.utc)

        # Daily reset
        if now.day != last_day:
            risk.reset_daily()
            last_day = now.day
            logger.info("=== New trading day: %s ===", now.strftime("%Y-%m-%d"))

        # Update balance & check risk limits
        balance = connector.get_balance()
        risk.update_balance(balance)

        can_trade, reason = risk.can_trade()
        if not can_trade:
            logger.info("Cannot trade: %s", reason)
            time.sleep(settings.bot.poll_interval)
            continue

        if not _is_trading_hours(settings):
            time.sleep(settings.bot.poll_interval)
            continue

        # Manage trailing stops on open positions
        _manage_trailing_stops(settings, connector, risk)

        # Scan each symbol for signals
        for symbol in settings.symbols:
            can_trade, reason = risk.can_trade()
            if not can_trade:
                break

            try:
                _process_symbol(settings, connector, risk, engine, symbol)
            except Exception:
                logger.exception("Error processing %s", symbol)

        time.sleep(settings.bot.poll_interval)


def _process_symbol(
    settings: Settings,
    connector: MT5Connector | PaperConnector,
    risk: RiskManager,
    engine: SignalEngine,
    symbol: str,
) -> None:
    """Analyse one symbol and potentially open a trade."""
    # Skip if we already have a position in this symbol
    open_positions = connector.get_open_positions()
    if any(p["symbol"] == symbol for p in open_positions):
        return

    # Fetch OHLCV data
    df = connector.get_ohlcv(symbol, settings.primary_timeframe, bars=500)

    # Higher timeframe for confirmation
    htf_df = None
    try:
        htf_df = connector.get_ohlcv(symbol, settings.higher_timeframe, bars=200)
    except Exception:
        logger.debug("HTF data unavailable for %s", symbol)

    # Generate signal
    trade_signal = engine.evaluate(df, symbol, htf_df)

    if trade_signal.signal == Signal.HOLD:
        logger.debug("[%s] %s", symbol, trade_signal.reason)
        return

    # Get ATR for SL/TP calculation
    from gidfx_trader.technical_analysis import compute_atr

    atr_series = compute_atr(df["high"], df["low"], df["close"], settings.technical.atr_period)
    current_atr = float(atr_series.iloc[-1])
    current_price = float(df["close"].iloc[-1])

    is_buy = trade_signal.signal == Signal.BUY

    # Calculate trade parameters
    symbol_info = connector.get_symbol_info(symbol)
    params = risk.calculate_trade_params(current_price, current_atr, is_buy, symbol_info)

    # Log signal details
    logger.info(
        "[%s] Signal: %s | Score: %.1f | Lot: %.2f | SL: %.5f | TP: %.5f | RR: %.2f",
        symbol,
        trade_signal.signal.value,
        trade_signal.score,
        params.lot_size,
        params.stop_loss,
        params.take_profit,
        params.risk_reward_ratio,
    )
    for ind, score in trade_signal.breakdown.items():
        logger.debug("  %s: %.2f", ind, score)

    # Execute trade
    ticket = connector.open_order(
        symbol=symbol,
        is_buy=is_buy,
        lot=params.lot_size,
        sl=params.stop_loss,
        tp=params.take_profit,
        comment=f"GidFX {trade_signal.signal.value}",
    )

    if ticket is not None:
        risk.register_open_trade(ticket, symbol, is_buy)
        logger.info("[%s] Trade executed — ticket=%d", symbol, ticket)
    else:
        logger.warning("[%s] Trade execution failed", symbol)


def _manage_trailing_stops(
    settings: Settings,
    connector: MT5Connector | PaperConnector,
    risk: RiskManager,
) -> None:
    """Update trailing stops on open positions."""
    if not settings.risk.trailing_stop_enabled:
        return

    positions = connector.get_open_positions()
    for pos in positions:
        if "GidFX" not in pos.get("comment", ""):
            continue

        symbol = pos["symbol"]
        ticket = pos["ticket"]
        is_buy = pos["type"] == "BUY"
        current_sl = pos["sl"]

        try:
            df = connector.get_ohlcv(symbol, settings.primary_timeframe, bars=50)
        except Exception:
            continue

        from gidfx_trader.technical_analysis import compute_atr

        atr = float(
            compute_atr(
                df["high"], df["low"], df["close"], settings.technical.atr_period
            ).iloc[-1]
        )
        current_price = float(df["close"].iloc[-1])

        new_sl = risk.compute_trailing_stop(
            entry_price=pos["price_open"],
            current_price=current_price,
            atr=atr,
            is_buy=is_buy,
            current_sl=current_sl,
        )

        if new_sl is not None:
            connector.modify_sl(ticket, symbol, new_sl)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="GidFX Trader — MT5 Boom & Crash Bot")
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="Path to settings YAML file (default: config/settings.yaml)",
    )
    args = parser.parse_args()

    settings = load_settings(args.config)
    _setup_logging(settings)
    run_bot(settings)


if __name__ == "__main__":
    main()
