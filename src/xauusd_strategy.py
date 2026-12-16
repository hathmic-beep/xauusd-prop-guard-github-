from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    initial_equity: float = 10000.0
    risk_percent: float = 1.0
    max_daily_loss_percent: float = 3.5
    fast_ema_period: int = 21
    slow_ema_period: int = 55
    breakout_bars: int = 12
    rsi_period: int = 14
    atr_period: int = 14
    atr_sl_mult: float = 1.8
    atr_tp_mult: float = 3.6
    atr_trail_mult: float = 1.5
    enable_breakeven: bool = True
    start_hour_utc: int = 7
    end_hour_utc: int = 20
    pip_size: float = 0.01          # Standard XAUUSD 0.01 price step
    contract_multiplier: float = 1.0  # Scale units/lot multiplier for backtest PnL


@dataclass
class OpenTrade:
    side: str  # "BUY" or "SELL"
    entry_time: pd.Timestamp
    entry_price: float
    units: float
    stop_loss: float
    take_profit: float
    initial_risk_dist: float
    be_moved: bool = False


@dataclass
class BacktestState:
    cash: float
    current_day: Optional[pd.Timestamp] = None
    day_start_equity: float = 0.0
    daily_halted: bool = False
    trade: Optional[OpenTrade] = None
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)


def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    out = df.copy()
    out["fast_ema"] = out["close"].ewm(span=cfg.fast_ema_period, adjust=False).mean()
    out["slow_ema"] = out["close"].ewm(span=cfg.slow_ema_period, adjust=False).mean()

    delta = out["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1.0 / cfg.atr_period, adjust=False).mean()

    out["donchian_high"] = out["high"].shift(1).rolling(cfg.breakout_bars).max()
    out["donchian_low"] = out["low"].shift(1).rolling(cfg.breakout_bars).min()
    return out


def _unrealized_pnl(trade: Optional[OpenTrade], price: float, cfg: StrategyConfig) -> float:
    if trade is None:
        return 0.0
    diff = (price - trade.entry_price) if trade.side == "BUY" else (trade.entry_price - price)
    return diff * trade.units * cfg.contract_multiplier


def _close_trade(state: BacktestState, exit_time: pd.Timestamp, exit_price: float, reason: str, cfg: StrategyConfig) -> None:
    t = state.trade
    if t is None:
        return
    pnl = _unrealized_pnl(t, exit_price, cfg)
    state.cash += pnl
    state.trades.append(
        {
            "side": t.side,
            "entry_time": t.entry_time,
            "exit_time": exit_time,
            "entry_price": round(t.entry_price, 2),
            "exit_price": round(exit_price, 2),
            "units": round(t.units, 2),
            "pnl": round(pnl, 2),
            "reason": reason,
        }
    )
    state.trade = None


def run_backtest(df: pd.DataFrame, cfg: StrategyConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = compute_indicators(df, cfg)
    state = BacktestState(cash=cfg.initial_equity, day_start_equity=cfg.initial_equity)

    for idx, row in data.iterrows():
        ts = pd.Timestamp(idx)
        day = ts.normalize()

        if state.current_day != day:
            state.current_day = day
            state.day_start_equity = state.cash + _unrealized_pnl(state.trade, row["open"], cfg)
            state.daily_halted = False

        # Check intrabar exits (SL / TP / Trailing / Break-Even)
        if state.trade is not None:
            t = state.trade
            atr_val = row["atr"] if pd.notna(row["atr"]) and row["atr"] > 0 else t.initial_risk_dist / cfg.atr_sl_mult

            if t.side == "BUY":
                if row["low"] <= t.stop_loss:
                    _close_trade(state, ts, t.stop_loss, "STOP_LOSS", cfg)
                elif row["high"] >= t.take_profit:
                    _close_trade(state, ts, t.take_profit, "TAKE_PROFIT", cfg)
                else:
                    if cfg.enable_breakeven and not t.be_moved and (row["high"] - t.entry_price) >= t.initial_risk_dist:
                        t.stop_loss = max(t.stop_loss, t.entry_price + cfg.pip_size)
                        t.be_moved = True
                    if cfg.atr_trail_mult > 0 and (row["high"] - t.entry_price) > t.initial_risk_dist:
                        trail_sl = row["close"] - (atr_val * cfg.atr_trail_mult)
                        if trail_sl > t.stop_loss + (2 * cfg.pip_size):
                            t.stop_loss = trail_sl
            else:
                if row["high"] >= t.stop_loss:
                    _close_trade(state, ts, t.stop_loss, "STOP_LOSS", cfg)
                elif row["low"] <= t.take_profit:
                    _close_trade(state, ts, t.take_profit, "TAKE_PROFIT", cfg)
                else:
                    if cfg.enable_breakeven and not t.be_moved and (t.entry_price - row["low"]) >= t.initial_risk_dist:
                        t.stop_loss = min(t.stop_loss, t.entry_price - cfg.pip_size)
                        t.be_moved = True
                    if cfg.atr_trail_mult > 0 and (t.entry_price - row["low"]) > t.initial_risk_dist:
                        trail_sl = row["close"] + (atr_val * cfg.atr_trail_mult)
                        if trail_sl < t.stop_loss - (2 * cfg.pip_size):
                            t.stop_loss = trail_sl

        # Daily equity drawdown circuit breaker
        mark_equity = state.cash + _unrealized_pnl(state.trade, row["close"], cfg)
        if not state.daily_halted and state.day_start_equity > 0:
            dd_pct = ((state.day_start_equity - mark_equity) / state.day_start_equity) * 100.0
            if dd_pct >= cfg.max_daily_loss_percent:
                state.daily_halted = True
                if state.trade is not None:
                    _close_trade(state, ts, row["close"], "DAILY_DRAWDOWN_GUARD", cfg)
                    mark_equity = state.cash

        # New entry evaluation
        warmup = max(cfg.slow_ema_period, cfg.breakout_bars, cfg.rsi_period, cfg.atr_period) + 2
        if (
            not state.daily_halted
            and state.trade is None
            and data.index.get_loc(idx) >= warmup
            and cfg.start_hour_utc <= ts.hour < cfg.end_hour_utc
            and pd.notna(row["atr"])
            and row["atr"] > 0
        ):
            sl_dist = row["atr"] * cfg.atr_sl_mult
            tp_dist = row["atr"] * cfg.atr_tp_mult
            risk_amt = mark_equity * (cfg.risk_percent / 100.0)
            units = risk_amt / max(sl_dist * cfg.contract_multiplier, 1e-9)

            if units > 0:
                if (
                    row["close"] > row["fast_ema"]
                    and row["fast_ema"] > row["slow_ema"]
                    and row["close"] > row["donchian_high"]
                    and 52.0 <= row["rsi"] <= 72.0
                ):
                    state.trade = OpenTrade(
                        side="BUY",
                        entry_time=ts,
                        entry_price=row["close"],
                        units=units,
                        stop_loss=row["close"] - sl_dist,
                        take_profit=row["close"] + tp_dist,
                        initial_risk_dist=sl_dist,
                    )
                elif (
                    row["close"] < row["fast_ema"]
                    and row["fast_ema"] < row["slow_ema"]
                    and row["close"] < row["donchian_low"]
                    and 28.0 <= row["rsi"] <= 48.0
                ):
                    state.trade = OpenTrade(
                        side="SELL",
                        entry_time=ts,
                        entry_price=row["close"],
                        units=units,
                        stop_loss=row["close"] + sl_dist,
                        take_profit=row["close"] - tp_dist,
                        initial_risk_dist=sl_dist,
                    )

        state.equity_curve.append({"timestamp": ts, "equity": round(mark_equity, 2)})

    return pd.DataFrame(state.trades), pd.DataFrame(state.equity_curve)
