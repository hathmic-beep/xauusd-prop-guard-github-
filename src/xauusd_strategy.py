from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    initial_equity: float = 10000.0
    risk_percent: float = 0.5               # Lowered from 1.0% to cap peak-to-trough DD
    max_daily_loss_percent: float = 3.0     # Prop-safe daily loss cutoff
    max_trades_per_day: int = 2             # Prevent overtrading choppy sessions
    fast_ema_period: int = 21
    slow_ema_period: int = 55
    htf_ema_period: int = 200               # ~H1/H4 macro trend filter on 15m bars (200 * 15m = 50h)
    breakout_bars: int = 20                 # Wider 5-hour consolidation box on 15m
    rsi_period: int = 14
    adx_period: int = 14
    min_adx: float = 22.0                   # Skip flat/ranging markets
    atr_period: int = 14
    atr_sl_mult: float = 2.0                # Slightly wider SL to survive Gold wicks
    atr_tp_mult: float = 4.5                # Higher reward-to-risk (2.25R)
    be_trigger_r: float = 1.5               # Delay break-even until 1.5R so retests don't choke winners
    atr_trail_mult: float = 2.2
    enable_breakeven: bool = True
    start_hour_utc: int = 7                 # London open
    end_hour_utc: int = 19                  # Pre-late-NY slowdown
    spread_plus_comm_per_oz: float = 0.30   # Realistic $0.30/oz round-trip friction
    pip_size: float = 0.01
    contract_multiplier: float = 1.0


@dataclass
class OpenTrade:
    side: str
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
    trades_today: int = 0
    daily_halted: bool = False
    trade: Optional[OpenTrade] = None
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)


def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    out = df.copy()
    out["fast_ema"] = out["close"].ewm(span=cfg.fast_ema_period, adjust=False).mean()
    out["slow_ema"] = out["close"].ewm(span=cfg.slow_ema_period, adjust=False).mean()
    out["htf_ema"] = out["close"].ewm(span=cfg.htf_ema_period, adjust=False).mean()

    # RSI
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / cfg.rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    # ATR & Volatility Expansion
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
    out["atr_ma"] = out["atr"].rolling(20).mean()

    # ADX(14) for trend strength
    up_move = out["high"].diff()
    down_move = -out["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_smooth = tr.ewm(alpha=1.0 / cfg.adx_period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1.0 / cfg.adx_period, adjust=False).mean() / atr_smooth
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1.0 / cfg.adx_period, adjust=False).mean() / atr_smooth
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    out["adx"] = dx.ewm(alpha=1.0 / cfg.adx_period, adjust=False).mean()

    # Donchian breakout box on prior closed bars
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
    gross_pnl = _unrealized_pnl(t, exit_price, cfg)
    friction = t.units * cfg.spread_plus_comm_per_oz * cfg.contract_multiplier
    net_pnl = gross_pnl - friction
    state.cash += net_pnl
    state.trades.append(
        {
            "side": t.side,
            "entry_time": t.entry_time,
            "exit_time": exit_time,
            "entry_price": round(t.entry_price, 2),
            "exit_price": round(exit_price, 2),
            "units": round(t.units, 2),
            "pnl": round(net_pnl, 2),
            "reason": reason,
        }
    )
    state.trade = None


def run_backtest(df: pd.DataFrame, cfg: StrategyConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = compute_indicators(df, cfg)
    state = BacktestState(cash=cfg.initial_equity, day_start_equity=cfg.initial_equity)
    warmup = max(cfg.htf_ema_period, cfg.breakout_bars, cfg.rsi_period, cfg.atr_period) + 5

    for i, (idx, row) in enumerate(data.iterrows()):
        ts = pd.Timestamp(idx)
        day = ts.normalize()

        if state.current_day != day:
            state.current_day = day
            state.day_start_equity = state.cash + _unrealized_pnl(state.trade, row["open"], cfg)
            state.trades_today = 0
            state.daily_halted = False

        # Manage open trade
        if state.trade is not None:
            t = state.trade
            atr_val = row["atr"] if pd.notna(row["atr"]) and row["atr"] > 0 else t.initial_risk_dist / cfg.atr_sl_mult

            if t.side == "BUY":
                if row["low"] <= t.stop_loss:
                    _close_trade(state, ts, t.stop_loss, "STOP_LOSS", cfg)
                elif row["high"] >= t.take_profit:
                    _close_trade(state, ts, t.take_profit, "TAKE_PROFIT", cfg)
                else:
                    unrealized_dist = row["high"] - t.entry_price
                    if cfg.enable_breakeven and not t.be_moved and unrealized_dist >= (t.initial_risk_dist * cfg.be_trigger_r):
                        t.stop_loss = max(t.stop_loss, t.entry_price + (2 * cfg.pip_size))
                        t.be_moved = True
                    if cfg.atr_trail_mult > 0 and unrealized_dist >= (t.initial_risk_dist * cfg.be_trigger_r):
                        trail_sl = row["close"] - (atr_val * cfg.atr_trail_mult)
                        if trail_sl > t.stop_loss + (2 * cfg.pip_size):
                            t.stop_loss = trail_sl
            else:
                if row["high"] >= t.stop_loss:
                    _close_trade(state, ts, t.stop_loss, "STOP_LOSS", cfg)
                elif row["low"] <= t.take_profit:
                    _close_trade(state, ts, t.take_profit, "TAKE_PROFIT", cfg)
                else:
                    unrealized_dist = t.entry_price - row["low"]
                    if cfg.enable_breakeven and not t.be_moved and unrealized_dist >= (t.initial_risk_dist * cfg.be_trigger_r):
                        t.stop_loss = min(t.stop_loss, t.entry_price - (2 * cfg.pip_size))
                        t.be_moved = True
                    if cfg.atr_trail_mult > 0 and unrealized_dist >= (t.initial_risk_dist * cfg.be_trigger_r):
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

        # Evaluate high-conviction breakout entry
        if (
            not state.daily_halted
            and state.trade is None
            and state.trades_today < cfg.max_trades_per_day
            and i >= warmup
            and cfg.start_hour_utc <= ts.hour < cfg.end_hour_utc
            and pd.notna(row["atr"])
            and pd.notna(row["atr_ma"])
            and pd.notna(row["adx"])
            and row["atr"] > row["atr_ma"]
            and row["adx"] >= cfg.min_adx
        ):
            bar_range = max(row["high"] - row["low"], 1e-9)
            body_size = abs(row["close"] - row["open"])
            strong_body = body_size >= (0.45 * row["atr"])

            sl_dist = row["atr"] * cfg.atr_sl_mult
            tp_dist = row["atr"] * cfg.atr_tp_mult
            risk_amt = mark_equity * (cfg.risk_percent / 100.0)
            units = risk_amt / max(sl_dist * cfg.contract_multiplier, 1e-9)

            if strong_body and units > 0:
                close_pos_in_bar = (row["close"] - row["low"]) / bar_range
                # Bullish macro + intraday trend + clean close near high
                if (
                    row["close"] > row["htf_ema"]
                    and row["fast_ema"] > row["slow_ema"]
                    and row["close"] > row["donchian_high"]
                    and close_pos_in_bar >= 0.70
                    and 55.0 <= row["rsi"] <= 72.0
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
                    state.trades_today += 1

                # Bearish macro + intraday trend + clean close near low
                elif (
                    row["close"] < row["htf_ema"]
                    and row["fast_ema"] < row["slow_ema"]
                    and row["close"] < row["donchian_low"]
                    and close_pos_in_bar <= 0.30
                    and 28.0 <= row["rsi"] <= 45.0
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
                    state.trades_today += 1

        state.equity_curve.append({"timestamp": ts, "equity": round(mark_equity, 2)})

    return pd.DataFrame(state.trades), pd.DataFrame(state.equity_curve)
