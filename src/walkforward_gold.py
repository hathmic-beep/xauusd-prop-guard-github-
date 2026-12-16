import numpy as np
import pandas as pd
from backtest_gold import load_gold_data, compute_metrics
from xauusd_strategy import StrategyConfig, run_backtest


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "15m":
        return df
    return (
        df.resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )


def evaluate_variant(
    df: pd.DataFrame,
    timeframe: str,
    breakout_bars: int,
    sl_mult: float,
    tp_mult: float,
    risk_pct: float,
    start_hour: int,
    end_hour: int,
) -> dict:
    split_idx = int(len(df) * 0.70)
    is_df = df.iloc[:split_idx]
    oos_df = df.iloc[split_idx:]

    # Use a single macro EMA trend filter (no stacked RSI/body/ATR-MA gates)
    cfg = StrategyConfig(
        initial_equity=10000.0,
        risk_percent=risk_pct,
        max_daily_loss_percent=3.0,
        max_trades_per_day=2,
        fast_ema_period=20,
        slow_ema_period=50,
        htf_ema_period=100,
        breakout_bars=breakout_bars,
        min_adx=0.0,
        atr_period=14,
        atr_sl_mult=sl_mult,
        atr_tp_mult=tp_mult,
        be_trigger_r=99.0,         # Disable early BE cutoffs during discovery
        atr_trail_mult=0.0,        # Pure SL/TP first to isolate signal quality
        enable_breakeven=False,
        start_hour_utc=start_hour,
        end_hour_utc=end_hour,
        spread_plus_comm_per_oz=0.25,
    )

    is_trades, is_eq = run_backtest(is_df, cfg)
    oos_trades, oos_eq = run_backtest(oos_df, cfg)

    is_m = compute_metrics(is_trades, is_eq, cfg.initial_equity)
    oos_m = compute_metrics(oos_trades, oos_eq, cfg.initial_equity)

    return {
        "tf": timeframe,
        "bb": breakout_bars,
        "sl": sl_mult,
        "tp": tp_mult,
        "hours_utc": f"{start_hour}-{end_hour}",
        "is_trades": len(is_trades),
        "is_pf": round(is_m["profit_factor"], 2) if np.isfinite(is_m["profit_factor"]) else 99.0,
        "is_dd": round(is_m["max_dd_pct"], 2),
        "oos_trades": len(oos_trades),
        "oos_pf": round(oos_m["profit_factor"], 2) if np.isfinite(oos_m["profit_factor"]) else 99.0,
        "oos_ret_pct": round(oos_m["ret_pct"], 2),
        "oos_dd_pct": round(oos_m["max_dd_pct"], 2),
    }


def main() -> None:
    base_df = load_gold_data()
    rows = []

    configs = [
        (16, 1.5, 3.0, 0.5, 7, 20),
        (20, 1.5, 4.5, 0.5, 7, 20),
        (24, 1.8, 3.6, 0.5, 7, 20),
        (12, 1.5, 3.0, 0.5, 12, 18),   # NY session focus
        (20, 1.5, 4.0, 0.5, 12, 18),   # NY session focus
    ]

    for tf in ["15m", "1h"]:
        tf_df = resample_ohlc(base_df, tf)
        for bb, sl, tp, r_pct, h_start, h_end in configs:
            rows.append(evaluate_variant(tf_df, tf, bb, sl, tp, r_pct, h_start, h_end))

    out_df = pd.DataFrame(rows).sort_values(by=["oos_pf", "oos_ret_pct"], ascending=[False, False])
    out_df.to_csv("walkforward_results.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
