import numpy as np
import pandas as pd
from backtest_gold import load_gold_data, compute_metrics
from xauusd_strategy import StrategyConfig, run_backtest


def resample_1h(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.resample("1h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )


def evaluate_1h_variant(
    df_1h: pd.DataFrame,
    bb: int,
    sl_mult: float,
    tp_mult: float,
    trail_mult: float,
    be_r: float,
    hours_tuple: tuple[int, int],
    risk_pct: float = 0.5,
) -> dict:
    split_idx = int(len(df_1h) * 0.70)
    is_df = df_1h.iloc[:split_idx]
    oos_df = df_1h.iloc[split_idx:]

    cfg = StrategyConfig(
        initial_equity=10000.0,
        risk_percent=risk_pct,
        max_daily_loss_percent=3.0,
        max_trades_per_day=2,
        fast_ema_period=24,
        slow_ema_period=72,
        htf_ema_period=120,
        breakout_bars=bb,
        min_adx=0.0,
        atr_period=14,
        atr_sl_mult=sl_mult,
        atr_tp_mult=tp_mult,
        be_trigger_r=be_r,
        atr_trail_mult=trail_mult,
        enable_breakeven=be_r < 50.0,
        start_hour_utc=hours_tuple[0],
        end_hour_utc=hours_tuple[1],
        spread_plus_comm_per_oz=0.25,
    )

    is_trades, is_eq = run_backtest(is_df, cfg)
    oos_trades, oos_eq = run_backtest(oos_df, cfg)

    is_m = compute_metrics(is_trades, is_eq, cfg.initial_equity)
    oos_m = compute_metrics(oos_trades, oos_eq, cfg.initial_equity)

    return {
        "bb": bb,
        "sl": sl_mult,
        "tp": tp_mult,
        "trail": trail_mult,
        "be_r": be_r,
        "utc": f"{hours_tuple[0]}-{hours_tuple[1]}",
        "is_pf": round(is_m["profit_factor"], 2) if np.isfinite(is_m["profit_factor"]) else 99.0,
        "is_dd": round(is_m["max_dd_pct"], 2),
        "oos_trades": len(oos_trades),
        "oos_pf": round(oos_m["profit_factor"], 2) if np.isfinite(oos_m["profit_factor"]) else 99.0,
        "oos_ret_pct": round(oos_m["ret_pct"], 2),
        "oos_dd_pct": round(oos_m["max_dd_pct"], 2),
        "oos_streak": oos_m["max_consec_losses"],
    }


def main() -> None:
    raw_df = load_gold_data()
    df_1h = resample_1h(raw_df)

    variants = [
        # (bb, sl, tp, trail, be_r, (start_utc, end_utc))
        (24, 1.8, 3.6, 0.0, 99.0, (7, 20)),   # Your previous best 1h baseline
        (24, 1.8, 5.0, 2.0, 1.5, (7, 20)),    # Wider target + ATR trailing
        (30, 1.8, 4.5, 0.0, 99.0, (7, 20)),    # ~1.25-day breakout box
        (30, 2.0, 5.0, 2.0, 1.5, (7, 20)),    # Wider box + trailing stop
        (36, 1.8, 4.5, 0.0, 99.0, (7, 20)),    # ~1.5-day breakout box
        (36, 2.0, 5.0, 2.2, 1.5, (8, 20)),    # London/NY core with trailing
        (48, 2.0, 5.0, 0.0, 99.0, (7, 20)),    # 2-day hourly range breakout
        (48, 2.0, 6.0, 2.2, 1.5, (12, 20)),   # NY session 2-day breakout
    ]

    rows = [evaluate_1h_variant(df_1h, *v) for v in variants]
    out_df = pd.DataFrame(rows).sort_values(by=["oos_pf", "oos_ret_pct"], ascending=[False, False])
    out_df.to_csv("sweep_1h_results.csv", index=False)
    print(f"Total 1H Bars: {len(df_1h)}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
