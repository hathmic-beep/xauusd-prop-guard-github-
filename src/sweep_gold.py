import os
import pandas as pd
from backtest_gold import load_gold_data, compute_metrics
from xauusd_strategy import StrategyConfig, run_backtest


def main() -> None:
    df = load_gold_data()
    # Optional speedup during grid search: test last N bars (e.g. 150000) or full dataset
    max_bars = int(os.getenv("SWEEP_MAX_BARS", "0"))
    if max_bars > 0 and len(df) > max_bars:
        df = df.iloc[-max_bars:]

    grid = [
        # (breakout_bars, min_adx, atr_sl_mult, atr_tp_mult, risk_percent)
        (12, 0.0, 1.5, 3.0, 0.5),
        (16, 0.0, 1.8, 3.6, 0.5),
        (20, 0.0, 2.0, 4.0, 0.5),
        (24, 18.0, 1.8, 3.6, 0.5),
        (32, 18.0, 2.0, 4.0, 0.5),
        (40, 20.0, 2.0, 4.5, 0.5),
    ]

    results = []
    for bb, adx_min, sl_m, tp_m, r_pct in grid:
        cfg = StrategyConfig(
            initial_equity=10000.0,
            risk_percent=r_pct,
            max_daily_loss_percent=3.0,
            max_trades_per_day=3,
            breakout_bars=bb,
            min_adx=adx_min,
            atr_sl_mult=sl_m,
            atr_tp_mult=tp_m,
            be_trigger_r=1.2,
            atr_trail_mult=1.8,
            spread_plus_comm_per_oz=0.20,
        )
        trades_df, eq_df = run_backtest(df, cfg)
        m = compute_metrics(trades_df, eq_df, cfg.initial_equity)
        results.append(
            {
                "breakout_bars": bb,
                "min_adx": adx_min,
                "sl_mult": sl_m,
                "tp_mult": tp_m,
                "trades": len(trades_df),
                "win_rate": round(m["win_rate"], 2),
                "pf": round(m["profit_factor"], 2),
                "ret_pct": round(m["ret_pct"], 2),
                "max_dd_pct": round(m["max_dd_pct"], 2),
                "max_streak": m["max_consec_losses"],
            }
        )

    res_df = pd.DataFrame(results).sort_values(by=["pf", "max_dd_pct"], ascending=[False, True])
    res_df.to_csv("sweep_results.csv", index=False)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
