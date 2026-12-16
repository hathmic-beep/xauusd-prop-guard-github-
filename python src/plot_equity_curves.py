import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from backtest_gold import load_gold_data
from xauusd_strategy import StrategyConfig, run_backtest


def resample_1h(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.resample("1h")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )


def main() -> None:
    df_1h = resample_1h(load_gold_data())
    split_idx = int(len(df_1h) * 0.70)
    split_time = df_1h.index[split_idx]

    configs = [
        ("1H BB=24 SL=1.8 TP=5.0 Trail=2.0 (Lowest DD)", 24, 1.8, 5.0, 2.0, 1.5),
        ("1H BB=30 SL=1.8 TP=4.5 NoTrail (Highest OOS)", 30, 1.8, 4.5, 0.0, 99.0),
        ("1H BB=24 SL=1.8 TP=3.6 NoTrail (Baseline)", 24, 1.8, 3.6, 0.0, 99.0),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")

    for label, bb, sl, tp, trail, be_r in configs:
        cfg = StrategyConfig(
            initial_equity=10000.0,
            risk_percent=0.5,
            max_daily_loss_percent=3.0,
            max_trades_per_day=2,
            fast_ema_period=24,
            slow_ema_period=72,
            htf_ema_period=120,
            breakout_bars=bb,
            min_adx=0.0,
            atr_period=14,
            atr_sl_mult=sl,
            atr_tp_mult=tp,
            be_trigger_r=be_r,
            atr_trail_mult=trail,
            enable_breakeven=be_r < 50.0,
            start_hour_utc=7,
            end_hour_utc=20,
            spread_plus_comm_per_oz=0.25,
        )
        _, eq_df = run_backtest(df_1h, cfg)
        eq_col = "equity" if "equity" in eq_df.columns else eq_df.columns[-1]
        series = eq_df[eq_col]
        dd_pct = ((series.cummax() - series) / series.cummax()) * 100.0

        ax1.plot(eq_df.index, series, linewidth=1.6, label=label)
        ax2.plot(eq_df.index, -dd_pct, linewidth=1.2, label=label)

    ax1.axvline(split_time, color="#f59e0b", linestyle="--", linewidth=1.3, label="IS / OOS Split (70% / 30%)")
    ax2.axvline(split_time, color="#f59e0b", linestyle="--", linewidth=1.3)

    ax1.set_title("XAUUSD 1H Strategy — Full Historical Equity Curves ($10,000 Start)", color="#f8fafc", fontsize=13)
    ax1.set_ylabel("Equity ($)", color="#e2e8f0")
    ax1.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)

    ax2.set_ylabel("Drawdown (%)", color="#e2e8f0")
    ax2.set_xlabel("Date (UTC)", color="#e2e8f0")

    plt.tight_layout()
    plt.savefig("equity_curves.png", dpi=180)
    print("Saved equity_curves.png")


if __name__ == "__main__":
    main()
