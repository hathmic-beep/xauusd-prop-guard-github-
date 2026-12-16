import os
import numpy as np
import pandas as pd
from xauusd_strategy import StrategyConfig, run_backtest


def load_gold_data() -> pd.DataFrame:
    candidates = [
        "data/XAU_15m_data.csv",
        "XAU_15m_data.csv",
        "data/XAU_15m_data.csv.gz",
    ]
    csv_path = next((p for p in candidates if os.path.exists(p)), None)

    if csv_path:
        with open(csv_path, "r", encoding="utf-8-sig", errors="replace") as f:
            sample = f.readline()
        sep = ";" if sample.count(";") > sample.count(",") else ","

        df = pd.read_csv(csv_path, sep=sep, compression="infer")
        df.columns = [c.strip().lower() for c in df.columns]

        ts_col = next(
            (c for c in ["timestamp", "time", "datetime", "date", "gmt time"] if c in df.columns),
            df.columns[0],
        )
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df = df.dropna(subset=[ts_col]).set_index(ts_col).sort_index()

        for col in ["open", "high", "low", "close"]:
            if col not in df.columns:
                raise ValueError(f"Missing required column '{col}' in {csv_path}. Found: {list(df.columns)}")
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df[["open", "high", "low", "close"]].dropna()

    # Fallback synthetic Gold-like 15m series if XAU_15m_data.csv is not yet present
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-01-01 00:00:00", periods=10000, freq="15min", tz="UTC")
    drift = np.sin(np.linspace(0, 16 * np.pi, len(idx))) * 0.12 + 0.015
    returns = drift + rng.normal(0, 2.2, size=len(idx))
    close = 2650.0 + np.cumsum(returns)
    open_p = np.roll(close, 1)
    open_p[0] = 2650.0
    spread = np.abs(rng.normal(1.6, 0.9, size=len(idx)))
    high = np.maximum(open_p, close) + spread
    low = np.minimum(open_p, close) - spread
    return pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)


def _to_excel_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64tz_dtype(out[col]):
            out[col] = out[col].dt.tz_convert("UTC").dt.tz_localize(None)
        elif out[col].dtype == object:
            s = pd.to_datetime(out[col], errors="ignore")
            if isinstance(s, pd.Series) and pd.api.types.is_datetime64tz_dtype(s):
                out[col] = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return out


def compute_metrics(trades_df: pd.DataFrame, eq_df: pd.DataFrame, initial_equity: float) -> dict:
    final_eq = float(eq_df["equity"].iloc[-1]) if not eq_df.empty else initial_equity
    peak_eq = eq_df["equity"].cummax() if not eq_df.empty else pd.Series([initial_equity])
    dd_series = ((peak_eq - eq_df["equity"]) / peak_eq) * 100.0 if not eq_df.empty else pd.Series([0.0])
    max_dd_pct = float(dd_series.max())
    ret_pct = ((final_eq - initial_equity) / initial_equity) * 100.0

    win_rate = 0.0
    profit_factor = 0.0
    max_consec_losses = 0
    avg_pnl = 0.0

    if not trades_df.empty:
        win_rate = float((trades_df["pnl"] > 0).mean() * 100.0)
        avg_pnl = float(trades_df["pnl"].mean())
        gross_profit = float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum())
        gross_loss = float(abs(trades_df.loc[trades_df["pnl"] < 0, "pnl"].sum()))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

        is_loss = (trades_df["pnl"] <= 0).astype(int)
        max_consec_losses = int(is_loss.groupby((is_loss != is_loss.shift()).cumsum()).sum().max())

    max_daily_dd_pct = 0.0
    if not eq_df.empty:
        eq_day = eq_df.copy()
        eq_day["day"] = pd.to_datetime(eq_day["timestamp"]).dt.floor("D")
        daily_start = eq_day.groupby("day")["equity"].transform("first")
        max_daily_dd_pct = float((((daily_start - eq_day["equity"]) / daily_start) * 100.0).max())

    return {
        "final_eq": final_eq,
        "ret_pct": ret_pct,
        "max_dd_pct": max_dd_pct,
        "max_daily_dd_pct": max_daily_dd_pct,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_consec_losses": max_consec_losses,
        "avg_pnl": avg_pnl,
    }


def main() -> None:
    cfg = StrategyConfig(
        initial_equity=float(os.getenv("INITIAL_EQUITY", "10000")),
        risk_percent=float(os.getenv("RISK_PERCENT", "1.0")),
        max_daily_loss_percent=float(os.getenv("MAX_DAILY_LOSS_PERCENT", "3.5")),
        breakout_bars=int(os.getenv("BREAKOUT_BARS", "16")),
        atr_sl_mult=float(os.getenv("ATR_SL_MULT", "1.8")),
        atr_tp_mult=float(os.getenv("ATR_TP_MULT", "3.6")),
    )
    df = load_gold_data()
    trades_df, eq_df = run_backtest(df, cfg)
    m = compute_metrics(trades_df, eq_df, cfg.initial_equity)

    if not trades_df.empty:
        trades_df.to_csv("trades.csv", index=False)

    summary_df = pd.DataFrame(
        [
            {"metric": "15m Bars Tested", "value": len(df)},
            {"metric": "Total Trades", "value": len(trades_df)},
            {"metric": "Win Rate (%)", "value": round(m["win_rate"], 2)},
            {"metric": "Profit Factor", "value": round(m["profit_factor"], 2) if np.isfinite(m["profit_factor"]) else "INF"},
            {"metric": "Avg PnL per Trade", "value": round(m["avg_pnl"], 2)},
            {"metric": "Start Equity", "value": round(cfg.initial_equity, 2)},
            {"metric": "Final Equity", "value": round(m["final_eq"], 2)},
            {"metric": "Total Return (%)", "value": round(m["ret_pct"], 2)},
            {"metric": "Max Drawdown (%)", "value": round(m["max_dd_pct"], 2)},
            {"metric": "Max Daily Drawdown (%)", "value": round(m["max_daily_dd_pct"], 2)},
            {"metric": "Max Consecutive Losses", "value": m["max_consec_losses"]},
        ]
    )

    with pd.ExcelWriter("backtest_report.xlsx", engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        _to_excel_safe_df(eq_df).to_excel(writer, sheet_name="equity_curve", index=False)
        _to_excel_safe_df(trades_df).to_excel(writer, sheet_name="trades", index=False)

    print("=== XAU_15m_data.csv BACKTEST SUMMARY ===")
    print(f"15m Bars Tested : {len(df)}")
    print(f"Total Trades    : {len(trades_df)}")
    print(f"Win Rate        : {m['win_rate']:.2f}%")
    print(f"Profit Factor   : {m['profit_factor']:.2f}" if np.isfinite(m["profit_factor"]) else "Profit Factor   : INF")
    print(f"Avg PnL / Trade : ${m['avg_pnl']:+.2f}")
    print(f"Start Equity    : ${cfg.initial_equity:,.2f}")
    print(f"Final Equity    : ${m['final_eq']:,.2f} ({m['ret_pct']:+.2f}%)")
    print(f"Max Drawdown    : {m['max_dd_pct']:.2f}%")
    print(f"Max Daily DD    : {m['max_daily_dd_pct']:.2f}%")
    print(f"Max Loss Streak : {m['max_consec_losses']}")


if __name__ == "__main__":
    main()
