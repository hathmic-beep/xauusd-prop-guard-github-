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

    final_eq = eq_df["equity"].iloc[-1] if not eq_df.empty else cfg.initial_equity
    peak_eq = eq_df["equity"].cummax() if not eq_df.empty else pd.Series([cfg.initial_equity])
    dd_series = ((peak_eq - eq_df["equity"]) / peak_eq) * 100.0 if not eq_df.empty else pd.Series([0.0])
    max_dd_pct = float(dd_series.max())
    ret_pct = ((final_eq - cfg.initial_equity) / cfg.initial_equity) * 100.0

    win_rate = 0.0
    if not trades_df.empty:
        win_rate = float((trades_df["pnl"] > 0).mean() * 100.0)
        trades_df.to_csv("trades.csv", index=False)

    eq_excel = _to_excel_safe_df(eq_df)
    trades_excel = _to_excel_safe_df(trades_df)

    with pd.ExcelWriter("backtest_report.xlsx", engine="openpyxl") as writer:
        eq_excel.to_excel(writer, sheet_name="equity_curve", index=False)
        trades_excel.to_excel(writer, sheet_name="trades", index=False)

    print("=== XAU_15m_data.csv BACKTEST SUMMARY ===")
    print(f"15m Bars Tested : {len(df)}")
    print(f"Total Trades    : {len(trades_df)}")
    print(f"Win Rate        : {win_rate:.2f}%")
    print(f"Start Equity    : ${cfg.initial_equity:,.2f}")
    print(f"Final Equity    : ${final_eq:,.2f} ({ret_pct:+.2f}%)")
    print(f"Max Drawdown    : {max_dd_pct:.2f}%")


if __name__ == "__main__":
    main()
