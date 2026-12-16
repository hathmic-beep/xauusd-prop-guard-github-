import os
import numpy as np
import pandas as pd
from xauusd_strategy import StrategyConfig, run_backtest


def load_gold_data(csv_path: str = "data/xauusd_m15_or_h1.csv") -> pd.DataFrame:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        ts_col = next((c for c in df.columns if c.lower() in {"timestamp", "time", "datetime", "date"}), df.columns[0])
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
        df = df.rename(columns={c: c.lower() for c in df.columns}).set_index(ts_col).sort_index()
        return df[["open", "high", "low", "close"]].dropna()

    # Fallback synthetic Gold-like series for CI smoke testing when no CSV is present
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-01-01 00:00:00", periods=4000, freq="1h", tz="UTC")
    drift = np.sin(np.linspace(0, 12 * np.pi, len(idx))) * 0.35 + 0.04
    returns = drift + rng.normal(0, 4.5, size=len(idx))
    close = 2650.0 + np.cumsum(returns)
    open_p = np.roll(close, 1)
    open_p[0] = 2650.0
    spread = np.abs(rng.normal(3.0, 1.8, size=len(idx)))
    high = np.maximum(open_p, close) + spread
    low = np.minimum(open_p, close) - spread
    return pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)


def main() -> None:
    cfg = StrategyConfig(
        initial_equity=float(os.getenv("INITIAL_EQUITY", "10000")),
        risk_percent=float(os.getenv("RISK_PERCENT", "1.0")),
        max_daily_loss_percent=float(os.getenv("MAX_DAILY_LOSS_PERCENT", "3.5")),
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

    with pd.ExcelWriter("backtest_report.xlsx", engine="openpyxl") as writer:
        eq_df.to_excel(writer, sheet_name="equity_curve", index=False)
        trades_df.to_excel(writer, sheet_name="trades", index=False)

    print("=== XAUUSD PROP GUARD BACKTEST SUMMARY ===")
    print(f"Bars Tested : {len(df)}")
    print(f"Total Trades: {len(trades_df)}")
    print(f"Win Rate    : {win_rate:.2f}%")
    print(f"Start Equity: ${cfg.initial_equity:,.2f}")
    print(f"Final Equity: ${final_eq:,.2f} ({ret_pct:+.2f}%)")
    print(f"Max Drawdown: {max_dd_pct:.2f}%")


if __name__ == "__main__":
    main()
