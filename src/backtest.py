from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bess_optimizer import (
    BESSConfig,
    optimize_bess_oracle_lp,
    simulate_bess_rolling_dispatch,
)
from data_quality import run_data_quality_checks


def compute_strategy_metrics(df: pd.DataFrame, cfg: BESSConfig) -> dict[str, float | None]:
    dispatch = df["dispatch_mw"].to_numpy(dtype=float)
    soc = df["soc_mwh"].to_numpy(dtype=float)
    cashflow = df["cashflow_eur"].to_numpy(dtype=float)
    deg = df["deg_cost_eur"].to_numpy(dtype=float)
    net_pnl = df["net_pnl_eur"].to_numpy(dtype=float)

    charge_mwh = float(np.sum(np.maximum(-dispatch, 0.0) * cfg.dt_hours))
    discharge_mwh = float(np.sum(np.maximum(dispatch, 0.0) * cfg.dt_hours))
    charge_spend = float(-np.sum(np.minimum(cashflow, 0.0)))
    discharge_rev = float(np.sum(np.maximum(cashflow, 0.0)))

    avg_charge_price = (charge_spend / charge_mwh) if charge_mwh > 1e-9 else None
    avg_discharge_price = (discharge_rev / discharge_mwh) if discharge_mwh > 1e-9 else None
    spread = (
        (avg_discharge_price - avg_charge_price)
        if (avg_charge_price is not None and avg_discharge_price is not None)
        else None
    )

    cum = np.cumsum(net_pnl)
    peaks = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    max_drawdown = float(np.min(cum - peaks)) if len(cum) else 0.0
    equiv_cycles = float(
        np.sum(deg) / max(cfg.capacity_mwh * cfg.degradation_eur_per_mwh_cycled, 1e-9)
    )
    terminal_soc_delta_mwh = float(soc[-1] - cfg.soc_init_mwh) if len(soc) else 0.0

    return {
        "net_pnl_eur": round(float(np.sum(net_pnl)), 2),
        "cashflow_eur": round(float(np.sum(cashflow)), 2),
        "degradation_cost_eur": round(float(np.sum(deg)), 2),
        "equivalent_cycles": round(equiv_cycles, 2),
        "avg_charge_price_eur_mwh": round(avg_charge_price, 2) if avg_charge_price is not None else None,
        "avg_discharge_price_eur_mwh": round(avg_discharge_price, 2) if avg_discharge_price is not None else None,
        "realized_spread_eur_mwh": round(spread, 2) if spread is not None else None,
        "max_drawdown_eur": round(max_drawdown, 2),
        "terminal_soc_delta_mwh": round(terminal_soc_delta_mwh, 2),
    }


def save_dispatch_chart(
    forecast_df: pd.DataFrame,
    oracle_df: pd.DataFrame,
    oracle_label: str,
    out_path: Path,
) -> None:
    x_f = forecast_df["step"] if "step" in forecast_df.columns else np.arange(len(forecast_df))
    x_o = oracle_df["step"] if "step" in oracle_df.columns else np.arange(len(oracle_df))

    fig, axes = plt.subplots(
        4, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1, 1, 1.2, 1]}
    )

    axes[0].plot(
        x_f, forecast_df["dispatch_mw"], label="Forecast Dispatch", linewidth=1.1
    )
    axes[0].plot(
        x_o,
        oracle_df["dispatch_mw"],
        label=f"{oracle_label} Dispatch",
        linewidth=1.0,
        linestyle="--",
        alpha=0.8,
    )
    axes[0].axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
    axes[0].set_ylabel("Dispatch (MW)")
    axes[0].set_title("BESS Backtest Overview (Rolling Heuristic vs. Oracle Benchmark)")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_f, forecast_df["soc_mwh"], label="SoC (MWh)", linewidth=1.2, color="#1f77b4")
    axes[1].set_ylabel("SoC (MWh)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(
        x_f,
        forecast_df["net_pnl_eur"].cumsum(),
        label="Forecast Cum. PnL (Heuristic)",
        linewidth=1.5,
    )
    axes[2].plot(
        x_o,
        oracle_df["net_pnl_eur"].cumsum(),
        label=f"{oracle_label} Cum. PnL",
        linewidth=1.3,
        linestyle="--",
    )
    axes[2].axhline(0.0, color="gray", linewidth=0.7, linestyle=":")
    axes[2].set_ylabel("Cum. Net PnL (EUR)")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, alpha=0.3)

    zoom_n = min(72, len(forecast_df))
    axes[3].step(
        x_f[:zoom_n],
        forecast_df["dispatch_mw"].iloc[:zoom_n],
        where="mid",
        label="Forecast (MW)",
        linewidth=1.3,
    )
    axes[3].step(
        x_o[:zoom_n],
        oracle_df["dispatch_mw"].iloc[:zoom_n],
        where="mid",
        label=f"{oracle_label} (MW)",
        linewidth=1.1,
        linestyle="--",
    )
    axes[3].set_ylabel("Zoom 72h (MW)")
    axes[3].set_xlabel("Step (Hours)")
    axes[3].legend(loc="upper right")
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "sample_market_prices.csv"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    clean_df, quarantined_df, dq_report = run_data_quality_checks(raw_df)

    cfg = BESSConfig()
    realized_prices = clean_df["price_eur_mwh"].to_numpy(dtype=float)
    forecast_prices = clean_df["forecast_price_eur_mwh"].to_numpy(dtype=float)

    forecast_raw = simulate_bess_rolling_dispatch(
        prices_for_decision=forecast_prices,
        realized_prices=realized_prices,
        cfg=cfg,
        round_output=False,
    )
    oracle_raw, used_lp = optimize_bess_oracle_lp(realized_prices=realized_prices, cfg=cfg)
    oracle_label = "LP Oracle (HiGHS)" if used_lp else "Heuristic Foresight"

    quarantined_df.to_csv(out_dir / "quarantined_rows.csv", index=False)
    forecast_raw.round(3).to_csv(out_dir / "dispatch_forecast.csv", index=False)
    oracle_raw.round(3).to_csv(out_dir / "dispatch_oracle.csv", index=False)
    save_dispatch_chart(
        forecast_raw, oracle_raw, oracle_label, out_dir / "dispatch_overview.png"
    )

    forecast_metrics = compute_strategy_metrics(forecast_raw, cfg)
    oracle_metrics = compute_strategy_metrics(oracle_raw, cfg)

    forecast_pnl = float(forecast_raw["net_pnl_eur"].sum())
    oracle_pnl = float(oracle_raw["net_pnl_eur"].sum())
    capture_ratio = round(forecast_pnl / oracle_pnl, 3) if abs(oracle_pnl) > 1e-6 else None

    summary = {
        "dq_report": {
            "total_rows": dq_report.total_rows,
            "quarantined_rows": dq_report.quarantined_rows,
            "clean_rows": dq_report.clean_rows,
            "reasons": dq_report.reasons,
        },
        "no_trade_pnl_eur": 0.0,
        "oracle_method": "lp_highs" if used_lp else "heuristic_foresight_fallback",
        "forecast_metrics": forecast_metrics,
        "oracle_metrics": oracle_metrics,
        "forecast_strategy_net_pnl_eur": round(forecast_pnl, 2),
        "oracle_benchmark_net_pnl_eur": round(oracle_pnl, 2),
        "forecast_capture_ratio_vs_oracle": capture_ratio,
        "chart_path": "outputs/dispatch_overview.png",
    }

    (out_dir / "backtest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
    