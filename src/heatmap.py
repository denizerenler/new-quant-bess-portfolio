from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run_quantile_backtest(
    df: pd.DataFrame,
    q_charge: float,
    q_discharge: float,
    capacity_mwh: float = 10.0,
    max_power_mw: float = 5.0,
    efficiency: float = 0.90,
    degradation_cost_eur_mwh: float = 5.0,
    window_hours: int = 24,
) -> dict:
    """Führt eine rollierende Quantilheuristik aus und liefert Trading-KPIs."""
    prices = df["forecast_price"].values
    realized = df["price"].values
    n = len(prices)

    soc = capacity_mwh * 0.5
    eff_sqrt = np.sqrt(efficiency)
    hourly_pnl = np.zeros(n)
    trade_pnls = []
    current_entry_cost = 0.0
    in_position = False

    for t in range(n):
        start = max(0, t - window_hours)
        window = prices[start : t + 1]
        p_low = np.quantile(window, q_charge)
        p_high = np.quantile(window, q_discharge)

        p_real = realized[t]
        p_fc = prices[t]

        # Laden im günstigen unteren Quantil
        if p_fc <= p_low and soc < capacity_mwh:
            energy_in = min(max_power_mw, (capacity_mwh - soc) / eff_sqrt)
            soc += energy_in * eff_sqrt
            cost = energy_in * p_real + energy_in * degradation_cost_eur_mwh
            hourly_pnl[t] -= cost
            current_entry_cost += cost
            in_position = True

        # Entladen im teuren oberen Quantil (nur wenn Spread Degradation deckt)
        elif p_fc >= p_high and soc > 0 and (p_fc - p_low) > 2 * degradation_cost_eur_mwh:
            energy_out = min(max_power_mw, soc * eff_sqrt)
            soc -= energy_out / eff_sqrt
            revenue = energy_out * p_real - energy_out * degradation_cost_eur_mwh
            hourly_pnl[t] += revenue

            if in_position:
                trade_pnls.append(revenue - current_entry_cost)
                current_entry_cost = 0.0
                in_position = False

    # Tages-Aggregation für Risiko-Kennzahlen
    daily_pnl = pd.Series(hourly_pnl).groupby(np.arange(n) // 24).sum()
    net_pnl = float(hourly_pnl.sum())
    std_daily = float(daily_pnl.std(ddof=1)) if len(daily_pnl) > 1 else 0.0
    sharpe = float((daily_pnl.mean() / std_daily) * np.sqrt(365)) if std_daily > 0 else 0.0
    var_95 = float(np.quantile(daily_pnl, 0.05))
    hit_rate = (
        float(np.mean([p > 0 for p in trade_pnls])) * 100.0
        if trade_pnls
        else 0.0
    )

    return {
        "net_pnl": net_pnl,
        "sharpe": sharpe,
        "var_95": var_95,
        "hit_rate": hit_rate,
    }


def generate_sensitivity_heatmap(
    df: pd.DataFrame,
    output_path: str = "outputs/sensitivity_heatmap.png",
) -> pd.DataFrame:
    charge_quantiles = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    discharge_quantiles = [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

    pnl_matrix = np.zeros((len(charge_quantiles), len(discharge_quantiles)))
    records = []

    for i, qc in enumerate(charge_quantiles):
        for j, qd in enumerate(discharge_quantiles):
            res = run_quantile_backtest(df, q_charge=qc, q_discharge=qd)
            pnl_matrix[i, j] = res["net_pnl"]
            records.append({"q_charge": qc, "q_discharge": qd, **res})

    results_df = pd.DataFrame(records)

    # Heatmap plotten
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(pnl_matrix, cmap="YlGn", aspect="auto")

    ax.set_xticks(range(len(discharge_quantiles)))
    ax.set_xticklabels([f"{int(q*100)} %" for q in discharge_quantiles])
    ax.set_yticks(range(len(charge_quantiles)))
    ax.set_yticklabels([f"{int(q*100)} %" for q in charge_quantiles])

    ax.set_xlabel("Entlade-Quantil (Discharge)")
    ax.set_ylabel("Lade-Quantil (Charge)")
    ax.set_title("Sensitivitätsanalyse: Netto-PnL (€) nach Quantil-Kombination")

    # Werte direkt in die Zellen schreiben
    for i in range(len(charge_quantiles)):
        for j in range(len(discharge_quantiles)):
            val = pnl_matrix[i, j]
            text_color = "white" if val > pnl_matrix.mean() + 0.5 * pnl_matrix.std() else "black"
            ax.text(j, i, f"{val:,.0f} €", ha="center", va="center", color=text_color, fontsize=9)

    fig.colorbar(im, ax=ax, label="Netto-PnL (€)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    # Beste Kombination im Terminal ausgeben
    best = results_df.sort_values("net_pnl", ascending=False).iloc[0]
    print(f"Heatmap gespeichert unter: {output_path}")
    print(
        f"Beste Kombi: Charge={best['q_charge']:.2f}, Discharge={best['q_discharge']:.2f} | "
        f"Netto-PnL={best['net_pnl']:,.2f} € | Sharpe={best['sharpe']:.2f} | "
        f"Hit Rate={best['hit_rate']:.1f} % | VaR(95%)={best['var_95']:,.2f} €"
    )
    return results_df


if __name__ == "__main__":
    # Hier deine bestehende CSV aus dem Repo einbinden (Spalten: 'price', 'forecast_price')
    # Beispiel-Fallback mit synthetischen Daten zum direkten Testen:
    csv_path = Path("data/market_data.csv")
    if csv_path.exists():
        data = pd.read_csv(csv_path)
    else:
        rng = np.random.default_rng(42)
        hours = 30 * 24
        t = np.arange(hours)
        base_price = 80 + 35 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 18, hours)
        forecast = base_price + rng.normal(0, 10, hours)
        data = pd.DataFrame({"price": base_price, "forecast_price": forecast})

    generate_sensitivity_heatmap(data)
    