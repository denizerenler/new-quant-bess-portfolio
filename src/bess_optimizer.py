from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class BESSConfig:
    capacity_mwh: float = 20.0
    max_power_mw: float = 10.0
    eta_charge: float = 0.94
    eta_discharge: float = 0.94
    soc_min_mwh: float = 2.0
    soc_max_mwh: float = 18.0
    soc_init_mwh: float = 10.0
    degradation_eur_per_mwh_cycled: float = 12.0
    horizon_hours: int = 24
    dt_hours: float = 1.0


def simulate_bess_rolling_dispatch(
    prices_for_decision: np.ndarray,
    realized_prices: np.ndarray,
    cfg: BESSConfig,
    *,
    round_output: bool = True,
) -> pd.DataFrame:
    """Rolling-horizon quantile heuristic with degradation-aware spread guard.

    Sign convention:
      - power_mw > 0: discharge (energy sold to grid)
      - power_mw < 0: charge (energy bought from grid)
    Degradation convention:
      - charged: cycled_mwh = charged_energy_mwh * eta_charge
      - discharged: cycled_mwh = discharged_energy_mwh
    """
    p_dec_arr = np.asarray(prices_for_decision, dtype=float)
    p_real_arr = np.asarray(realized_prices, dtype=float)
    if p_dec_arr.shape != p_real_arr.shape:
        raise ValueError("prices_for_decision and realized_prices must have the same shape.")

    n = len(p_real_arr)
    soc = float(cfg.soc_init_mwh)
    eps = 1e-9
    dt = float(cfg.dt_hours)
    rt_eff = cfg.eta_charge * cfg.eta_discharge
    min_spread = cfg.degradation_eur_per_mwh_cycled * (1.0 / max(rt_eff, 1e-6))

    records: list[dict[str, float | int]] = []
    cum_pnl = 0.0
    peak_pnl = 0.0

    for t in range(n):
        window = p_dec_arr[t : min(n, t + cfg.horizon_hours)]
        q_low = float(np.quantile(window, 0.25))
        q_high = float(np.quantile(window, 0.75))

        p_dec = float(p_dec_arr[t])
        p_real = float(p_real_arr[t])
        power_mw = 0.0

        if p_dec <= q_low and soc < cfg.soc_max_mwh - eps:
            max_charge_mw = min(
                cfg.max_power_mw,
                (cfg.soc_max_mwh - soc) / (cfg.eta_charge * dt),
            )
            power_mw = -max(0.0, max_charge_mw)
        elif (
            p_dec >= q_high
            and soc > cfg.soc_min_mwh + eps
            and (q_high - q_low) >= min_spread
        ):
            max_discharge_mw = min(
                cfg.max_power_mw,
                ((soc - cfg.soc_min_mwh) * cfg.eta_discharge) / dt,
            )
            power_mw = max(0.0, max_discharge_mw)

        if power_mw < 0.0:
            charge_mw = -power_mw
            charged_energy_mwh = charge_mw * dt
            soc = min(cfg.soc_max_mwh, soc + charged_energy_mwh * cfg.eta_charge)
            cycled_mwh = charged_energy_mwh * cfg.eta_charge
            cashflow_eur = -charged_energy_mwh * p_real
        elif power_mw > 0.0:
            discharge_mw = power_mw
            discharged_energy_mwh = discharge_mw * dt
            soc = max(cfg.soc_min_mwh, soc - discharged_energy_mwh / cfg.eta_discharge)
            cycled_mwh = discharged_energy_mwh
            cashflow_eur = discharged_energy_mwh * p_real
        else:
            cycled_mwh = 0.0
            cashflow_eur = 0.0

        deg_cost_eur = cycled_mwh * cfg.degradation_eur_per_mwh_cycled
        net_pnl_eur = cashflow_eur - deg_cost_eur
        cum_pnl += net_pnl_eur
        peak_pnl = max(peak_pnl, cum_pnl)
        drawdown_eur = cum_pnl - peak_pnl

        row = {
            "step": t,
            "dispatch_mw": power_mw,
            "soc_mwh": soc,
            "cashflow_eur": cashflow_eur,
            "deg_cost_eur": deg_cost_eur,
            "net_pnl_eur": net_pnl_eur,
            "cum_pnl_eur": cum_pnl,
            "drawdown_eur": drawdown_eur,
        }
        if round_output:
            row["dispatch_mw"] = round(float(row["dispatch_mw"]), 3)
            row["soc_mwh"] = round(float(row["soc_mwh"]), 3)
            for col in ("cashflow_eur", "deg_cost_eur", "net_pnl_eur", "cum_pnl_eur", "drawdown_eur"):
                row[col] = round(float(row[col]), 2)
        records.append(row)

    return pd.DataFrame(records)


def optimize_bess_oracle_lp(
    realized_prices: np.ndarray,
    cfg: BESSConfig,
) -> tuple[pd.DataFrame, bool]:
    """Global offline LP upper bound using HiGHS (scipy.optimize.linprog).

    Returns (df, used_lp). Falls back to heuristic foresight if scipy is unavailable.
    """
    prices = np.asarray(realized_prices, dtype=float)
    n = len(prices)
    try:
        from scipy.optimize import linprog
        from scipy.sparse import csr_matrix, hstack, vstack
    except ImportError:
        fallback = simulate_bess_rolling_dispatch(prices, prices, cfg, round_output=False)
        return fallback, False

    dt = float(cfg.dt_hours)
    deg = float(cfg.degradation_eur_per_mwh_cycled)
    eta_c = float(cfg.eta_charge)
    eta_d = float(cfg.eta_discharge)

    # Decision variables x = [c_0..c_{n-1}, d_0..d_{n-1}, s_1..s_n] (length 3*n)
    # Objective: minimize sum(c_t * p_t * dt - d_t * p_t * dt + (c_t * eta_c + d_t) * dt * deg)
    c_obj = np.concatenate([
        prices * dt + (eta_c * deg * dt),
        -prices * dt + (deg * dt),
        np.zeros(n, dtype=float),
    ])

    # SoC dynamics: s_t - eta_c*dt*c_{t-1} + (dt/eta_d)*d_{t-1} - s_{t-1} = 0 (s_0 = soc_init)
    rows = []
    rhs = []
    eye_n = np.eye(n)
    zero_n = np.zeros((n, n))
    shift_prev = np.zeros((n, n))
    for t in range(1, n):
        shift_prev[t, t - 1] = 1.0

    A_eq = np.hstack([
        -eta_c * dt * eye_n,
        (dt / eta_d) * eye_n,
        eye_n - shift_prev,
    ])
    b_eq = np.zeros(n, dtype=float)
    b_eq[0] = cfg.soc_init_mwh

    bounds = (
        [(0.0, cfg.max_power_mw)] * n
        + [(0.0, cfg.max_power_mw)] * n
        + [(cfg.soc_min_mwh, cfg.soc_max_mwh)] * n
    )

    res = linprog(c_obj, A_eq=csr_matrix(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        fallback = simulate_bess_rolling_dispatch(prices, prices, cfg, round_output=False)
        return fallback, False

    c_opt = res.x[:n]
    d_opt = res.x[n : 2 * n]
    s_opt = res.x[2 * n :]

    records: list[dict[str, float | int]] = []
    cum_pnl = 0.0
    peak_pnl = 0.0

    for t in range(n):
        dispatch_mw = float(d_opt[t] - c_opt[t])
        cashflow_eur = float((d_opt[t] - c_opt[t]) * dt * prices[t])
        deg_cost_eur = float((c_opt[t] * eta_c + d_opt[t]) * dt * deg)
        net_pnl_eur = cashflow_eur - deg_cost_eur
        cum_pnl += net_pnl_eur
        peak_pnl = max(peak_pnl, cum_pnl)
        records.append({
            "step": t,
            "dispatch_mw": dispatch_mw,
            "soc_mwh": float(s_opt[t]),
            "cashflow_eur": cashflow_eur,
            "deg_cost_eur": deg_cost_eur,
            "net_pnl_eur": net_pnl_eur,
            "cum_pnl_eur": cum_pnl,
            "drawdown_eur": cum_pnl - peak_pnl,
        })

    return pd.DataFrame(records), True