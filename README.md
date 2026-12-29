# NEW Quant BESS Portfolio (`energy-market-analytics`)

Kompaktes Referenz-Repository für die Bewerbung als **Quantitative:r Analyst:in – Strategie & Optimierung** (Fokus: Batteriespeicher, Strommärkte, Datenqualität & Backtesting).

> **Hinweis:** Alle Zeitreihen in `data/sample_market_prices.csv` sind synthetisch generiert (keine internen oder vertraulichen Daten aus früheren Projekten).

## Überblick & Methodik

- **Asset-Konfiguration:** 20 MWh Kapazität, 10 MW Maximalleistung, Lade-/Entladewirkungsgrad `η = 0.94`, SoC-Korridor `2–18 MWh` (Start bei `10 MWh`), Degradationskosten `12 EUR/MWh` (Zeitschritt `1h`, Horizont `24h`).
- **Strategie:** Rolling-Horizon-Quantilheuristik mit Toleranz an den SoC-Grenzen (`eps`) und degradationsbewusstem Spread-Filter gegen Boundary-Locks und unrentable Zyklen.
- **Benchmarking:** Vergleich der rollenden Heuristik gegen ein globales Offline-LP-Optimum (HiGHS via `scipy.optimize.linprog`, mit Heuristic-Foresight-Fallback) sowie gegen die No-Trade-Baseline.

## Ergebnisse (Beispiel-Backtest, 720h)

![BESS Dispatch Overview](outputs/dispatch_overview.png)

Die Kennzahlen aus dem letzten Lauf werden in `outputs/backtest_summary.json` gespeichert (u. a. `net_pnl_eur`, `equivalent_cycles`, `avg_charge_price_eur_mwh`, `avg_discharge_price_eur_mwh`, `realized_spread_eur_mwh`, `max_drawdown_eur` und `forecast_capture_ratio_vs_oracle`).

## Struktur

- `src/data_quality.py`: Automatisierte Checks auf fehlende Werte, Duplikate, Ausreißer und Quarantäne-Export (`outputs/quarantined_rows.csv`).
- `src/bess_optimizer.py`: Rolling-Horizon-Dispatch-Simulation inkl. LP-Oracle (`optimize_bess_oracle_lp`) und Degradations-/SoC-Logik.
- `src/backtest.py`: End-to-End-Evaluation, KPI-Aggregation, CSV-/JSON-Exporte (`dispatch_forecast.csv`, `dispatch_oracle.csv`, `backtest_summary.json`) und 4-Panel-Chart (`outputs/dispatch_overview.png`).
- `tests/test_pipeline.py`: Unit-Tests für Datenqualität, SoC-Constraints und Determinismus.
- `data/sample_market_prices.csv`: Synthetische Stundendaten (720h) inklusive absichtlich injizierter DQ-Fehler.

## Schnellstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/backtest.py
pytest -q