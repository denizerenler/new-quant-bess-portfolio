# Energy Market Analytics & BESS Backtesting

Kompaktes Referenz-Repository für quantitative Strommarktanalysen, algorithmische Handelsstrategien und Batteriespeicher-Optimierung (Fokus: Backtesting, Datenqualität & Benchmarking).

*Hinweis: Alle Zeitreihen in `data/sample_market_prices.csv` sind synthetisch generiert (keine internen oder vertraulichen Daten aus früheren Projekten).*

## Überblick & Methodik
- **Asset-Konfiguration:** 20 MWh Kapazität, 10 MW Maximalleistung (2-Stunden-Speicher), Lade-/Entladewirkungsgrad η = 0,94 je Richtung (Round-Trip ca. 0,88), SoC-Korridor 2–18 MWh (Start: 10 MWh), Degradationskosten 12 EUR/MWh, Zeitschritt 1h, Horizont 24h.
- **Strategie:** Rolling-Horizon-Quantilheuristik mit Toleranz an den SoC-Grenzen (`eps`) und degradationsbewusstem Spread-Filter gegen Boundary-Locks und unrentable Zyklen.
- **Benchmarking:** Die Heuristik arbeitet ohne Kenntnis künftiger Preise. Sie wird mit einem globalen Offline-LP-Optimum mit perfekter Voraussicht (HiGHS via `scipy.optimize.linprog`) als Obergrenze verglichen sowie mit der No-Trade-Baseline.

## Ergebnisse (Beispiel-Backtest, 720h)

| Kennzahl | Heuristik | LP-Benchmark |
| :--- | ---: | ---: |
| **Netto-PnL (EUR)** | 23.369,10 | 48.786,55 |
| **Äquivalente Zyklen** | 52,22 | 77,17 |
| **Realisierter Spread (EUR/MWh)** | 76,48 | 93,85 |
| **Max. Drawdown (EUR)** | -1.270,91 | -1.335,97 |
| **Capture Ratio vs. Benchmark** | 0,479 | – |

Alle Kennzahlen werden nach jedem Lauf in `outputs/backtest_summary.json` gespeichert.
![Backtest Dispatch-Übersicht](outputs/dispatch_overview.png)

## Sensitivitätsanalyse (Parameter-Heatmap)
Um die Robustheit der Rolling-Horizon-Heuristik gegen Overfitting zu prüfen, testet `src/sensitivity_heatmap.py` ein Raster aus Lade- und Entlade-Quantilen (10–35 % vs. 65–90 %) und ergänzt klassische Trading-Risikokennzahlen (Sharpe Ratio, Hit Rate, VaR 95 %).

![Sensitivitäts-Heatmap](outputs/sensitivity_heatmap.png)

## Struktur
- `src/data_quality.py`: Checks auf fehlende Werte, Duplikate, Ausreißer und Quarantäne-Export (`outputs/quarantined_rows.csv`).
- `src/bess_optimizer.py`: Rolling-Horizon-Dispatch-Simulation inkl. LP-Oracle (`optimize_bess_oracle_lp`) und Degradations-/SoC-Logik.
- `src/backtest.py`: End-to-End-Evaluation, KPI-Aggregation, CSV-/JSON-Exporte und 4-Panel-Chart (`outputs/dispatch_overview.png`).
- `src/sensitivity_heatmap.py`: Parameter-Sweep über Quantil-Kombinationen inkl. Risiko-Kennzahlen und Heatmap-Export (`outputs/sensitivity_heatmap.png`).
- `tests/test_pipeline.py`: Unit-Tests für Datenqualität, SoC-Constraints und Determinismus.
- `data/sample_market_prices.csv`: Synthetische Stundendaten (720h) inklusive absichtlich injizierter Datenfehler.

## Schnellstart
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/backtest.py
python src/sensitivity_heatmap.py
pytest -q
