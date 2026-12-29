import pandas as pd
from src.data_quality import run_data_quality_checks
from src.bess_optimizer import BESSConfig, simulate_bess_rolling_dispatch


def test_dq_quarantines_bad_rows():
    df = pd.DataFrame({
        "timestamp_utc": ["2026-11-01T00:00:00Z", "2026-11-01T00:00:00Z", "2026-11-01T02:00:00Z"],
        "price_eur_mwh": [50.0, 50.0, 9999.0],
        "forecast_price_eur_mwh": [48.0, 48.0, 52.0],
    })
    clean, quarantined, report = run_data_quality_checks(df)
    assert report.quarantined_rows == 2
    assert len(clean) == 1


def test_soc_bounds_respected():
    cfg = BESSConfig()
    prices = [60.0] * 48
    res = simulate_bess_rolling_dispatch(prices, prices, cfg)
    assert (res["soc_mwh"] >= cfg.soc_min_mwh - 1e-6).all()
    assert (res["soc_mwh"] <= cfg.soc_max_mwh + 1e-6).all()
