from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass
class DQReport:
    total_rows: int
    quarantined_rows: int
    clean_rows: int
    reasons: dict[str, int]


def run_data_quality_checks(
    df: pd.DataFrame,
    price_col: str = "price_eur_mwh",
    forecast_col: str = "forecast_price_eur_mwh",
    ts_col: str = "timestamp_utc",
    min_price: float = -150.0,
    max_price: float = 1000.0,
) -> tuple[pd.DataFrame, pd.DataFrame, DQReport]:
    """Separates valid time-series rows from quarantined anomalies (no silent overwrites)."""
    work = df.copy()
    reasons = pd.Series("", index=work.index, dtype="string")

    dup_mask = work.duplicated(subset=[ts_col], keep="first")
    reasons = reasons.where(~dup_mask, reasons + "duplicate_timestamp;")

    null_mask = work[price_col].isna() | work[forecast_col].isna()
    reasons = reasons.where(~null_mask, reasons + "missing_value;")

    outlier_price = (work[price_col] < min_price) | (work[price_col] > max_price)
    reasons = reasons.where(~outlier_price, reasons + "price_outlier;")

    outlier_fc = (work[forecast_col] < min_price) | (work[forecast_col] > max_price)
    reasons = reasons.where(~outlier_fc, reasons + "forecast_outlier;")

    quarantine_mask = reasons != ""
    quarantined = work.loc[quarantine_mask].copy()
    quarantined["dq_reason"] = reasons.loc[quarantine_mask].str.rstrip(";")

    clean = work.loc[~quarantine_mask].sort_values(ts_col).reset_index(drop=True)

    reason_counts: dict[str, int] = {}
    for entry in quarantined["dq_reason"].fillna(""):
        for r in [x for x in entry.split(";") if x]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    report = DQReport(
        total_rows=len(work),
        quarantined_rows=len(quarantined),
        clean_rows=len(clean),
        reasons=reason_counts,
    )
    return clean, quarantined, report
