"""Re-evaluate the fixed 2016-2025 G4 buffer run against KOSPI composite.

The portfolio replay and its 2x-cost replay stay fixed. Only benchmark returns
change; weekly active returns retain each original pre-fill portfolio return.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import metrics as m5


ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "reports" / "20261118_B_buffer_wf"
C10 = ROOT / "reports" / "20261123_C_c10_v7_final"
C12 = ROOT / "reports" / "20261201_C_c12_dec39_v2"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate() -> dict:
    old = json.loads((C10 / "metrics.json").read_text(encoding="utf-8"))
    fixed = json.loads((C12 / "metrics.json").read_text(encoding="utf-8"))
    b_nav = pd.read_csv(B / "daily_nav.csv", parse_dates=["date"]).set_index("date")
    c_nav = pd.read_csv(C12 / "daily_nav_chained.csv", parse_dates=["date"]).set_index("date")
    c_nav = c_nav.loc[c_nav.index <= pd.Timestamp("2025-12-30")]
    if not b_nav.index.equals(c_nav.index) or len(b_nav) != 2447:
        raise ValueError("B buffer and C KOSPI composite calendars differ")
    if not b_nav.index.is_unique or not b_nav.index.is_monotonic_increasing:
        raise ValueError("Daily calendar is not unique and sorted")
    if not np.isfinite(c_nav["kospi"]).all() or (c_nav["kospi"] <= 0).any():
        raise ValueError("KOSPI composite NAV is invalid")

    weekly = pd.read_csv(B / "weekly_excess.csv", parse_dates=["week"])
    rows = weekly.loc[weekly["portfolio"] == "buffer_full"].copy()
    if len(rows) != 519 or not rows["week"].is_monotonic_increasing or rows["week"].duplicated().any():
        raise ValueError("Fixed 519 weekly observations are missing or unordered")
    # Last signal 2025-12-26 executes 2025-12-29. It has no a_k of its own.
    fills = pd.DatetimeIndex([*rows["week"], pd.Timestamp("2025-12-29")])
    if not fills.isin(b_nav.index).all() or not fills.is_monotonic_increasing:
        raise ValueError("A weekly fill date is absent from the daily ledger")
    old_bm = b_nav.loc[fills, "KOSPI200"].to_numpy(dtype=float)
    new_bm = c_nav.loc[fills, "kospi"].to_numpy(dtype=float)
    old_return = old_bm[1:] / old_bm[:-1] - 1
    new_return = new_bm[1:] / new_bm[:-1] - 1
    old_active = rows["a_k"].to_numpy(dtype=float)
    old_ir = m5.information_ratio(old_active)
    if old_ir is None or abs(old_ir - old["overall"]["buffer_full"]["ir"]) > 1e-12:
        raise ValueError("Original weekly IR does not reproduce C-10")
    new_active = old_active + old_return - new_return

    n = len(b_nav) - 1
    portfolio_cagr = old["overall"]["buffer_full"]["cagr"]
    kospi_cagr = m5.cagr([new_bm[0], c_nav["kospi"].iloc[-1]], trading_days=n)
    official_kospi = fixed["metrics"]["strategies"]["kospi"]["2016_2025"]
    if abs(kospi_cagr - official_kospi["cagr"]) > 1e-12:
        raise ValueError("KOSPI composite CAGR does not reproduce C-12")
    cost_nav = pd.read_csv(C10 / "double_cost_nav.csv", parse_dates=["date"]).set_index("date")
    if not cost_nav.index.equals(b_nav.index):
        raise ValueError("2x-cost calendar differs")
    double_cagr = old["double_cost"]["cagr"]
    replayed_double_cagr = m5.cagr([1.0, cost_nav.iloc[-1, 0]], trading_days=n)
    if abs(replayed_double_cagr - double_cagr) > 1e-12:
        raise ValueError("2x-cost result does not reproduce C-10")
    mdd = old["overall"]["buffer_full"]["mdd"]
    bm_mdd = official_kospi["mdd"]
    ir = m5.information_ratio(new_active)
    if ir is None:
        raise ValueError("KOSPI composite weekly IR is undefined")
    excess = portfolio_cagr - kospi_cagr
    double_excess = double_cagr - kospi_cagr
    checks = {
        "annual_excess": excess >= 0.03,
        "ir": ir >= 0.6,
        "mdd": mdd <= bm_mdd + 0.05,
        "double_cost_excess": double_excess > 0,
    }
    return {
        "classification": "G4 benchmark replacement; fixed 2016-2025 v7 buffer_full",
        "benchmark": "KOSPI composite price index",
        "trading_days": n,
        "weekly_samples": len(rows),
        "first_fill": str(b_nav.index[0].date()),
        "last_close": str(b_nav.index[-1].date()),
        "buffer_cagr": portfolio_cagr,
        "benchmark_cagr": kospi_cagr,
        "annual_excess": excess,
        "ir": ir,
        "buffer_mdd": mdd,
        "benchmark_mdd": bm_mdd,
        "double_cost_cagr": double_cagr,
        "double_cost_annual_excess": double_excess,
        "checks": checks,
        "passed": all(checks.values()),
        "inputs_sha256": {str(p.relative_to(ROOT)): _sha256(p) for p in (
            B / "daily_nav.csv", B / "weekly_excess.csv", C10 / "metrics.json",
            C10 / "double_cost_nav.csv", C12 / "daily_nav_chained.csv", C12 / "metrics.json",
        )},
    }


if __name__ == "__main__":
    print(json.dumps(calculate(), ensure_ascii=False, indent=2))
