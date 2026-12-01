"""2026 실행기가 개봉일과 B 장부 대조를 우회하지 못하는지 확인한다."""

from argparse import Namespace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.backtest import c11_cli
from src.common.guards import GuardViolation


def test_guard_runs_before_any_2026_market_file_read(tmp_path, monkeypatch):
    cfg = tmp_path / "prereg.yaml"
    cfg.write_text('splits:\n  holdout_signal_range: ["2026-01-01", "2026-10-31"]\n'
                   '  holdout_open_date: "2026-12-01"\n', encoding="utf-8")

    class BeforeOpen:
        @staticmethod
        def now(tz):
            return datetime(2026, 11, 30, 23, 59, tzinfo=ZoneInfo("Asia/Seoul"))

    monkeypatch.setattr(c11_cli, "datetime", BeforeOpen)
    args = Namespace(config=str(cfg), mode="2026", allow_holdout=True,
                     positions=["y_base=missing.parquet"], market_dir="missing",
                     alerts="missing.parquet", cd91="missing.csv", kospi=None,
                     b_nav_cd91=None, b_nav_cash0=None, no_m9=[],
                     end_date="2026-11-30", out_dir=str(tmp_path / "output"))
    with pytest.raises(GuardViolation):
        c11_cli.run(args)
    assert not (tmp_path / "output").exists()


def test_mismatched_b_daily_nav_is_rejected():
    daily = pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "nav_cd91": [1.0, 1.01]})
    reference = pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "candidate": [1.0, 1.02]})
    with pytest.raises(ValueError, match="일별 NAV 최대 차이"):
        c11_cli._compare_nav(daily.rename(columns={"nav_cd91": "candidate"}), reference,
                             "candidate", "candidate", Path("b.csv"))


def test_dec39_period_keeps_last_executed_signal_and_end_date():
    c11_cli._check_2026_period(["2026-01-02", "2026-11-20"], "2026-11-27")
    with pytest.raises(ValueError, match="DEC-39"):
        c11_cli._check_2026_period(["2026-01-02", "2026-11-27"], "2026-11-30")


def test_nwcap_reference_checks_cd_and_cash0_columns_separately():
    daily = pd.DataFrame({"date": ["2026-01-05", "2026-01-06"],
                          "nw_cap": [0.999, 1.001], "nw_cap_cash0": [0.999, 1.0]})
    reference = daily.copy()
    assert c11_cli._compare_nav(daily, reference, "nw_cap", "nw_cap", Path("b.csv")) == 0
    reference.loc[1, "nw_cap_cash0"] = 1.01
    with pytest.raises(ValueError, match="일별 NAV 최대 차이"):
        c11_cli._compare_nav(daily, reference, "nw_cap_cash0", "nw_cap", Path("b.csv"))
