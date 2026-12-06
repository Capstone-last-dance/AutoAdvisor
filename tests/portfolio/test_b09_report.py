"""B-09 탐색 리포트의 표·그림 (src/portfolio/b09_report.py): C-12와 같은 지표 정의, 혼합판, 나눈 구간, 하락 구간, 출력."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.portfolio import b09_report as rep


def _days(start: str, n: int) -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n).as_unit("ns")


def _cd(rate: float = 0.0, months=("2025-12", "2026-01", "2026-02")) -> pd.Series:
    return pd.Series([rate] * len(months), index=pd.PeriodIndex(list(months), freq="M"))


def test_stats_follow_c12_definition():
    """첫 체결 비용 포함이면 첫 값을 그대로 둔다. 이으면 앞 구간 끝에 곱하고, 거래일 수는 구간마다 (날짜 수 − 1)의 합."""
    s1 = pd.Series([0.999, 1.0989, 0.9890], index=_days("2025-12-29", 3))
    s2 = pd.Series([0.998, 1.0978], index=_days("2026-01-05", 2))
    st, path = rep.stats([s1, s2], _cd(), first_fill_cost=True)
    level = 0.9890 * 1.0978
    assert st["cum"] == pytest.approx(level - 1.0) and st["days"] == 3
    assert st["cagr"] == pytest.approx(level ** (252 / 3) - 1.0)
    assert path.iloc[0] == pytest.approx(0.999) and path.iloc[-1] == pytest.approx(level)
    p = path.to_numpy()
    assert st["mdd"] == pytest.approx(float(np.max(1.0 - p / np.maximum.accumulate(p))))
    ex = np.r_[np.diff(s1.to_numpy()) / s1.to_numpy()[:-1], np.diff(s2.to_numpy()) / s2.to_numpy()[:-1]]  # 첫날 빼고
    assert st["sharpe"] == pytest.approx(ex.mean() / ex.std(ddof=1) * np.sqrt(252))
    norm, _ = rep.stats([s1, s2], _cd(), first_fill_cost=False)
    assert norm["cum"] == pytest.approx(0.9890 / 0.999 * 1.0978 / 0.998 - 1.0)
    with pytest.raises(ValueError, match="겹친다"):
        rep.stats([s1, s1], _cd())


def test_mix_is_daily_fixed_weight_with_cd91():
    """매일 주식 w + CD 91일물 1 − w. 현금은 앞 거래일 달의 연율을 달력일로 복리한다 (주말 3일)."""
    days = pd.DatetimeIndex(["2026-01-08", "2026-01-09", "2026-01-12"]).as_unit("ns")
    px = pd.Series([100.0, 110.0, 99.0], index=days)
    nav = rep.mix(px, _cd(0.0365), 0.4)
    c1, c3 = 1.0365 ** (1 / 365) - 1.0, 1.0365 ** (3 / 365) - 1.0
    n1 = 1.0 + 0.4 * 0.10 + 0.6 * c1
    assert nav.tolist() == pytest.approx([1.0, n1, n1 * (1.0 + 0.4 * (-0.10) + 0.6 * c3)])
    with pytest.raises(ValueError):
        rep.mix(px, _cd(), 1.2)


def test_split_year_end_and_drawdown_episodes():
    days = pd.DatetimeIndex(["2020-12-29", "2020-12-30", "2021-01-04", "2021-01-05"]).as_unit("ns")
    early, late = rep.split_year_end(pd.Series([1.0, 1.1, 1.2, 1.3], index=days))
    assert early.index[-1] == late.index[0] == pd.Timestamp("2020-12-30") and len(early) == 2 and len(late) == 3
    # 고점 1.2에서 0.9(−25%)는 하락 구간, 1.3에서 1.2(−7.7%)는 아니다
    p = pd.Series([1.0, 1.2, 0.9, 1.3, 1.2, 1.4], index=_days("2026-01-05", 6))
    assert rep.drawdown_episodes(p, 0.15) == [(p.index[1], p.index[2], pytest.approx(0.25))]


def test_reproduces_c12_table_on_committed_bundle():
    """커밋된 nw_cap 묶음에서 C-12 공식 표 4판 × 5값을 반올림 자릿수 안에서 그대로 낸다 (혼합판 비중도 C-12와 같다)."""
    res = rep.compute()
    assert res["weights"]["2016_2025"] == pytest.approx(0.3881, abs=5e-5)
    assert res["weights"]["2026"] == pytest.approx(0.3209, abs=5e-5)
    for name, checks in res["c12_check"].items():
        for key, c in checks.items():
            assert abs(c["diff"]) <= rep.C12_TOL[key], (name, key)
    assert [e["trough"] for e in res["episodes"]] == ["2020-03-19", "2022-10-13", "2026-11-23"]


def test_c12_check_stops_on_difference():
    table = {n: {p: {"cum": 0.0, "cagr": 0.0, "mdd": 0.0, "sharpe": 0.0} for p in ("2016_2025", "2026", "chained")}
             for n in rep.C12_TABLE}
    with pytest.raises(ValueError, match="C-12"):
        rep.c12_check(table)


def test_main_writes_only_generated_files(tmp_path):
    out = tmp_path / "b09"
    out.mkdir()
    (out / "report.md").write_text("본문", encoding="utf-8")
    rep.main(["--out", str(out)])
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert set(m["strategies"]) == set(rep.NAMES) and len(m["drawdown_episodes"]) == 3
    for f in m["files"]:
        assert (out / f).stat().st_size > 0
    perf = pd.read_csv(out / "tables" / "performance.csv")
    assert len(perf) == len(rep.NAMES) * len(rep.PERIODS)
    assert b"\r\n" not in (out / "tables" / "performance.csv").read_bytes()
    with pytest.raises(SystemExit):
        rep.main(["--out", str(out)])  # 이미 있으면 --overwrite 없이 멈춘다
    rep.main(["--out", str(out), "--overwrite"])
    assert (out / "report.md").read_text(encoding="utf-8") == "본문"
