"""nw_cap 결과 묶음 (src/portfolio/t7nw_report.py)의 계산 함수: 동일가중 코스피, 체결 신호일·끝날, 지표, positions 형식."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common import io
from src.portfolio import t7nw, t7rl
from src.portfolio import t7nw_report as rep


def _days(start: str, end: str) -> pd.DatetimeIndex:
    return pd.bdate_range(start, end).as_unit("ns")


def test_executed_and_last_period_drops_the_last_signal():
    """끝날 11/27이면 11/27 신호(체결일 11/30)는 빼고, 마지막 체결 목표(11/20)는 11/27 종가까지 잰다."""
    cal = _days("2026-11-02", "2026-11-30")
    sig = ["2026-11-06", "2026-11-13", "2026-11-20", "2026-11-27"]
    executed, lp = rep.executed_and_last_period(cal, sig, "2026-11-27")
    assert executed == sig[:3] and lp == ("2026-11-26", "2026-11-27")
    with pytest.raises(ValueError, match="거래일"):
        rep.executed_and_last_period(cal, sig, "2026-11-28")


def test_ew_kospi_equal_weight_weekly():
    """신호일 코스피 보통주를 체결일 종가에 같은 비중으로 사서 다음 체결일까지 든다. 코스닥·보통주 밖은 빼고,
    신호일 종가가 없는 종목은 그 주에 사지 않으며, 끊긴 가격은 마지막 값으로 둔다."""
    cal = _days("2026-01-05", "2026-01-14")  # 1/5~1/9, 1/12~1/14
    a = [10, 10, 11, 12, 12, 13, 13, 14]
    b = [20, 20, 18, 18]  # 1/8까지만 가격이 있다 (그 뒤 끊김)
    rows = [(d, "A", "KOSPI", v) for d, v in zip(cal, a)]
    rows += [(d, "B", "KOSPI", v) for d, v in zip(cal[:4], b)]
    rows += [(d, "Q", "KOSDAQ", 5.0 + i) for i, d in enumerate(cal)]  # 코스닥
    rows += [(d, "S", "KOSPI", 1.0 + i) for i, d in enumerate(cal)]  # 스팩 (보통주 집합 밖)
    px = pd.DataFrame(rows, columns=["date", "ticker", "market", "close"])
    px["close"] = px["close"].astype(float)
    common = {"A", "B", "Q"}
    nav, mem = rep.ew_kospi(px, common, cal, ["2026-01-06", "2026-01-09"], cal[-1])
    # 1묶음: 1/6 신호 → 1/7 체결 A·B, 1/12까지. 2묶음: 1/9 신호(B 가격 없음) → 1/12 체결 A만, 1/14까지
    assert mem.groupby("signal_date")["ticker"].apply(list).tolist() == [["A", "B"], ["A"]]
    assert mem["fill_date"].tolist() == [pd.Timestamp("2026-01-07")] * 2 + [pd.Timestamp("2026-01-12")]
    v1 = {d: (a[i] / a[2] + (b[min(i, 3)] / b[2])) / 2 for i, d in enumerate(cal) if 2 <= i <= 5}
    end1 = v1[cal[5]]
    v2 = {cal[i]: end1 * a[i] / a[5] for i in (6, 7)}
    want = pd.Series({**v1, **v2})
    np.testing.assert_allclose(nav.to_numpy(), want.to_numpy(), rtol=0, atol=1e-15)
    assert nav.index[0] == pd.Timestamp("2026-01-07") and nav.iloc[0] == 1.0


def test_chain_and_segment_stats():
    """구간마다 첫 값 1로 맞춰 잇는다. 누적은 곱, 거래일 수는 이음 날을 뺀 합."""
    cd = pd.Series([0.0], index=pd.PeriodIndex(["2026-01"], freq="M"))
    s1 = pd.Series([1.0, 1.1, 0.99], index=_days("2026-01-05", "2026-01-07"))
    s2 = pd.Series([2.0, 2.2], index=_days("2026-01-12", "2026-01-13"))
    st = rep.seg_stats(s1, cd)
    assert st["cum"] == pytest.approx(-0.01) and st["days"] == 2 and st["mdd"] == pytest.approx(0.1)
    m, path = rep.chain([s1, s2], cd)
    assert m["cum"] == pytest.approx(0.99 * 1.1 - 1.0) and m["days"] == 3
    assert m["cagr"] == pytest.approx((0.99 * 1.1) ** (252 / 3) - 1.0)
    assert path.iloc[-1] == pytest.approx(0.99 * 1.1) and len(path) == 5


def test_positions_format_rejects_bad_rows():
    d = pd.Timestamp("2026-11-20")
    ok = pd.DataFrame({"date": [d, d], "ticker": ["005930", "CASH"], "target_weight": [0.3, 0.7],
                       "constructor": ["buffer", "buffer"], "exposure": [0.3, 0.3], "regime_mc": [0, 0]})
    ok = ok.astype({"regime_mc": "int8"})
    assert rep.positions_format(ok, ["2026-11-20"])["signal_dates"] == 1
    bad = ok.assign(target_weight=[0.3, 0.6])
    with pytest.raises(ValueError, match="합이 1"):
        rep.positions_format(bad, ["2026-11-20"])
    with pytest.raises(ValueError, match="신호일이 다르다"):
        rep.positions_format(ok, ["2026-11-27"])


def test_readme_seed_section_keeps_forward_records():
    """README 사후 기록 절은 DEC-39 문구다: forward 기록(ft-late-*)은 그대로, t7nw 보유 재생용 (#108 PM·C 리뷰)."""
    stat = {"cum": 0.1, "cagr": 0.05, "mdd": 0.1, "sharpe": 0.5}
    metrics = {"series": {s: {"2016_2025": stat, "2026": stat, "chained": stat} for s in ("nw_cap", "ew_kospi", "kospi")},
               "periods": {"2016_2025": ["2016-01-11", "2025-12-30"], "2026": ["2026-01-05", "2026-11-27"]},
               "forward_seed": {"2026-11-20": {"stocks": 120, "stock_weight": 0.3, "exposure": 0.3, "rebalance": True}}}
    text = rep.readme(metrics, Path("A_kospi_plain_20261130/index_kospi_plain_20261130.parquet"), "2026-11-30")
    assert "바꾸지 않습니다" in text and "(2026-11-30 생성)" in text and "120종목" in text
    assert "바꾸는 파일" not in text and "자리에 그대로 쓰면" not in text


def test_b_bundles_keep_manifest_bytes():
    """B 결과 묶음은 바이트 그대로 저장한다 (.gitattributes * -text, t7rl 묶음과 같은 파일).
    Windows가 CRLF로 쓴 파일을 Git이 LF로 바꾸면 LF로 받은 PC에서 manifest SHA-256과 달라진다 (#108 C 리뷰)."""
    assert rep.GITATTRIBUTES == (io.ROOT / "reports" / "20261120_B_t7rl" / ".gitattributes").read_bytes()
    for d in (t7nw.SEED_DIR, t7nw.RUN_DIR):
        assert (d / ".gitattributes").read_bytes() == rep.GITATTRIBUTES
        t7rl.verify_files(sorted(t7rl.manifest(d)["files"]), d)
