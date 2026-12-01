r"""nw_cap 결과 묶음 (B, 한 번): C 공식 성과 입력과 forward 11/20·11/27 사후 기록. 결과: reports/20261130_B_nwcap/

    .\.venv\Scripts\python.exe -X utf8 -m src.portfolio.t7nw_report [--overwrite]

결정 (2026-11-30 사용자)
- 발표·대시보드 모델은 nw_cap이다 (src/portfolio/t7nw.py, explore/b09/goal_turnover.py 목표 실험 3).
- 공식 성과 평가는 2026-11-27 종가까지다 (2016~2025 walk-forward + 2026 1/5~11/27). 11/30 이후 forward 기록은
  대시보드에 보유 종목을 넘기는 용도이고 성과 평가에 넣지 않는다.
- 비교 기준은 코스피 종합 가격지수와 동일가중 코스피(코스피 종합 구성 종목 = 코스피 보통주 동일가중)다. S&P 500은 쓰지 않는다.
- 11/20·11/27 nw_cap 사후 기록: forward 기록(ft-late-* 태그·positions)은 바꾸지 않는다 (12/1 D 제안·PM DEC-39.
  11/30 사용자 '교체' 안을 바꿈). 값은 2026 nw_cap 백테스트를 11/27 종가까지 이은 목표다 (11/20 리밸런싱 주, 11/27 사이 주).
  t7nw는 12/4부터 정식 기록이 없는 이 두 날을 사후 기록으로 채워 보유를 잇는다 (t7nw.load_seed).
- 공식 지표는 C가 M5 함수로 낸다 (R-05). 여기 metrics.json은 B 대조용이다.

계산 (목표 실험 3 nw_cap|c1과 같다: 사전등록 비용 1배, 현금 CD 91일물)
- 공통: 보유 120 바구니(4주 평균 순위, 진입 ≤ 120·청산 > 180·최대 120, 격주). 리밸런싱 주 E = min(E_RL, E_M8).
  사이 주 목표는 실제 보유(E를 다시 곱하지 않음)이고, 주식 합이 그 주 E_M8을 넘으면 E_M8로 줄인다 (t7nw.build_positions_capped).
- 2016~2025: A v7 시험 신호 20261117_A_wfnews, PM M9 20261112_PM_m9_b07_v1, E_RL = T7-80-RL walk-forward 결정
  (reports/20261120_B_t7rl/reference/wf_decisions.csv). 첫 체결일 ~ 2025-12-30.
- 2026: A 최종 모델 2026 신호 20261130_A_final2026, PM M9 20261129_PM_m9_2026_v1, E_RL = 2026 결정 24개
  (reports/20261130_B_t7nw/inputs/decisions_2026.csv). 현금에서 새로 시작한다. 1/2~11/20 목표를 체결하고 11/27 종가까지 잰다.
  11/27 목표는 체결일(11/30)이 성과 끝 뒤라 C 인계 positions에 넣지 않고 forward 사후 기록으로만 쓴다.
- NAV: C 엔진 재생(현금 0%) → CD 91일물 보정 (t7rl_report.cd91_adjust, 엔진 일별 현금 비중).
- 동일가중 코스피 (explore/b09/goal_screen.py ew_segment와 같은 식): 신호일마다 코스피 보통주(prices market = KOSPI,
  tickers security_type = common, 이름에 '스팩' 없음, 종가 > 0) 중 체결일(다음 거래일) 종가가 있는 종목을 그 종가에 같은 비중으로
  사서 다음 체결일 종가까지 든다. 주중 비중은 가격대로 흐르고 비용은 없다. 가격이 끊긴 종목은 마지막 종가로 둔다.
- 코스피 종합: A 파일 files/A_files/A_kospi_plain_*/index_kospi_plain_*.parquet (이름이 가장 늦은 것).
- 지표 (B 대조용): 구간마다 첫 체결일 종가 = 1. 누적, CAGR = (1 + 누적)^(252/거래일 수) − 1, MDD,
  샤프 = 일간 (수익 − CD 91일물) 평균 ÷ 표준편차 × √252. 전체 = 두 구간을 이은 값 (이음 날은 빼고, goal_screen과 같다).

확인 (다르면 멈춘다)
- 2026 목표: 11/27까지 run_to_signal_close로 이은 목표의 1/2~11/20 부분이 run_period 백테스트 목표와 같다 (차이 ≤ 1e-12).
- 2026 결정일이 체결 신호일의 격주와 같고, (파일이 있으면) 편 E_RL이 2026 실행 y_base E와 같다.
- positions 형식: 9.3절 스키마, 신호일마다 CASH 행 하나·합 1, parquet로 쓰고 다시 읽어 같다.
- 탐색 결과가 있으면 (explore/b09/runs/goal): nw_cap 이은 경로 = turnover_nav.csv nw_cap|c1, 동일가중·코스피 종합 이은 경로
  = screen_nav.csv (상대 차이 ≤ 1e-9).
가드: 2026 홀드아웃 신호일 성과라 사전등록 개봉일 이후에만 돈다 (assert_outcome_dates_allowed).

출력 reports/20261130_B_nwcap/ (git에 둔다. t7nw가 forward/를 읽는다)
- positions/nw_cap_2016_2025.parquet, positions/nw_cap_2026.parquet: C 재생용 목표 비중 (9.3절 positions)
- nav_daily_2016_2025.csv, nav_daily_2026.csv: date, nw_cap(CD 91일물 보정 엔진 NAV), nw_cap_cash0(현금 0% 엔진 NAV),
  ew_kospi(동일가중 코스피), kospi(코스피 종합). nw_cap 두 열은 정규화하지 않은 엔진 값(첫 체결 직전 1), 비교 두 열은 첫 체결일 = 1.
- e_path.csv: 신호일별 E_RL·E_M8·E (리밸런싱 주에 정한 값을 사이 주에 편 값. 사이 주 상한은 positions exposure 열)
- ew_kospi_members.parquet: 구간·신호일·체결일·종목 (동일가중 코스피가 실제로 산 종목)
- cd91_monthly.csv: 쓴 CD 91일물 (월, %)
- forward/positions/2026-11-20.parquet, forward/positions/2026-11-27.parquet: nw_cap 사후 기록 (t7nw 보유 재생용, forward 기록은 그대로)
- metrics.json (B 대조 지표), manifest.json (파일·입력 SHA-256, 확인 값), git_commit.txt, README.md
- .gitattributes (`* -text`): 파일을 바이트 그대로 저장해 어느 PC에서 받아도 manifest SHA-256과 같게 한다
  (Windows는 CSV·JSON을 CRLF로 쓰는데 Git이 LF로 바꿔 저장하면 LF로 받은 PC에서 지문이 다르다. C #108 리뷰, 12/1)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common import io
from src.common.guards import GuardViolation, assert_outcome_dates_allowed
from src.portfolio import t7nw, t7rl
from src.portfolio import t7rl_report as rr
from src.portfolio.buffer_wf_report import period_end, replay, summary
from src.portfolio.engine_adapter import build_engine, engine_inputs
from src.portfolio.env_check_report import (FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE, TABLES, feature_table, kospi200,
                                            members_by_date, signal_dates)
from src.portfolio.params import PREREG_PATH, BufferRuleParams, RiskLayerParams, load_prereg
from src.portfolio.risk_layer import CASH
from src.portfolio.rl_data import build_snapshots
from src.portfolio.rl_fold_report import ENGINE_TABLES, m9_schedule
from src.portfolio.vol_target_report import _git_commit

RUN_ID = t7nw.SEED_RUN_ID
OUT = t7nw.SEED_DIR
MADE_BY = "src/portfolio/t7nw_report.py"
PURPOSE = ("nw_cap 공식 성과 입력(C, 2016~2025 + 2026 1/5~11/27)과 11/20·11/27 nw_cap 사후 기록(t7nw 보유 재생용, "
           "forward 기록은 그대로). 사용자 11/30 결정, PM DEC-39")
# reports/20261120_B_t7rl/.gitattributes와 같은 바이트. 파일을 바이트 그대로 저장한다 (manifest SHA-256 = Git blob)
GITATTRIBUTES = "# 고정 파일은 바이트 그대로 둔다 (manifest.json의 SHA-256이 OS·autocrlf 설정과 상관없이 같게)\n* -text\n".encode("utf-8")
SIG26 = "20261130_A_final2026"  # A 최종 모델 2026 신호 (DEC-38 2026 실행과 같다)
M9_26 = "20261129_PM_m9_2026_v1"  # PM M9 2026 경보 (DEC-38 2026 실행과 같다)
SIGNAL_END = "2026-11-27"  # 2026 마지막 신호일 (목표는 사후 기록으로만)
PERF_END = pd.Timestamp("2026-11-27")  # 공식 성과 끝 (11/27 종가)
EW_PRICE_FROM = pd.Timestamp("2015-12-01")  # 동일가중 가격표 시작 (goal_screen과 같다)
KOSPI_GLOB = "A_kospi_plain_*/index_kospi_plain_*.parquet"
SUM_TOL = 1e-9  # C c11_report.replay_candidate의 '합 1' 허용 오차
TOL = 1e-12
NAV_TOL = 1e-9
GOAL = io.ROOT / "explore" / "b09" / "runs" / "goal"
Y2026 = io.ROOT / "explore" / "b09" / "runs" / "y2026"
SEGMENTS = ("2016_2025", "2026")


# ---------------------------------------------------------------------------
# 도움 함수
# ---------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def today_kst():
    return pd.Timestamp.now(tz="Asia/Seoul").date()


def prereg_open_in_head() -> str | None:
    """git HEAD의 configs/prereg.yaml 개봉일 (로컬 파일을 바꿔 돌렸는지 남긴다). git이 없으면 None."""
    import yaml

    try:
        out = subprocess.run(["git", "show", "HEAD:configs/prereg.yaml"], cwd=io.ROOT, capture_output=True,
                             check=True).stdout
        return str(yaml.safe_load(out.decode("utf-8"))["splits"]["holdout_open_date"])
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError):
        return None


def executed_and_last_period(calendar, dates: Sequence[str], end) -> tuple[list[str], tuple[str, str]]:
    """성과 끝날 end까지 잴 때 체결하는 신호일과 replay의 last_period (explore/b09/t7rl_2026.py와 같은 규칙).
    체결일(신호일 다음 거래일)이 end보다 앞선 신호일만 체결하고, 마지막 체결 목표는 end 종가까지 잰다."""
    days = pd.DatetimeIndex(pd.to_datetime(list(calendar))).sort_values()
    end = pd.Timestamp(end)
    if end not in days:
        raise ValueError(f"끝날 {end.date()}이 거래일이 아니다")
    executed = []
    for d in dates:
        after = days[days > pd.Timestamp(d)]
        if len(after) == 0 or not after[0] < end:
            break
        executed.append(d)
    if not executed:
        raise ValueError(f"끝날 {end.date()} 전에 체결하는 신호일이 없다")
    return executed, (days[days.get_loc(end) - 1].strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))


def head(p: pd.DataFrame, last: str) -> pd.DataFrame:
    return p[pd.to_datetime(p["date"]) <= pd.Timestamp(last)].reset_index(drop=True)


def at(p: pd.DataFrame, date: str) -> pd.DataFrame:
    return p[pd.to_datetime(p["date"]) == pd.Timestamp(date)].reset_index(drop=True)


def positions_format(p: pd.DataFrame, dates: Sequence[str]) -> dict[str, Any]:
    """C 재생 함수(c11_report.replay_candidate)가 거부하는 조건으로 본다 (explore/b09/t7rl_2026.py와 같다).
    9.3절 스키마, (신호일, 종목) 중복 없음, 비중은 유한한 0 이상, 신호일마다 CASH 행 하나·합 1, 신호일 = dates."""
    io.validate("positions", p)
    if p.empty:
        raise ValueError("행이 없다")
    d = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    tk = p["ticker"].astype(str).to_numpy()
    w = p["target_weight"].to_numpy(dtype=np.float64)
    errs = []
    dup = int(pd.DataFrame({"d": d, "t": tk}).duplicated().sum())
    if dup:
        errs.append(f"(신호일, 종목) 중복 {dup}행")
    if not np.isfinite(w).all() or (w < 0.0).any():
        errs.append("비중에 음수나 유한하지 않은 값이 있다")
    n_cash = pd.Series(tk == CASH).groupby(d).sum()
    if (n_cash != 1).any():
        errs.append(f"CASH 행이 하나가 아닌 신호일 {int((n_cash != 1).sum())}개")
    gap = (pd.Series(w).groupby(d).sum() - 1.0).abs()
    if (gap > SUM_TOL).any():
        errs.append(f"비중 합이 1이 아닌 신호일 {int((gap > SUM_TOL).sum())}개 (최대 차 {gap.max():.3g})")
    got = sorted(set(d))
    want = sorted(pd.to_datetime(list(dates)).strftime("%Y-%m-%d"))
    if got != want:
        errs.append(f"신호일이 다르다 (빠짐 {sorted(set(want) - set(got))[:3]}, 더 있음 {sorted(set(got) - set(want))[:3]})")
    if errs:
        raise ValueError("; ".join(errs))
    cash = w[tk == CASH]
    return {"rows": int(len(p)), "signal_dates": len(got), "max_sum_gap": float(gap.max()),
            "cash_min": float(cash.min()), "cash_max": float(cash.max())}


def write_positions(p: pd.DataFrame, dates: Sequence[str], path: Path) -> dict[str, Any]:
    """positions를 parquet로 쓰고 다시 읽어 같은지·형식이 맞는지 본다. 어기면 파일을 지우고 멈춘다."""
    p = p.reset_index(drop=True)
    positions_format(p, dates)
    path.parent.mkdir(parents=True, exist_ok=True)
    p.to_parquet(path, index=False)
    back = pd.read_parquet(path)
    if not back.equals(p):
        path.unlink(missing_ok=True)
        raise ValueError(f"{path.name}: parquet로 쓰고 다시 읽은 값이 원래 목표 비중과 다르다")
    return positions_format(back, dates)


def _positions_norm(p: pd.DataFrame) -> pd.DataFrame:
    q = pd.DataFrame({"date": pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
                      "ticker": p["ticker"].astype(str).to_numpy(), "constructor": p["constructor"].astype(str).to_numpy(),
                      "regime_mc": p["regime_mc"].to_numpy(dtype=np.int64),
                      "target_weight": p["target_weight"].to_numpy(dtype=np.float64),
                      "exposure": p["exposure"].to_numpy(dtype=np.float64)})
    return q.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def positions_diff(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    """두 positions가 같은지: 신호일·종목·constructor·regime_mc는 그대로 같고, 비중·E는 차이 TOL 안."""
    x, y = _positions_norm(a), _positions_norm(b)
    keys = ["date", "ticker", "constructor", "regime_mc"]
    out: dict[str, Any] = {"rows": [int(len(x)), int(len(y))], "same_keys": bool(len(x) == len(y) and x[keys].equals(y[keys]))}
    if out["same_keys"]:
        out["max_weight_diff"] = float((x["target_weight"] - y["target_weight"]).abs().max())
        out["max_exposure_diff"] = float((x["exposure"] - y["exposure"]).abs().max())
    out["same"] = bool(out["same_keys"] and out["max_weight_diff"] <= TOL and out["max_exposure_diff"] <= TOL)
    return out


def seg_stats(nav: pd.Series, cd: pd.Series) -> dict[str, Any]:
    """첫 값 = 1로 맞춘 한 구간의 누적·CAGR·MDD·샤프 (현금 = CD 91일물)."""
    s = nav / nav.iloc[0]
    n = len(s) - 1
    ex = s.pct_change().to_numpy()[1:] - t7rl.cash_daily(s.index, cd)[1:]
    cum = float(s.iloc[-1] - 1.0)
    return {"start": str(s.index[0].date()), "end": str(s.index[-1].date()), "days": int(n), "cum": cum,
            "cagr": float((1.0 + cum) ** (252 / n) - 1.0), "mdd": float((1.0 - s / s.cummax()).max()),
            "sharpe": float(ex.mean() / ex.std(ddof=1) * np.sqrt(252))}


def chain(segs: Sequence[pd.Series], cd: pd.Series) -> tuple[dict[str, Any], pd.Series]:
    """구간 NAV를 각각 첫 값 1로 맞춰 이어 붙인 지표와 경로 (explore/b09/goal_e_rules.chain과 같은 식)."""
    parts, level, ex, n = [], 1.0, [], 0
    for s in segs:
        s = s / s.iloc[0]
        parts.append(s * level)
        level = float(parts[-1].iloc[-1])
        ex.append(s.pct_change().to_numpy()[1:] - t7rl.cash_daily(s.index, cd)[1:])
        n += len(s) - 1
    path = pd.concat(parts)
    path = path[~path.index.duplicated(keep="last")]
    e = np.concatenate(ex)
    cum = float(level - 1.0)
    return ({"start": str(path.index[0].date()), "end": str(path.index[-1].date()), "days": int(n), "cum": cum,
             "cagr": float((1.0 + cum) ** (252 / n) - 1.0), "mdd": float((1.0 - path / path.cummax()).max()),
             "sharpe": float(e.mean() / e.std(ddof=1) * np.sqrt(252))}, path)


def rel_diff(a: pd.Series, b: pd.Series) -> float:
    """같은 날짜의 두 경로의 최대 상대 차이. 날짜가 다르면 inf."""
    a, b = rr.as_ns(a), rr.as_ns(b)
    if not a.index.equals(b.index):
        return float("inf")
    return float(np.max(np.abs(a.to_numpy() / b.to_numpy() - 1.0)))


def ew_kospi(px: pd.DataFrame, common: set[str], cal: pd.DatetimeIndex, sig_dates: Sequence[str],
             end: pd.Timestamp) -> tuple[pd.Series, pd.DataFrame]:
    """동일가중 코스피 (머리말). px: date·ticker·market·close. 반환: (첫 체결일 종가 = 1인 일별 NAV, 신호일·체결일·종목)."""
    cal = cal[cal <= end]
    dates = pd.DatetimeIndex(pd.to_datetime(list(sig_dates))).as_unit("ns")
    fills = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in dates])
    sig = px[px["date"].isin(dates) & (px["market"] == "KOSPI") & px["ticker"].isin(common) & (px["close"] > 0)]
    mem = {d: g["ticker"].tolist() for d, g in sig.groupby("date")}
    missing = [str(d.date()) for d in dates if d not in mem]
    if missing:
        raise ValueError(f"동일가중 코스피 종목이 없는 신호일: {missing[:3]}")
    need = sorted({x for v in mem.values() for x in v})
    close = px[px["ticker"].isin(need)].pivot(index="date", columns="ticker", values="close").reindex(cal).astype(float)
    close = close.where(close > 0).ffill()
    nav, out, rows = 1.0, {}, []
    for j, d in enumerate(dates):
        a = fills[j]
        b = fills[j + 1] if j + 1 < len(dates) else cal[-1]
        seg = close.loc[a:b, [x for x in mem[d] if x in close.columns]]
        seg = seg.loc[:, seg.iloc[0].notna()]
        for day, v in seg.div(seg.iloc[0]).mean(axis=1).items():
            out[day] = nav * v
        nav = out[b]
        rows.append(pd.DataFrame({"signal_date": d, "fill_date": a, "ticker": [str(x) for x in seg.columns]}))
    s = pd.Series(out).sort_index()
    s.index = pd.DatetimeIndex(s.index).as_unit("ns")
    return s / s.iloc[0], pd.concat(rows, ignore_index=True)


def kospi_file() -> Path:
    found = sorted((io.ROOT / "files" / "A_files").glob(KOSPI_GLOB))
    if not found:
        raise SystemExit("코스피 종합 파일이 없다 (files/A_files/A_kospi_plain_*/index_kospi_plain_*.parquet)")
    return found[-1]


def kospi_level(path: Path, days: pd.DatetimeIndex) -> pd.Series:
    kf = pd.read_parquet(path)
    k = pd.Series(kf["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kf["date"])).as_unit("ns"))
    kk = k.reindex(days)
    if kk.isna().any():
        raise SystemExit(f"코스피 종합에 빈 거래일이 있다 (파일 끝 {k.index[-1].date()}, 필요 {days[-1].date()})")
    return kk / kk.iloc[0]


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%".replace("+-", "−")


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="nw_cap 결과 묶음: C 공식 성과 입력 + forward 11/20·11/27 사후 기록 (머리말 참고)")
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 결과 폴더를 지우고 다시 만든다")
    a = ap.parse_args(argv)
    t_all = time.time()
    cfg = load_prereg(PREREG_PATH)
    h0, h1 = cfg["splits"]["holdout_signal_range"]
    run_date = today_kst()
    try:
        assert_outcome_dates_allowed([h0, h1], policy=t7rl.holdout_access_policy(cfg), allow_holdout=True,
                                     run_date=run_date)
    except GuardViolation as e:
        raise SystemExit(f"사전등록 개봉일이 {cfg['splits']['holdout_open_date']}라 2026 성과를 계산하지 않는다 ({e})") from e
    if OUT.exists() and not a.overwrite:
        raise SystemExit(f"{OUT.relative_to(io.ROOT).as_posix()}/가 이미 있다. 다시 만들려면 --overwrite")
    if t7nw.SEED_DATES != ("2026-11-20", SIGNAL_END):
        raise SystemExit(f"t7nw.SEED_DATES {t7nw.SEED_DATES}가 2026 마지막 체결 신호일·마지막 신호일과 다르다")

    t7rl.verify_files(sorted(t7rl.manifest(t7rl.RUN_DIR)["files"]), t7rl.RUN_DIR)
    frozen = t7nw.load_frozen(t7nw.RUN_DIR)
    risk = RiskLayerParams.from_prereg(cfg)
    buf = t7nw.nw_buffer(BufferRuleParams.from_prereg(cfg))
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    if pd.Timestamp(bm.index.max()) < PERF_END:
        raise SystemExit(f"데이터가 {pd.Timestamp(bm.index.max()).date()}에서 끝난다. {PERF_END.date()} 종가까지 필요하다")
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    cal = pd.DatetimeIndex(inputs.bm_close.index).as_unit("ns")
    tick_path = io.ROOT / io._relative_path("tickers", None, None)
    tick = pd.read_parquet(tick_path)  # goal_screen과 같이 파일을 그대로 읽는다
    kpath = kospi_file()
    k_last = pd.to_datetime(pd.read_parquet(kpath, columns=["date"])["date"]).max()
    if k_last < PERF_END:
        raise SystemExit(f"코스피 종합 파일({kpath.parent.name})이 {k_last.date()}에서 끝난다. {PERF_END.date()}까지 필요하다")
    checks: dict[str, Any] = {}
    print(f"입력 읽음 ({time.time() - t_all:.0f}초)", flush=True)

    # ---- 2016~2025 (goal_turnover run10과 같다) ----
    t = time.time()
    all_dates = signal_dates(tables["universe"], bm.index, FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE)
    dates10 = [d for d in all_dates if int(d[:4]) in rr.YEARS]
    sig10 = io.read_table("signals", run_id=rr.SIG_RUN)
    sig10["date"] = pd.to_datetime(sig10["date"])
    sig10 = sig10[sig10["date"].isin(pd.to_datetime(dates10))].reset_index(drop=True)
    feats10 = feature_table(tables["prices"], bm, members_by_date(tables["universe"], dates10), risk)
    m9 = m9_schedule(rr.M9_RUN, all_dates[0], all_dates[-1])
    lp10 = period_end(inputs.bm_close.index, dates10[-1], rr.YEARS[-1])
    snaps10 = build_snapshots(dates10, t7rl.smooth_signals(sig10), feats10, tables["universe"], tables["sector"],
                              inputs.bm_close, m9.cooldown_at, risk)
    cd0 = t7rl.frozen_inputs(t7rl.RUN_DIR, verify=False)[2]
    wf = pd.read_csv(t7rl.RUN_DIR / "reference" / "wf_decisions.csv", parse_dates=["date"])
    e_rl10 = t7rl.expand([float(x) for x in wf["exposure"]], len(dates10))
    m8_10 = [float(s.exposure) for s in snaps10]
    es10 = t7nw.cadence_exposures(e_rl10, m8_10)

    def eng10(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    pos10 = t7nw.build_positions_capped(snaps10, eng10(False), buf, risk, es10, m8_10)
    e10 = eng10(True)
    rp10 = replay(pos10, dates10, e10, lp10)
    nav10 = rr.as_ns(rp10.nav)
    adj10 = rr.cd91_adjust(nav10, rr.cash_fraction(e10.ledger), cd0)
    sm10 = summary(rp10, inputs.bm_close, pos10)
    print(f"2016~2025: 신호일 {len(dates10)}개 ({dates10[0]}~{dates10[-1]}), NAV {adj10.index[0].date()}~"
          f"{adj10.index[-1].date()} ({time.time() - t:.0f}초)", flush=True)

    # ---- 2026 (goal_turnover run26과 같고, 11/27 사후 기록까지 잇는다) ----
    t = time.time()
    dates26 = signal_dates(tables["universe"], bm.index, h0, SIGNAL_END)
    end26 = cal[cal <= PERF_END][-1]
    run26, lp26 = executed_and_last_period(cal, dates26, end26)
    if dates26[-1] != SIGNAL_END or dates26[:-1] != run26 or run26[-1] != t7nw.SEED_DATES[0]:
        raise SystemExit(f"2026 신호일이 예상과 다르다: {dates26[0]}~{dates26[-1]} {len(dates26)}개, 체결 ~{run26[-1]}")
    sig26 = io.read_table("signals", run_id=SIG26)
    sig26["date"] = pd.to_datetime(sig26["date"])
    sig26 = sig26[sig26["date"].isin(pd.to_datetime(dates26))].reset_index(drop=True)
    if sorted(sig26["date"].dt.strftime("%Y-%m-%d").unique()) != dates26:
        raise SystemExit(f"{SIG26}에 빠진 2026 신호일이 있다")
    feats26 = feature_table(tables["prices"], bm, members_by_date(tables["universe"], dates26), risk)
    m9_26 = m9_schedule(M9_26, run26[0], str(end26.date()))
    snaps26 = build_snapshots(dates26, t7rl.smooth_signals(sig26), feats26, tables["universe"], tables["sector"],
                              inputs.bm_close, m9_26.cooldown_at, risk)
    dec = frozen.decisions
    if list(pd.to_datetime(dec["date"]).dt.strftime("%Y-%m-%d")) != run26[0::t7rl.EVERY]:
        raise SystemExit("2026 결정일(decisions_2026.csv)이 체결 신호일의 격주와 다르다")
    e_rl26 = t7rl.expand([float(x) for x in dec["exposure"]], len(dates26))
    m8_26 = [float(s.exposure) for s in snaps26]
    es26 = t7nw.cadence_exposures(e_rl26, m8_26)
    yb = Y2026 / "positions" / "y_base.parquet"
    if yb.exists():
        pb = pd.read_parquet(yb)
        e_b = (pb.assign(date=pd.to_datetime(pb["date"])).groupby("date")["exposure"].first()
               .reindex(pd.to_datetime(run26)).to_numpy(dtype=float))
        checks["e_rl_2026_vs_y_base_max_abs_diff"] = float(np.max(np.abs(e_b - np.array(e_rl26[:len(run26)]))))
        if not checks["e_rl_2026_vs_y_base_max_abs_diff"] <= TOL:
            raise SystemExit(f"편 2026 E_RL이 2026 실행 y_base E와 다르다 ({checks['e_rl_2026_vs_y_base_max_abs_diff']})")
    else:
        checks["e_rl_2026_vs_y_base_max_abs_diff"] = "y_base.parquet 없음 (확인 안 함)"
    cd_all = pd.concat([cd0, frozen.cd26[frozen.cd26.index > cd0.index.max()]]).sort_index()
    if cd_all.index.has_duplicates:
        raise SystemExit("CD 91일물 월이 겹친다")

    def eng26(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9_26.cooldowns,
                            event_liquidations=m9_26.liquidations)

    n26 = len(run26)
    pos_to_close = t7nw.build_positions_capped(snaps26, eng26(False), buf, risk, es26, m8_26, to_close=True)
    pos26 = t7nw.build_positions_capped(snaps26[:n26], eng26(False), buf, risk, es26[:n26], m8_26[:n26])
    checks["2026_targets_to_close_vs_run_period"] = positions_diff(head(pos_to_close, run26[-1]), pos26)
    if not checks["2026_targets_to_close_vs_run_period"]["same"]:
        raise SystemExit(f"11/27까지 이은 2026 목표가 run_period 백테스트 목표와 다르다: "
                         f"{checks['2026_targets_to_close_vs_run_period']}")
    # 11/20은 C 인계 비중과 같은 값, 11/27(사이 주)은 11/27 종가까지 이은 목표
    seeds = {t7nw.SEED_DATES[0]: at(pos26, t7nw.SEED_DATES[0]), t7nw.SEED_DATES[1]: at(pos_to_close, t7nw.SEED_DATES[1])}
    e26 = eng26(True)
    rp26 = replay(pos26, run26, e26, lp26)
    first26 = cal[cal > pd.Timestamp(run26[0])][0]
    nav26 = rr.as_ns(rp26.nav)
    adj26 = rr.cd91_adjust(nav26, rr.cash_fraction(e26.ledger), cd_all)
    nav26, adj26 = nav26[nav26.index >= first26], adj26[adj26.index >= first26]
    if adj26.index[-1] != end26:
        raise SystemExit(f"2026 NAV가 {end26.date()}까지 닿지 않는다 (끝 {adj26.index[-1].date()})")
    sm26 = summary(rp26, inputs.bm_close, pos26)
    print(f"2026: 신호일 {len(dates26)}개 (체결 {run26[0]}~{run26[-1]}), NAV {adj26.index[0].date()}~{adj26.index[-1].date()}, "
          f"사후 기록 {', '.join(t7nw.SEED_DATES)} ({time.time() - t:.0f}초)", flush=True)

    # ---- 동일가중 코스피·코스피 종합 ----
    t = time.time()
    common = set(tick.loc[(tick["security_type"] == "common") & ~tick["name"].str.contains("스팩", na=False),
                          "ticker"].astype(str))
    px = tables["prices"][["date", "ticker", "market", "close"]]
    px = px[pd.to_datetime(px["date"]) >= EW_PRICE_FROM].copy()
    px["date"] = pd.to_datetime(px["date"]).astype("datetime64[ns]")
    px["ticker"] = px["ticker"].astype(str)
    ew10, mem10 = ew_kospi(px, common, cal, dates10, adj10.index[-1])
    ew26, mem26 = ew_kospi(px, common, cal, run26, end26)
    for name, (x, y) in {"2016_2025": (adj10, ew10), "2026": (adj26, ew26)}.items():
        if not x.index.equals(y.index):
            raise SystemExit(f"{name}: nw_cap NAV와 동일가중 코스피의 날짜가 다르다")
    k10, k26 = kospi_level(kpath, ew10.index), kospi_level(kpath, ew26.index)
    print(f"동일가중 코스피: 평균 {mem10.groupby('signal_date').size().mean():.0f}종목(2016~2025)·"
          f"{mem26.groupby('signal_date').size().mean():.0f}종목(2026), 코스피 종합 {kpath.parent.name} "
          f"({time.time() - t:.0f}초)", flush=True)

    # ---- 지표 (B 대조용) ----
    segs = {"nw_cap": (adj10, adj26), "nw_cap_cash0": (nav10, nav26), "ew_kospi": (ew10, ew26), "kospi": (k10, k26)}
    met: dict[str, Any] = {}
    paths = {}
    for name, (x, y) in segs.items():
        ch, paths[name] = chain([x, y], cd_all)
        met[name] = {"2016_2025": seg_stats(x, cd_all), "2026": seg_stats(y, cd_all), "chained": ch}

    def held_mean(p: pd.DataFrame) -> float:
        return float(p[p["ticker"] != CASH].groupby("date").size().mean())

    detail = {
        "mean_equity": {"2016_2025": 1.0 - float(sm10["mean_cash"]), "2026": 1.0 - float(sm26["mean_cash"])},
        "annual_turnover": {"2016_2025": float(sm10["annual_turnover"]), "2026": float(sm26["annual_turnover"])},
        "mean_holdings": {"2016_2025": held_mean(pos10), "2026": held_mean(pos26)},
        "mean_e_label": {"2016_2025": float(pos10.groupby("date")["exposure"].first().mean()),
                         "2026": float(pos26.groupby("date")["exposure"].first().mean())},
    }

    # ---- 탐색 결과와 대조 (있으면) ----
    tn, sn = GOAL / "turnover_nav.csv", GOAL / "screen_nav.csv"
    if tn.exists():
        ref = pd.read_csv(tn, parse_dates=["date"]).set_index("date")["nw_cap|c1"]
        checks["nw_cap_vs_goal_turnover_max_rel_diff"] = rel_diff(paths["nw_cap"], ref)
    else:
        checks["nw_cap_vs_goal_turnover_max_rel_diff"] = "turnover_nav.csv 없음 (확인 안 함)"
    if sn.exists():
        scr = pd.read_csv(sn, parse_dates=["date"]).set_index("date")
        checks["ew_kospi_vs_goal_screen_max_rel_diff"] = rel_diff(paths["ew_kospi"], scr["동일가중 코스피 100%"])
        checks["kospi_vs_goal_screen_max_rel_diff"] = rel_diff(paths["kospi"], scr["코스피 종합 100%"])
    else:
        checks["ew_kospi_vs_goal_screen_max_rel_diff"] = "screen_nav.csv 없음 (확인 안 함)"
    bad = {k: v for k, v in checks.items() if k.endswith("_max_rel_diff") and isinstance(v, float) and not v <= NAV_TOL}
    if bad:
        raise SystemExit(f"탐색 결과와 다르다: {bad}")

    # ---- 쓰기 ----
    if OUT.exists():  # --overwrite
        shutil.rmtree(OUT)
    commit = _git_commit()  # 결과 폴더를 만들기 전에 (R-10)
    OUT.mkdir(parents=True)
    (OUT / ".gitattributes").write_bytes(GITATTRIBUTES)
    pos_rec = {
        "positions/nw_cap_2016_2025.parquet": write_positions(pos10, dates10, OUT / "positions" / "nw_cap_2016_2025.parquet"),
        "positions/nw_cap_2026.parquet": write_positions(pos26, run26, OUT / "positions" / "nw_cap_2026.parquet"),
    }
    for d, p in seeds.items():
        pos_rec[t7nw.seed_file(d)] = write_positions(p, [d], OUT / t7nw.seed_file(d))
    for name, (x0, x1) in (("2016_2025", (adj10, nav10)), ("2026", (adj26, nav26))):
        ew, kk = (ew10, k10) if name == "2016_2025" else (ew26, k26)
        pd.DataFrame({"nw_cap": x0, "nw_cap_cash0": x1.reindex(x0.index), "ew_kospi": ew, "kospi": kk}).rename_axis(
            "date").to_csv(OUT / f"nav_daily_{name}.csv", float_format="%.17g", date_format="%Y-%m-%d")
    e_rows = []
    for name, dd, rl, m8, es in (("2016_2025", dates10, e_rl10, m8_10, es10), ("2026", dates26, e_rl26, m8_26, es26)):
        for k, d in enumerate(dd):
            e_rows.append({"segment": name, "date": d, "rebalance": k % t7nw.EVERY == 0, "e_rl": rl[k], "e_m8": m8[k],
                           "e": es[k], "executed": not (name == "2026" and d == SIGNAL_END)})
    pd.DataFrame(e_rows).to_csv(OUT / "e_path.csv", index=False, float_format="%.17g")
    pd.concat([mem10.assign(segment="2016_2025"), mem26.assign(segment="2026")], ignore_index=True)[
        ["segment", "signal_date", "fill_date", "ticker"]].to_parquet(OUT / "ew_kospi_members.parquet", index=False)
    cd_used = cd_all[(cd_all.index >= pd.Period("2016-01", freq="M")) & (cd_all.index <= end26.to_period("M"))]
    pd.DataFrame({"month": cd_used.index.astype(str), "cd91_pct": cd_used.to_numpy() * 100.0}).to_csv(
        OUT / "cd91_monthly.csv", index=False, float_format="%.17g")
    (OUT / "git_commit.txt").write_text(commit, encoding="utf-8")
    metrics = {
        "run_id": RUN_ID, "note": "B 대조용 지표다. 공식 지표는 C가 M5 함수로 낸다 (R-05)",
        "cash": "CD 91일물 (월 평균 연율 → 일간, t7rl.cash_daily)",
        "periods": {"2016_2025": [str(adj10.index[0].date()), str(adj10.index[-1].date())],
                    "2026": [str(adj26.index[0].date()), str(adj26.index[-1].date())]},
        "series": met, "nw_cap_detail": detail,
        "ew_kospi_names": {"2016_2025": float(mem10.groupby("signal_date").size().mean()),
                           "2026": float(mem26.groupby("signal_date").size().mean())},
        "forward_seed": {d: {"stocks": int((p["ticker"] != CASH).sum()),
                             "stock_weight": float(p.loc[p["ticker"] != CASH, "target_weight"].sum()),
                             "exposure": float(p["exposure"].iloc[0]),
                             "rebalance": d == t7nw.SEED_DATES[0]} for d, p in seeds.items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (OUT / "README.md").write_text(readme(metrics, kpath, run_date.isoformat()), encoding="utf-8")

    sources = {
        "signals 2016~2025": io.ROOT / io._relative_path("signals", None, rr.SIG_RUN),
        "signals 2026": io.ROOT / io._relative_path("signals", None, SIG26),
        "M9 2016~2025": io.ROOT / "alerts" / f"wf_{rr.M9_RUN}.parquet",
        "M9 2026": io.ROOT / "alerts" / f"wf_{M9_26}.parquet",
        "kospi": kpath,
        **{f"data {n}": io.ROOT / io._relative_path(n, None, None) for n in TABLES},
        "data tickers": tick_path,
    }
    manifest = {
        "run_id": RUN_ID, "made_by": MADE_BY, "made": run_date.isoformat(), "git_head": commit.splitlines()[0],
        "purpose": PURPOSE,
        "files": {p.relative_to(OUT).as_posix(): sha256(p) for p in sorted(OUT.rglob("*")) if p.is_file()},
        "sources": {k: {"path": (p.relative_to(io.ROOT).as_posix() if p.is_relative_to(io.ROOT) else str(p)),
                        "sha256": sha256(p)} for k, p in sources.items()},
        "depends_on": {"reports/20261120_B_t7rl": "manifest.json (wf_decisions, CD 91일물 ~2025-12)",
                       "reports/20261130_B_t7nw": "manifest.json (2026 결정 24개, 2026 CD 91일물)"},
        "inputs": {"signals": {"2016_2025": rr.SIG_RUN, "2026": SIG26}, "m9": {"2016_2025": m9.record, "2026": m9_26.record},
                   "signal_dates": {"2016_2025": [dates10[0], dates10[-1], len(dates10)],
                                    "2026": [dates26[0], dates26[-1], len(dates26)],
                                    "2026_executed": [run26[0], run26[-1], len(run26)]},
                   "last_period": {"2016_2025": list(lp10), "2026": list(lp26)},
                   "buffer": {"enter_rank_max": buf.enter_rank_max, "exit_rank_greater_than": buf.exit_rank_greater_than,
                              "max_holdings": buf.max_holdings, "every": t7nw.EVERY},
                   "prereg_open_date": str(cfg["splits"]["holdout_open_date"]),
                   "prereg_open_date_git_head": prereg_open_in_head(), "run_date": run_date.isoformat()},
        "positions": pos_rec, "checks": checks, "seconds": round(time.time() - t_all, 1),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    back = t7nw.load_seed(OUT)  # manifest SHA로 다시 읽는다 (t7nw가 12/4부터 읽는 방식)
    if any(not positions_diff(back[d], seeds[d])["same"] for d in t7nw.SEED_DATES):
        raise SystemExit("사후 기록을 다시 읽은 값이 다르다")

    print(f"\n확인: {json.dumps(checks, ensure_ascii=False, default=str)}")
    print(f"\nB 대조 지표 (현금 CD 91일물, 2016~2025 {metrics['periods']['2016_2025'][0]}~{metrics['periods']['2016_2025'][1]}, "
          f"2026 {metrics['periods']['2026'][0]}~{metrics['periods']['2026'][1]})")
    print(f"  {'':13s} {'2016~2025 누적':>13s} {'2026':>8s} | 전체 CAGR    MDD   샤프")
    for name in ("nw_cap", "ew_kospi", "kospi"):
        m = met[name]
        print(f"  {name:13s} {pct(m['2016_2025']['cum']):>13s} {pct(m['2026']['cum']):>8s} | "
              f"{pct(m['chained']['cagr']):>9s} {m['chained']['mdd']:6.1%} {m['chained']['sharpe']:6.2f}")
    for d, r in metrics["forward_seed"].items():
        print(f"  사후 기록 {d}: {r['stocks']}종목, 주식 {r['stock_weight']:.1%}, E {r['exposure']:.4f}"
              f" ({'리밸런싱' if r['rebalance'] else '사이'} 주)")
    print(f"결과: {OUT.relative_to(io.ROOT).as_posix()}/ ({len(manifest['files'])}개 파일, {manifest['seconds']:.0f}초)")
    return manifest


def readme(metrics: dict[str, Any], kpath: Path, made: str) -> str:
    """C·D가 읽는 설명 (결과 폴더 README.md). made = 결과를 만든 날 (manifest made)."""
    s = metrics["series"]
    p10, p26 = metrics["periods"]["2016_2025"], metrics["periods"]["2026"]

    def row(label: str, m: dict[str, Any]) -> str:
        c = m["chained"]
        return (f"| {label} | {pct(m['2016_2025']['cum'])} | {pct(m['2026']['cum'])} | {pct(c['cagr'])} | "
                f"{c['mdd']:.1%} | {c['sharpe']:.2f} |")

    seed = metrics["forward_seed"]
    seed_lines = "\n".join(f"- `forward/positions/{d}.parquet`: {r['stocks']}종목, 주식 {r['stock_weight']:.1%}, "
                           f"exposure {r['exposure']:.4f} ({'리밸런싱' if r['rebalance'] else '사이'} 주)"
                           for d, r in seed.items())
    table = "\n".join([row("nw_cap", s["nw_cap"]), row("동일가중 코스피", s["ew_kospi"]), row("코스피 종합", s["kospi"])])
    kname = kpath.parent.name
    return f"""# nw_cap 결과 묶음 ({RUN_ID})

B가 `{MADE_BY}`로 만든 파일입니다. 공식 성과 평가는 2026-11-27 종가까지이고, 비교 기준은 코스피 종합과 동일가중 코스피입니다.
공식 지표는 C가 M5 함수로 계산합니다 (R-05). 아래 값은 B가 같은 입력으로 잰 대조값입니다.

## B 대조값 (현금 CD 91일물)
구간: 2016~2025는 {p10[0]}~{p10[1]}, 2026은 {p26[0]}~{p26[1]}입니다. 전체는 두 구간을 이은 값입니다.

| 판 | 2016~2025 누적 | 2026 | 전체 CAGR | 전체 MDD | 전체 샤프 |
|---|---|---|---|---|---|
{table}

## C: 공식 성과 계산용
- `positions/nw_cap_2016_2025.parquet`, `positions/nw_cap_2026.parquet`: 신호일별 목표 비중 (9.3절 positions, CASH 행 포함, 합 1).
  같은 C 엔진(사전등록 비용 1배)과 M9 경보(2016~2025 `{rr.M9_RUN}`, 2026 `{M9_26}`)로 재생하면 됩니다.
  2026은 현금에서 새로 시작하고 1/2~11/20 목표를 체결해 11/27 종가까지 잽니다 (11/27 목표는 체결일이 끝 뒤라 넣지 않았습니다).
- `nav_daily_2016_2025.csv`, `nav_daily_2026.csv`: B가 재생한 일별 NAV입니다.
  `nw_cap`은 CD 91일물 보정, `nw_cap_cash0`은 현금 0% 엔진 값입니다 (둘 다 첫 체결 직전 1에서 시작한 엔진 값).
  `ew_kospi`(동일가중 코스피)와 `kospi`(코스피 종합, `{kname}`)는 첫 체결일 종가 = 1입니다.
- 동일가중 코스피: 신호일마다 코스피 보통주(스팩 제외) 중 체결일(다음 거래일) 종가가 있는 종목을 그 종가에 같은 비중으로 사서
  다음 체결일 종가까지 듭니다. 주중 비중은 가격대로 흐르고 비용은 없습니다. 실제로 산 종목은 `ew_kospi_members.parquet`에 있습니다.
- `cd91_monthly.csv`: B가 쓴 CD 91일물(월, %)입니다. `e_path.csv`: 신호일별 E_RL·E_M8·E입니다.

## forward 11/20·11/27 사후 기록 (t7nw 보유 재생용)
forward 기록(`ft-late-*` 태그·positions)은 바꾸지 않습니다 (PM DEC-39). 이 두 파일은 t7nw가 보유 재생에 읽는 nw_cap 사후 기록({made} 생성)입니다.
2026 nw_cap 백테스트를 11/27 종가까지 이은 목표입니다.
{seed_lines}

B의 `t7nw`는 12/4 실행부터 정식 기록이 없는 이 두 날을 이 파일로 채워 11/27 보유에서 이어 갑니다. 대시보드는 12/4 정식 기록부터 nw_cap입니다.

파일 지문은 `manifest.json`의 `files`에 있습니다. 파일은 바이트 그대로 저장합니다 (`.gitattributes` `* -text`). 어느 PC에서 받아도 지문이 같습니다.
"""


if __name__ == "__main__":
    main()
    sys.exit(0)
