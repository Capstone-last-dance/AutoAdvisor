r"""B-09 사후 탐색: T7 바구니에 M8 비중 규칙 (T7-80-M8). 재학습 없음.

요청 (11/30, 2026 결과를 본 뒤): "T7 바구니에 M8 비중 규칙 씌워서 비교해줘"
배경: 2026에 사전등록 전략(버퍼 규칙 + M8 + M9)이 +16.9%였던 것은 M8 변동성 목표가 주식 비중을 하한 0.30까지 낮춘 덕이
  컸다 (코스피 200 20일 변동성 중앙값 2026 58.4%, 2016~2025 15.5%). 같은 해 T7-80-RL의 E는 평균 0.57이었다.
성격: 2026 결과를 본 뒤의 사후 탐색이다. DEC-38 발표 모델(T7-80-RL)은 바뀌지 않고, 이 판은 고를 수 없는 참고 판이다.
  2016~2025도 이미 여러 번 본 구간이다 (탐색 H·I 등).

실행 전 고정 (11/30, 이 판의 결과를 보기 전)
- 판 T7-80-M8: T7-80-RL과 같은 바구니(4주 평균 순위, 진입 ≤ 80·청산 > 140·최대 80, 격주 리밸런싱, 사이 주 보유 유지)에
  같은 신호·M9·엔진·비용을 쓴다. 바꾸는 것은 리밸런싱 주의 E뿐이다: E = 그 신호일의 M8 E_t
  (사전등록 risk_layer full: min(1, max(0.30, 15.7263% ÷ 코스피 200 20일 변동성)), 모멘텀 붕괴 국면이면 0.70 이하).
  사이 주는 T7-80-RL처럼 직전 리밸런싱 비중을 들고 간다. RL 정책은 쓰지 않는다.
- 구간: (1) 2016~2025 walk-forward: A 시험 신호 20261117_A_wfnews, M9 20261112_PM_m9_b07_v1, 2025-12-30 종가까지
            (탐색 I t7rl_gate.py와 같은 틀).
        (2) 2026 1/5~11/27: A-08 최종 신호 20261130_A_final2026, M9 20261129_PM_m9_2026_v1
            (t7rl_2026.py와 같은 틀·끝날 규칙: 1/2~11/20 47개 신호일, 11/20 목표를 11/27 종가까지).
- 확인: 같은 코드로 T7-80-RL(고정 RL E 경로)을 다시 만든다. (1)은 고정 NAV(reference/wf_nav.csv nav_raw)와 맞대고,
  (2)는 11/30 본 실행의 positions(y_base)·현금 0% NAV(nav_daily_cash0.csv)와 맞댄다. 다르면 멈춘다.
  data/processed는 11/27판이라 (1)은 수정종가가 다시 계산된 17종목 때문에 아주 작은 차이가 날 수 있다 (허용 1e-9, 값은 남긴다).
- 지표 (현금 = CD 91일물): (1) 2016~2025·2016~2020·2021~2025·2024~2025 CAGR·MDD·샤프·누적과 연도별 수익률
  (탐색 I와 같은 식). (2) 기간 수익률·CAGR·MDD·샤프 (t7rl_2026과 같은 식), 상승기(1/5~6/22)·하락기(6/22~11/27) 수익률.
  두 구간 모두 평균 주식 비중(체결한 신호일 목표 현금 평균), 연 회전율, E 통계, 같은 평균 주식 비중의 코스피 종합 + 현금 판.
- 참고 기록 (고르기 아님): 탐색 H·I 통과 조건(T7-80-RL보다 10년 CAGR이 높고, 두 반기 CAGR이 낮지 않고, 세 구간 MDD가
  크지 않음)을 맞는지만 적는다. 2026 수치는 어떤 판정에도 쓰지 않는다.

실행 (저장소 루트, PowerShell, 창 1개, 약 2~3분):
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\t7rl_m8.py
  2026 부분도 사전등록 개봉일 가드를 지난다 (configs/prereg.yaml splits.holdout_open_date가 오늘 이전이어야 한다).
결과: explore/b09/runs/m8/ (m8_judgment.json, nav_10y_m8.csv, nav_2026_m8.csv, positions_2026_m8.parquet, ledger_m8.jsonl)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import io  # noqa: E402
from src.common.guards import GuardViolation, assert_outcome_dates_allowed  # noqa: E402
from src.portfolio import t7rl  # noqa: E402
from src.portfolio import t7rl_report as rr  # noqa: E402
from src.portfolio.buffer_wf_report import period_end, replay, summary  # noqa: E402
from src.portfolio.engine_adapter import build_engine, engine_inputs  # noqa: E402
from src.portfolio.env_check_report import (FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE, TABLES, feature_table,  # noqa: E402
                                            kospi200, members_by_date, signal_dates)
from src.portfolio.params import PREREG_PATH, BufferRuleParams, RiskLayerParams, load_prereg  # noqa: E402
from src.portfolio.risk_layer import CASH  # noqa: E402
from src.portfolio.rl_data import build_snapshots  # noqa: E402
from src.portfolio.rl_fold_report import ENGINE_TABLES, m9_schedule  # noqa: E402


def _sibling(name: str):
    """같은 폴더의 탐색 스크립트(t7rl_2026, t7rl_gate)의 함수를 그대로 쓴다 (main은 실행하지 않는다)."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Y26 = _sibling("t7rl_2026")
GATE = _sibling("t7rl_gate")

OUT = REPO / "explore" / "b09" / "runs" / "m8"
LEDGER = OUT / "ledger_m8.jsonl"
SIG26 = "20261130_A_final2026"
M9_26 = "20261129_PM_m9_2026_v1"
RALLY_END = "2026-06-22"  # 코스피 종합 2026 고점
NAV_TOL_10Y = 1e-9  # 11/27판 표 (17종목 수정종가 다시 계산) 때문에 고정 NAV와 아주 작은 차이가 날 수 있다
NAV_TOL_26 = 1e-12
TRACK = "사후 탐색: T7 바구니 + M8 비중 (2026 결과 본 뒤, 고르기 아님)"


def ledger_row(row: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False, default=float) + "\n")


def m8_exposures(snaps, every: int = t7rl.EVERY) -> tuple[list[float], list[float]]:
    """리밸런싱 주(0, 2, 4, …번째 신호일)의 M8 E_t를 모든 신호일에 편다 (사이 주 = 직전 리밸런싱 주의 E, t7rl.expand)."""
    reb = [float(snaps[i].exposure) for i in range(0, len(snaps), every)]
    if not all(np.isfinite(e) and 0.0 < e <= 1.0 for e in reb):
        raise ValueError("M8 E_t가 비었거나 (0, 1] 밖인 리밸런싱 주가 있다")
    return t7rl.expand(reb, len(snaps)), reb


def e_stats(reb: list[float], dates: list[str]) -> dict:
    s = pd.Series(reb, index=pd.to_datetime(dates[0::t7rl.EVERY]))
    floor = float(np.mean(np.isclose(s.to_numpy(), 0.30)))
    return {"mean": float(s.mean()), "min": float(s.min()), "max": float(s.max()), "decisions": int(len(s)),
            "changes": int((np.abs(np.diff(s.to_numpy())) > 1e-12).sum()), "at_floor_0_30": floor}


def kospi_match(kpath: Path, days: pd.DatetimeIndex, cd: pd.Series, w: float) -> dict:
    nav = Y26.kospi_navs(kpath, days, cd, {"k": (w, "")})["k"]
    s = Y26.stats(nav, days[0], days[-1], cd)
    return {"equity": w, "ret": s["ret"], "cagr": s["cagr"], "mdd": s["mdd"], "sharpe": s["sharpe"]}


def main() -> dict:
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_prereg(PREREG_PATH)
    h0, h1 = cfg["splits"]["holdout_signal_range"]
    run_date = Y26.today_kst()
    try:  # 2026 부분 가드 (t7rl_2026과 같다). 먼저 본다
        assert_outcome_dates_allowed([h0, h1], policy=t7rl.holdout_access_policy(cfg), allow_holdout=True, run_date=run_date)
    except GuardViolation as e:
        raise SystemExit(f"사전등록 개봉일이 {cfg['splits']['holdout_open_date']}라 2026 성과를 계산하지 않는다 ({e})") from e
    head_open = Y26.prereg_open_in_head()
    ledger_row({"event": "plan", "id": "m8|t7m8", "track": TRACK,
                "change": "T7-80 바구니 그대로, 리밸런싱 주 E = M8 E_t (vol target 15.7263% ÷ 코스피 200 20일 변동성, 0.30~1.00, MC 0.70)",
                "why": "사용자 11/30: 2026 사전등록 전략 +16.9%의 주원인이 M8 비중이라 T7 바구니에 씌워 비교. 발표 모델 고르기에 쓰지 않음"})

    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    risk = RiskLayerParams.from_prereg(cfg)
    buffer = t7rl.t7_buffer(BufferRuleParams.from_prereg(cfg))
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    kpath = Y26.kospi_file(None)
    checks: dict = {}
    rec: dict = {"run_date": run_date.isoformat(), "prereg_open_date": cfg["splits"]["holdout_open_date"],
                 "prereg_open_date_git_head": head_open, "kospi": kpath.relative_to(REPO).as_posix(),
                 "data_end": str(bm.index.max().date())}

    # ---------------- (1) 2016~2025 ----------------
    t = time.time()
    all_dates = signal_dates(tables["universe"], bm.index, FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE)
    dates = [d for d in all_dates if int(d[:4]) in rr.YEARS]
    sig = io.read_table("signals", run_id=rr.SIG_RUN)
    sig["date"] = pd.to_datetime(sig["date"])
    sig = sig[sig["date"].isin(pd.to_datetime(dates))].reset_index(drop=True)
    feats = feature_table(tables["prices"], bm, members_by_date(tables["universe"], dates), risk)
    m9 = m9_schedule(rr.M9_RUN, all_dates[0], all_dates[-1])
    last_period = period_end(inputs.bm_close.index, dates[-1], rr.YEARS[-1])
    snaps = build_snapshots(dates, t7rl.smooth_signals(sig), feats, tables["universe"], tables["sector"], inputs.bm_close,
                            m9.cooldown_at, risk)
    px, raw, cd91 = t7rl.frozen_inputs(run_dir, verify=False)
    k200 = rr.as_ns(inputs.bm_close)
    cal = k200.index[k200.index <= pd.Timestamp(last_period[1])]
    fills = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in pd.to_datetime(dates)])

    def engine10(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    def run10(es: list[float]):
        pos = t7rl.build_positions(snaps, engine10(False), buffer, risk, es)
        eng = engine10(True)
        rp = replay(pos, dates, eng, last_period)
        nav = rr.as_ns(rp.nav)
        adj = rr.cd91_adjust(nav, rr.cash_fraction(eng.ledger), cd91)
        sm = summary(rp, inputs.bm_close, pos)
        return pos, nav, adj, sm

    rd = pd.read_csv(run_dir / "reference" / "wf_decisions.csv", parse_dates=["date"])
    pos_b, nav_b, adj_b, sm_b = run10(t7rl.expand(rd["exposure"].tolist(), len(dates)))
    rn = pd.read_csv(run_dir / "reference" / "wf_nav.csv", parse_dates=["date"])
    frozen = pd.Series(rn["nav_raw"].to_numpy(float), index=pd.DatetimeIndex(rn["date"]).as_unit("ns"))
    checks["base_10y_nav_rel_diff"] = rr.rel_diff(nav_b, frozen)
    if not checks["base_10y_nav_rel_diff"] <= NAV_TOL_10Y:
        raise SystemExit(f"2016~2025 T7-80-RL을 다시 만든 NAV가 고정 기록과 다르다: {checks['base_10y_nav_rel_diff']}")
    es10, reb10 = m8_exposures(snaps)
    pos_m, nav_m, adj_m, sm_m = run10(es10)
    w_b, w_m = 1.0 - float(sm_b["mean_cash"]), 1.0 - float(sm_m["mean_cash"])
    days10 = adj_m.index
    res10 = {
        "t7m8": {"cd91": GATE.metrics(adj_m, fills, cd91), "yearly_cd91": GATE.yearly(adj_m, fills[0]),
                 "official_cash0": {p: dict(zip(("cagr", "mdd"), rr.period_stats(nav_m, y0, y1, fills)))
                                    for p, (y0, y1) in rr.PERIODS.items()},
                 "annual_turnover": float(sm_m["annual_turnover"]), "mean_equity": w_m,
                 "exposure": e_stats(reb10, dates),
                 "exposure_by_year": {int(y): float(v) for y, v in pd.Series(reb10, index=pd.to_datetime(dates[0::t7rl.EVERY]))
                                      .groupby(lambda d: d.year).mean().items()}},
        "t7rl": {"cd91": GATE.metrics(adj_b, fills, cd91), "yearly_cd91": GATE.yearly(adj_b, fills[0]),
                 "annual_turnover": float(sm_b["annual_turnover"]), "mean_equity": w_b,
                 "exposure": e_stats(rd["exposure"].tolist(), dates)},
        "kospi_match_t7m8": kospi_match(kpath, days10, cd91, w_m),
        "kospi_match_t7rl": kospi_match(kpath, days10, cd91, w_b),
    }
    base, mm = res10["t7rl"]["cd91"], res10["t7m8"]["cd91"]
    res10["reference_pass_HI"] = bool(mm["all"]["cagr"] > base["all"]["cagr"] and mm["y16_20"]["cagr"] >= base["y16_20"]["cagr"]
                                      and mm["y21_25"]["cagr"] >= base["y21_25"]["cagr"]
                                      and all(mm[p]["mdd"] <= base[p]["mdd"] for p in ("all", "y16_20", "y21_25")))
    pd.DataFrame({"nav_cd91": adj_m, "nav_cash0": nav_m}).rename_axis("date").to_csv(OUT / "nav_10y_m8.csv", encoding="utf-8")
    print(f"2016~2025: 신호일 {len(dates)}개, T7-80-RL 다시 만든 NAV 상대 차이 {checks['base_10y_nav_rel_diff']:.1e}, "
          f"{time.time() - t:.0f}초", flush=True)

    # ---------------- (2) 2026 1/5~11/27 ----------------
    t = time.time()
    dates26 = signal_dates(tables["universe"], bm.index, h0, Y26.SIGNAL_END)
    sig26 = Y26.read_signals(SIG26, dates26)
    end_day = bm.index[bm.index <= Y26.PERF_END][-1]
    run_dates, lp = Y26.executed_and_last_period(bm.index, dates26, end_day)
    sig_run = sig26[sig26["date"].isin(pd.to_datetime(run_dates))].reset_index(drop=True)
    feats26 = feature_table(tables["prices"], bm, members_by_date(tables["universe"], run_dates), risk)
    m9_26 = m9_schedule(M9_26, run_dates[0], str(end_day.date()))
    snaps26 = build_snapshots(run_dates, t7rl.smooth_signals(sig_run), feats26, tables["universe"], tables["sector"],
                              inputs.bm_close, m9_26.cooldown_at, risk)
    px0, raw0, cd0 = t7rl.frozen_inputs(run_dir)
    cd_new = t7rl.cd91_from_fred_csv(Y26.FRED_DIR / f"{Y26.CD91_SERIES}.csv")
    cd = pd.concat([cd0, cd_new[cd_new.index > cd0.index.max()]]).sort_index()

    def engine26(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9_26.cooldowns, event_liquidations=m9_26.liquidations)

    def run26(es: list[float]):
        pos = t7rl.build_positions(snaps26, engine26(False), buffer, risk, es)
        eng = engine26(True)
        rp = replay(pos, run_dates, eng, lp)
        nav = rr.as_ns(rp.nav)
        cd_ext, filled = t7rl.extend_monthly(cd, nav.index[-1].to_period("M"))
        adj = rr.cd91_adjust(nav, rr.cash_fraction(eng.ledger), cd_ext)
        return pos, nav, adj, summary(rp, inputs.bm_close, pos), cd_ext, filled

    y26out = REPO / "explore" / "b09" / "runs" / "y2026"
    pb = pd.read_parquet(y26out / "positions" / "y_base.parquet")
    es_rl26 = pb.assign(date=pd.to_datetime(pb["date"])).groupby("date")["exposure"].first() \
        .reindex(pd.to_datetime(run_dates)).tolist()
    pos_b26, nav_b26, adj_b26, sm_b26, cd_ext, filled = run26(es_rl26)
    checks["base_2026_positions"] = Y26.positions_diff(pos_b26, pb)
    n0 = pd.read_csv(y26out / "nav_daily_cash0.csv", parse_dates=["date"]).set_index("date")["y_base"]
    n0.index = pd.DatetimeIndex(n0.index).as_unit("ns")
    first_fill = n0.index[0]
    checks["base_2026_nav_rel_diff"] = rr.rel_diff(nav_b26[nav_b26.index >= first_fill], n0)
    if not (checks["base_2026_positions"]["same"] and checks["base_2026_nav_rel_diff"] <= NAV_TOL_26):
        raise SystemExit(f"2026 T7-80-RL을 다시 만든 결과가 11/30 본 실행과 다르다: {checks['base_2026_positions']}, "
                         f"NAV {checks['base_2026_nav_rel_diff']}")
    es26, reb26 = m8_exposures(snaps26)
    pos_m26, nav_m26, adj_m26, sm_m26, _, _ = run26(es26)
    end = adj_m26.index[-1]
    st_m26 = Y26.stats(adj_m26, first_fill, end, cd_ext)
    st_b26 = Y26.stats(adj_b26, first_fill, end, cd_ext)
    if abs(st_b26["ret"] - json.loads((y26out / "y2026_judgment.json").read_text(encoding="utf-8"))["runs"]["y_base"]["ret"]) > 1e-12:
        raise SystemExit("2026 T7-80-RL 기간 수익률이 11/30 본 실행 결과와 다르다")

    def split(nav: pd.Series) -> dict:
        a = nav[(nav.index >= first_fill) & (nav.index <= pd.Timestamp(RALLY_END))]
        b = nav[nav.index >= pd.Timestamp(RALLY_END)]
        return {"rally_1_5_to_6_22": float(a.iloc[-1] / a.iloc[0] - 1), "crash_6_22_to_11_27": float(b.iloc[-1] / b.iloc[0] - 1)}

    w_m26 = 1.0 - Y26.target_cash_mean(pos_m26, run_dates)
    w_b26 = 1.0 - Y26.target_cash_mean(pb, run_dates)
    days26 = adj_m26.index[adj_m26.index >= first_fill]
    cd_k = t7rl.extend_monthly(cd, end.to_period("M"))[0]
    res26 = {
        "t7m8": {**{k: st_m26[k] for k in ("ret", "cagr", "mdd", "sharpe", "days", "start", "end")}, **split(adj_m26),
                 "monthly": st_m26["monthly"], "annual_turnover": float(sm_m26["annual_turnover"]), "mean_equity": w_m26,
                 "exposure": e_stats(reb26, run_dates),
                 "exposure_by_month": {int(mo): float(v) for mo, v in pd.Series(reb26, index=pd.to_datetime(run_dates[0::t7rl.EVERY]))
                                       .groupby(lambda d: d.month).mean().items()},
                 "official_cash0": {k: v for k, v in Y26.stats(nav_m26, first_fill, end, cd_ext).items() if k != "monthly"}},
        "t7rl": {**{k: st_b26[k] for k in ("ret", "cagr", "mdd", "sharpe")}, **split(adj_b26),
                 "annual_turnover": float(sm_b26["annual_turnover"]), "mean_equity": w_b26},
        "kospi_match_t7m8": kospi_match(kpath, days26, cd_k, w_m26),
        "kospi_match_t7rl": kospi_match(kpath, days26, cd_k, w_b26),
        "cd91_filled_months": filled,
    }
    Y26.write_positions(pos_m26, run_dates, OUT / "positions_2026_m8.parquet")
    pd.DataFrame({"nav_cd91": adj_m26[adj_m26.index >= first_fill], "nav_cash0": nav_m26[nav_m26.index >= first_fill]}) \
        .rename_axis("date").to_csv(OUT / "nav_2026_m8.csv", encoding="utf-8")
    print(f"2026: 실행 신호일 {len(run_dates)}개 (~{run_dates[-1]}), T7-80-RL 다시 만든 positions 같음 "
          f"{checks['base_2026_positions']['same']}, NAV 상대 차이 {checks['base_2026_nav_rel_diff']:.1e}, {time.time() - t:.0f}초", flush=True)

    out = {"design": "explore/b09/t7rl_m8.py 머리말 (실행 전 고정 11/30, 사후 탐색)", "track": TRACK,
           "cash": "CD 91일물 (표·화면). 현금 0은 official_cash0", "inputs": rec, "checks": checks,
           "y2016_2025": res10, "y2026": res26, "seconds": round(time.time() - t_all, 1)}
    (OUT / "m8_judgment.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    ledger_row({"event": "result", "id": "m8|t7m8", "cash": "cd91",
                "cagr_10y": mm["all"]["cagr"], "mdd_10y": mm["all"]["mdd"], "ret_2026": st_m26["ret"], "mdd_2026": st_m26["mdd"],
                "reference_pass_HI": res10["reference_pass_HI"]})

    pct = GATE.pct
    print("\n사후 탐색: T7 바구니 + M8 비중 (현금 = CD 91일물, 고르기 아님)")
    print("2016~2025 | CAGR·MDD·샤프 | 2016~2020 | 2021~2025 | 평균 주식 | 회전율")
    for k, name in (("t7rl", "T7-80-RL"), ("t7m8", "T7-80-M8")):
        r = res10[k]
        c = r["cd91"]
        print(f"  {name:9s} {pct(c['all']['cagr'])}·{c['all']['mdd']:.1%}·{c['all']['sharpe']:.2f} | "
              f"{pct(c['y16_20']['cagr'])}·{c['y16_20']['mdd']:.1%} | {pct(c['y21_25']['cagr'])}·{c['y21_25']['mdd']:.1%} | "
              f"{r['mean_equity']:.1%} | {r['annual_turnover']:.2f}")
    for k, name in (("kospi_match_t7rl", "코스피 종합 T7-80-RL 비중"), ("kospi_match_t7m8", "코스피 종합 T7-80-M8 비중")):
        r = res10[k]
        print(f"  {name} ({r['equity']:.1%}): {pct(r['cagr'])}·{r['mdd']:.1%}·{r['sharpe']:.2f}")
    print(f"  T7-80-M8 E: 평균 {res10['t7m8']['exposure']['mean']:.2f}, 하한 0.30 {res10['t7m8']['exposure']['at_floor_0_30']:.0%} "
          f"| 탐색 H·I 통과 조건 (참고): {'맞음' if res10['reference_pass_HI'] else '아님'}")
    print("2026 1/5~11/27 | 기간·MDD·샤프 | 상승기 1/5~6/22 | 하락기 6/22~11/27 | 평균 주식")
    for k, name in (("t7rl", "T7-80-RL"), ("t7m8", "T7-80-M8")):
        r = res26[k]
        print(f"  {name:9s} {pct(r['ret'])}·{r['mdd']:.1%}·{r['sharpe']:.2f} | {pct(r['rally_1_5_to_6_22'])} | "
              f"{pct(r['crash_6_22_to_11_27'])} | {r['mean_equity']:.1%}")
    for k, name in (("kospi_match_t7rl", "코스피 종합 T7-80-RL 비중"), ("kospi_match_t7m8", "코스피 종합 T7-80-M8 비중")):
        r = res26[k]
        print(f"  {name} ({r['equity']:.1%}): {pct(r['ret'])}·{r['mdd']:.1%}·{r['sharpe']:.2f}")
    print(f"  T7-80-M8 E: 평균 {res26['t7m8']['exposure']['mean']:.2f}, 하한 0.30 {res26['t7m8']['exposure']['at_floor_0_30']:.0%}"
          f" | {time.time() - t_all:.0f}초")
    return out


if __name__ == "__main__":
    main()
