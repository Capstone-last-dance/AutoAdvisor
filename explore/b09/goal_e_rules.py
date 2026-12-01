r"""B-09 목표 실험 1: T7 바구니의 E 규칙 (재학습 없음, 사후 탐색).

목표 (11/30 사용자): 1순위는 하락 구간에서 살아남기. 2016~2026 전체에서 동일가중 코스피보다 수익률이 높고, MDD가 작고, 샤프가 높은 모델.
점검 (goal_screen.py, 2016-01-11 ~ 2026-11-27 이음, CD 91일물): 조건을 다 맞춘 판이 없다.
  동일가중 코스피 100%: CAGR +5.3%·MDD 50.6%·샤프 0.25. T7-80-RL: +4.6%·25.3%·0.26 (수익률만 미달).
  하락 구간(동일가중 고점 → 저점) T7-80-RL: 2018-05~2020-03 −13.9% (동일가중 −50.6%), 2021-07~2022-10 −10.3% (−32.0%),
  2026-04~11 −20.1% (−31.6%). 10년 동안 주식 비중이 평균 40%라 수익률이 낮고, 2026에는 변동성이 극단인데 E를 0.57로 들고 갔다.

실행 전 고정 (11/30, 이 실험의 결과를 보기 전)
- 바구니·신호·M9·엔진·비용은 T7-80-RL 그대로다 (t7rl_m8.py와 같은 틀). 바꾸는 것은 리밸런싱 주의 E뿐이다.
  E_RL = 고정 RL E 경로 (10년 reference/wf_decisions.csv, 2026은 11/30 본 실행 y_base의 E). RL 관측은 바구니 가격이라
  E를 바꿔도 RL 결정은 그대로다. E_M8 = 그 신호일의 M8 E_t (사전등록 risk_layer full). E는 1을 넘지 않는다.
- 판:
  e_cap    E = min(E_RL, E_M8)                 RL 비중에 M8 상한
  e_k125   E = min(E_M8, 1.25 × E_RL)           RL 비중을 1.25배로 늘리고 M8 상한
  e_k150   E = min(E_M8, 1.50 × E_RL)
  e_k200   E = min(E_M8, 2.00 × E_RL)
  d_k150   E = min(1, 1.50 × E_RL)              늘리기만 하고 상한 없음 (진단용, 고르지 않음)
  참고 (엔진 밖, 비용 없음, 고르지 않음): 코스피 종합 × E_M8 + 현금, 동일가중 코스피 × E_M8 + 현금
  (매주 그 신호일 E_M8을 다음 거래일부터 적용)
- 조건 (goal_screen과 같은 식): 2016-01-11 ~ 2026-11-27 이음, 현금 CD 91일물. 동일가중 코스피 100%보다
  CAGR↑, MDD↓, 샤프↑. 같은 평균 주식 비중의 동일가중 코스피 + 현금과의 비교와 하락 구간 3곳의 수익률도 같이 낸다.
- 고르기 (이 탐색 안에서만): 조건을 모두 맞춘 판 중 전체 MDD가 가장 작은 판 (1순위 하락 구간 생존). 1%p 안이면 샤프가 높은 판.
- 확인: 같은 코드로 T7-80-RL을 다시 만들어 10년 고정 NAV, 2026 본 실행과 맞댄다 (t7rl_m8.py와 같다). 다르면 멈춘다.
- 한계: 2016~2026을 전부 본 뒤 정한 규칙과 배수다. 수치는 부풀어 있을 수 있고, 12/1 이후 forward 자료로만 검증할 수 있다.
  DEC-38 발표 모델은 그대로 T7-80-RL이다. 바꾸려면 PM·팀 결정과 '결과 보고 바꿈' 표시가 필요하다.

실행 (저장소 루트, PowerShell, 창 1개, 약 2~3분. 먼저 goal_screen.py 결과가 있어야 한다):
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\goal_e_rules.py
  2026 부분은 사전등록 개봉일 가드를 지난다 (configs/prereg.yaml splits.holdout_open_date가 오늘 이전이어야 한다).
결과: explore/b09/runs/goal/ (e_rules.json, e_rules_nav.csv, ledger_goal.jsonl)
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
from src.portfolio.rl_data import build_snapshots  # noqa: E402
from src.portfolio.rl_fold_report import ENGINE_TABLES, m9_schedule  # noqa: E402


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M8 = _sibling("t7rl_m8")
Y26, GATE = M8.Y26, M8.GATE

RUNS = REPO / "explore" / "b09" / "runs"
OUT = RUNS / "goal"
LEDGER = OUT / "ledger_goal.jsonl"
TRACK = "목표 실험 1: T7 바구니 E 규칙 (사후 탐색, 2016~2026 전부 본 뒤)"
RULES = {  # id: (설명, 고를 수 있음, 규칙)
    "e_cap": ("E = min(E_RL, E_M8)", True, lambda rl, m8: min(rl, m8)),
    "e_k125": ("E = min(E_M8, 1.25 × E_RL)", True, lambda rl, m8: min(m8, 1.25 * rl, 1.0)),
    "e_k150": ("E = min(E_M8, 1.50 × E_RL)", True, lambda rl, m8: min(m8, 1.50 * rl, 1.0)),
    "e_k200": ("E = min(E_M8, 2.00 × E_RL)", True, lambda rl, m8: min(m8, 2.00 * rl, 1.0)),
    "d_k150": ("E = min(1, 1.50 × E_RL) (진단용)", False, lambda rl, m8: min(1.0, 1.50 * rl)),
}
TIE_MDD = 0.01


def ledger_row(row: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False, default=float) + "\n")


def rule_path(rl_reb: list[float], m8_reb: list[float], fn, n: int) -> tuple[list[float], list[float]]:
    if len(rl_reb) != len(m8_reb):
        raise ValueError("E_RL과 E_M8의 리밸런싱 주 수가 다르다")
    reb = [float(fn(a, b)) for a, b in zip(rl_reb, m8_reb)]
    if not all(0.0 < e <= 1.0 for e in reb):
        raise ValueError("규칙 E가 (0, 1] 밖이다")
    return t7rl.expand(reb, n), reb


def chain(segs: list[pd.Series], cd: pd.Series) -> dict:
    """구간 NAV를 각각 첫 값 1로 맞춰 이어 붙인 지표 (goal_screen.metrics와 같은 식)."""
    parts, level, ex, n = [], 1.0, [], 0
    for s in segs:
        s = s / s.iloc[0]
        parts.append(s * level)
        level = float(parts[-1].iloc[-1])
        ex.append(s.pct_change().to_numpy()[1:] - t7rl.cash_daily(s.index, cd)[1:])
        n += len(s) - 1
    path = pd.concat(parts)
    path = path[~path.index.duplicated(keep="last")]
    ex = np.concatenate(ex)
    cum = float(level - 1.0)
    return {"cum": cum, "cagr": (1.0 + cum) ** (252 / n) - 1.0, "mdd": float((1 - path / path.cummax()).max()),
            "sharpe": float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)), "days": n, "path": path}


def overlay(level: pd.Series, e_by_signal: pd.Series, fills: pd.DatetimeIndex, cd: pd.Series) -> pd.Series:
    """지수 NAV에 매주 E를 씌운다: 체결일(신호일 다음 거래일)부터 다음 체결일까지 그 E, 나머지는 CD 91일물. 비용 없음."""
    days = level.index
    e_day = pd.Series(e_by_signal.to_numpy(), index=fills).reindex(days, method="ffill").shift(1).fillna(0.0)
    r = level.pct_change().fillna(0.0).to_numpy()
    rc = t7rl.cash_daily(days, cd)
    return pd.Series(np.cumprod(1.0 + e_day.to_numpy() * r + (1.0 - e_day.to_numpy()) * rc), index=days)


def main() -> dict:
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    screen = json.loads((OUT / "screen.json").read_text(encoding="utf-8"))
    snav = pd.read_csv(OUT / "screen_nav.csv", parse_dates=["date"]).set_index("date")
    snav.index = pd.DatetimeIndex(snav.index).as_unit("ns")
    cfg = load_prereg(PREREG_PATH)
    h0, h1 = cfg["splits"]["holdout_signal_range"]
    run_date = Y26.today_kst()
    try:
        assert_outcome_dates_allowed([h0, h1], policy=t7rl.holdout_access_policy(cfg), allow_holdout=True, run_date=run_date)
    except GuardViolation as e:
        raise SystemExit(f"사전등록 개봉일이 {cfg['splits']['holdout_open_date']}라 2026 성과를 계산하지 않는다 ({e})") from e
    for k, (desc, eligible, _) in RULES.items():
        ledger_row({"event": "plan", "id": f"goal|{k}", "track": TRACK, "change": desc, "eligible": eligible,
                    "why": "사용자 11/30 목표: 하락 구간 생존 1순위, 2016~2026 동일가중 코스피보다 CAGR↑·MDD↓·샤프↑. 기존 판 통과 없음"})

    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    risk = RiskLayerParams.from_prereg(cfg)
    buffer = t7rl.t7_buffer(BufferRuleParams.from_prereg(cfg))
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    checks: dict = {}

    # ---- 2016~2025 틀 (t7rl_m8와 같다) ----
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
    _, _, cd91 = t7rl.frozen_inputs(run_dir, verify=False)
    k200 = rr.as_ns(inputs.bm_close)
    cal = k200.index[k200.index <= pd.Timestamp(last_period[1])]
    fills10 = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in pd.to_datetime(dates)])

    def engine10(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    def run10(es):
        pos = t7rl.build_positions(snaps, engine10(False), buffer, risk, es)
        eng = engine10(True)
        rp = replay(pos, dates, eng, last_period)
        nav = rr.as_ns(rp.nav)
        return nav, rr.cd91_adjust(nav, rr.cash_fraction(eng.ledger), cd91), summary(rp, inputs.bm_close, pos)

    rd = pd.read_csv(run_dir / "reference" / "wf_decisions.csv", parse_dates=["date"])
    rl10 = [float(x) for x in rd["exposure"]]
    m8_10 = [float(snaps[i].exposure) for i in range(0, len(snaps), t7rl.EVERY)]
    nav_b, adj_b, sm_b = run10(t7rl.expand(rl10, len(dates)))
    rn = pd.read_csv(run_dir / "reference" / "wf_nav.csv", parse_dates=["date"])
    checks["base_10y_nav_rel_diff"] = rr.rel_diff(nav_b, pd.Series(rn["nav_raw"].to_numpy(float), index=pd.DatetimeIndex(rn["date"]).as_unit("ns")))
    if not checks["base_10y_nav_rel_diff"] <= M8.NAV_TOL_10Y:
        raise SystemExit(f"2016~2025 T7-80-RL을 다시 만든 NAV가 고정 기록과 다르다: {checks['base_10y_nav_rel_diff']}")
    print(f"2016~2025 틀: 신호일 {len(dates)}개, T7-80-RL 다시 만든 NAV 차이 {checks['base_10y_nav_rel_diff']:.1e}, "
          f"{time.time() - t_all:.0f}초", flush=True)

    # ---- 2026 틀 (t7rl_m8와 같다) ----
    dates26 = signal_dates(tables["universe"], bm.index, h0, Y26.SIGNAL_END)
    sig26 = Y26.read_signals(M8.SIG26, dates26)
    end_day = bm.index[bm.index <= Y26.PERF_END][-1]
    run_dates, lp = Y26.executed_and_last_period(bm.index, dates26, end_day)
    sig_run = sig26[sig26["date"].isin(pd.to_datetime(run_dates))].reset_index(drop=True)
    feats26 = feature_table(tables["prices"], bm, members_by_date(tables["universe"], run_dates), risk)
    m9_26 = m9_schedule(M8.M9_26, run_dates[0], str(end_day.date()))
    snaps26 = build_snapshots(run_dates, t7rl.smooth_signals(sig_run), feats26, tables["universe"], tables["sector"],
                              inputs.bm_close, m9_26.cooldown_at, risk)
    _, _, cd0 = t7rl.frozen_inputs(run_dir)
    cd_new = t7rl.cd91_from_fred_csv(Y26.FRED_DIR / f"{Y26.CD91_SERIES}.csv")
    cd = pd.concat([cd0, cd_new[cd_new.index > cd0.index.max()]]).sort_index()
    cd_all = t7rl.extend_monthly(cd, pd.Period("2026-11", freq="M"))[0]

    def engine26(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9_26.cooldowns, event_liquidations=m9_26.liquidations)

    def run26(es):
        pos = t7rl.build_positions(snaps26, engine26(False), buffer, risk, es)
        eng = engine26(True)
        rp = replay(pos, run_dates, eng, lp)
        nav = rr.as_ns(rp.nav)
        return nav, rr.cd91_adjust(nav, rr.cash_fraction(eng.ledger), cd_all), summary(rp, inputs.bm_close, pos)

    y26out = RUNS / "y2026"
    pb = pd.read_parquet(y26out / "positions" / "y_base.parquet")
    rl26_all = pb.assign(date=pd.to_datetime(pb["date"])).groupby("date")["exposure"].first().reindex(pd.to_datetime(run_dates)).tolist()
    rl26 = [float(x) for x in rl26_all[0::t7rl.EVERY]]
    m8_26 = [float(snaps26[i].exposure) for i in range(0, len(snaps26), t7rl.EVERY)]
    nav_b26, adj_b26, sm_b26 = run26(rl26_all)
    n0 = pd.read_csv(y26out / "nav_daily_cash0.csv", parse_dates=["date"]).set_index("date")["y_base"]
    n0.index = pd.DatetimeIndex(n0.index).as_unit("ns")
    first26 = n0.index[0]
    checks["base_2026_nav_rel_diff"] = rr.rel_diff(nav_b26[nav_b26.index >= first26], n0)
    if not checks["base_2026_nav_rel_diff"] <= M8.NAV_TOL_26:
        raise SystemExit(f"2026 T7-80-RL을 다시 만든 NAV가 11/30 본 실행과 다르다: {checks['base_2026_nav_rel_diff']}")

    # ---- 기준: 동일가중 코스피 (goal_screen 경로를 구간으로 나눔) ----
    ew = snav["동일가중 코스피 100%"]
    ew10, ew26 = ew[ew.index <= pd.Timestamp("2025-12-31")], ew[ew.index >= first26]
    if not (ew10.index.equals(adj_b.index) and ew26.index.equals(adj_b26[adj_b26.index >= first26].index)):
        raise SystemExit("동일가중 코스피 날짜가 바구니 NAV 날짜와 다르다")
    B = chain([ew10, ew26], cd_all)
    if abs(B["cagr"] - screen["benchmark"]["cagr"]) > 1e-12:
        raise SystemExit("동일가중 코스피 지표가 goal_screen 결과와 다르다")
    crash_keys = list(screen["crash_windows"])

    def windows(path: pd.Series) -> dict:
        out = {}
        for key in crash_keys:
            a, b = (pd.Timestamp(x) for x in key.split(" ")[0].split("~"))
            out[key] = float(path.asof(b) / path.asof(a) - 1)
        return out

    def report(name: str, segs, eq: tuple[float, float], extra: dict) -> dict:
        r = chain(segs, cd_all)
        same = chain([GATE_mix(ew10, eq[0]), GATE_mix(ew26, eq[1])], cd_all)
        row = {k: v for k, v in r.items() if k != "path"} | {"equity": list(eq), "crash": windows(r["path"]), **extra}
        row["pass"] = {"cagr": r["cagr"] > B["cagr"], "mdd": r["mdd"] < B["mdd"], "sharpe": r["sharpe"] > B["sharpe"]}
        row["pass"]["all"] = all(row["pass"].values())
        row["vs_same_equity_ew"] = {k: same[k] for k in ("cagr", "mdd", "sharpe")}
        paths[name] = r["path"]
        return row

    def GATE_mix(nav: pd.Series, w: float) -> pd.Series:
        r = nav.pct_change().fillna(0.0).to_numpy()
        rc = t7rl.cash_daily(nav.index, cd_all)
        return pd.Series(np.cumprod(1.0 + w * r + (1.0 - w) * rc), index=nav.index)

    paths: dict[str, pd.Series] = {}
    runs: dict[str, dict] = {}
    eq_b = (1.0 - float(sm_b["mean_cash"]), 1.0 - float(sm_b26["mean_cash"]))
    runs["t7rl"] = report("t7rl", [adj_b, adj_b26[adj_b26.index >= first26]], eq_b,
                          {"desc": "T7-80-RL (기준, E = E_RL)", "eligible": False,
                           "exposure_mean": [float(np.mean(rl10)), float(np.mean(rl26))],
                           "turnover": [float(sm_b["annual_turnover"]), float(sm_b26["annual_turnover"])]})
    for k, (desc, eligible, fn) in RULES.items():
        t = time.time()
        es10, reb10 = rule_path(rl10, m8_10, fn, len(dates))
        es26, reb26 = rule_path(rl26, m8_26, fn, len(run_dates))
        nav10, adj10, sm10 = run10(es10)
        nav26, adj26, sm26 = run26(es26)
        eq = (1.0 - float(sm10["mean_cash"]), 1.0 - float(sm26["mean_cash"]))
        runs[k] = report(k, [adj10, adj26[adj26.index >= first26]], eq,
                         {"desc": desc, "eligible": eligible, "exposure_mean": [float(np.mean(reb10)), float(np.mean(reb26))],
                          "turnover": [float(sm10["annual_turnover"]), float(sm26["annual_turnover"])],
                          "y2016_2025": GATE.metrics(adj10, fills10, cd91)["all"],
                          "y2026": {m: v for m, v in Y26.stats(adj26, first26, adj26.index[-1], cd_all).items() if m != "monthly"}})
        r = runs[k]
        print(f"  {k}: 전체 CAGR {GATE.pct(r['cagr'])}·MDD {r['mdd']:.1%}·샤프 {r['sharpe']:.2f} ({time.time() - t:.0f}초)", flush=True)

    # 참고: 지수에 E_M8만 씌운 판 (엔진 밖, 비용 없음)
    kp = pd.read_parquet(Y26.kospi_file(None))
    kc = pd.Series(kp["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kp["date"])).as_unit("ns"))
    fills26 = pd.DatetimeIndex([bm.index[bm.index > pd.Timestamp(d)][0] for d in run_dates]).as_unit("ns")
    e10 = pd.Series([float(s.exposure) for s in snaps], index=pd.to_datetime(dates))
    e26 = pd.Series([float(s.exposure) for s in snaps26], index=pd.to_datetime(run_dates))
    for name, lev10, lev26 in (("ref_kospi_m8", kc.reindex(ew10.index), kc.reindex(ew26.index)), ("ref_ew_m8", ew10, ew26)):
        s10 = overlay(lev10, e10, fills10, cd_all)
        s26 = overlay(lev26, e26, fills26, cd_all)
        runs[name] = report(name, [s10, s26], (float(e10.mean()), float(e26.mean())),
                            {"desc": "코스피 종합 × E_M8 + 현금 (참고, 비용 없음)" if name == "ref_kospi_m8" else
                             "동일가중 코스피 × E_M8 + 현금 (참고, 비용 없음)", "eligible": False})

    ok = [k for k, r in runs.items() if r.get("eligible") and r["pass"]["all"]]
    pick = None
    if ok:
        best = min(runs[k]["mdd"] for k in ok)
        near = [k for k in ok if runs[k]["mdd"] <= best + TIE_MDD]
        pick = max(near, key=lambda k: runs[k]["sharpe"])
    out = {"design": "explore/b09/goal_e_rules.py 머리말 (실행 전 고정 11/30, 사후 탐색)", "track": TRACK,
           "inputs": {"run_date": run_date.isoformat(), "prereg_open_date": cfg["splits"]["holdout_open_date"],
                      "prereg_open_date_git_head": Y26.prereg_open_in_head()},
           "checks": checks, "benchmark_ew100": {k: v for k, v in B.items() if k != "path"}, "runs": runs,
           "passed": ok, "pick": pick, "seconds": round(time.time() - t_all, 1)}
    (OUT / "e_rules.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(paths).rename_axis("date").to_csv(OUT / "e_rules_nav.csv", encoding="utf-8")
    for k, r in runs.items():
        ledger_row({"event": "result", "id": f"goal|{k}", "cagr": r["cagr"], "mdd": r["mdd"], "sharpe": r["sharpe"], "pass": r["pass"]["all"]})

    pct = GATE.pct
    print(f"\n2016-01-11 ~ 2026-11-27 이음 (현금 CD 91일물). 기준 동일가중 코스피 100%: CAGR {pct(B['cagr'])}·MDD {B['mdd']:.1%}·샤프 {B['sharpe']:.2f}")
    print(f"  {'판':8s} {'CAGR':>7s} {'MDD':>6s} {'샤프':>5s} | 10년·2026 주식 비중 | 하락 구간 3곳 | 판정")
    for k, r in runs.items():
        cr = " / ".join(pct(v) for v in r["crash"].values())
        fail = "/".join(m for m in ("cagr", "mdd", "sharpe") if not r["pass"][m])
        mark = ("통과" if r["pass"]["all"] else f"미달({fail})") + ("" if r.get("eligible") else " · 고르지 않음")
        print(f"  {k:8s} {pct(r['cagr']):>7s} {r['mdd']:6.1%} {r['sharpe']:5.2f} | {r['equity'][0]:.0%}·{r['equity'][1]:.0%} | {cr} | {mark}")
    print(f"고른 판 (이 탐색 안): {pick or '없음'} | {time.time() - t_all:.0f}초")
    return out


if __name__ == "__main__":
    main()
