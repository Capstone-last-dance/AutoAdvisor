r"""B-09 목표 실험 3: 비용 2배에서도 통과하는 판 찾기 — 보유 120 + 사이 주 상한 + 회전율 줄이기 (재학습 없음, 사후 탐색).

목표 (11/30 사용자): 1순위 하락 구간 생존, 2016~2026 전체에서 동일가중 코스피 100%보다 CAGR↑·MDD↓·샤프↑.
실험 2 (goal_robust.py): 비용 1배에서는 상한 판 넷이 통과했다 (w_cap +0.18%p, n_cap +0.43%p). 비용 2배에서는 모두 수익률이
  1.0~1.5%p 모자랐고, M8 입력을 코스피 종합으로 바꾼 e_cap도 −0.04%p 미달이었다. 회전율이 연 약 3.5배(비용 약 1.5%/년)다.
사용자 11/30: "실험 3 진행해줘" (B 제안: 보유 120 + 사이 주 상한, 회전율 줄이기, 비용 2배 통과를 조건으로)

실행 전 고정 (11/30, 이 실험의 결과를 보기 전)
- 틀은 실험 1·2와 같다 (신호·M9·엔진, 2016~2025와 2026 1/5~11/27 이음, 현금 CD 91일물, 기준 동일가중 코스피 100%).
  리밸런싱 주에 E = min(E_RL, E_M8)을 정하고 (E_RL은 그 주의 고정 RL E), 모든 판에 사이 주 상한을 건다
  (사이 주에 주식 합이 그 주 E_M8을 넘으면 E_M8로 줄이고 줄인 몫은 현금).
- 판 (바구니 · 리밸런싱 간격):
  nw_cap    보유 120 (진입 ≤ 120, 청산 > 180, 최대 120) · 2주   실험 2 n_cap + 사이 주 상한
  nxw_cap   보유 120, 청산 > 220 · 2주                         청산을 늦춰 회전율 줄이기
  n4w_cap   보유 120, 청산 > 180 · 4주                         리밸런싱(종목·E)을 4주마다
  nx4w_cap  보유 120, 청산 > 220 · 4주                         둘 다
  w4_cap    보유 80 (진입 ≤ 80, 청산 > 140) · 4주              실험 2 w_cap을 4주마다로 (비교)
  판마다 세 번 잰다: c1 비용 1배, c2 비용 2배 (사전등록 stress_multiplier), kospi M8 입력 코스피 종합 (비용 1배, 목표 변동성
  2011~2015 20일 변동성 평균 = 14.65%).
- 확인 (다르면 멈춘다): T7-80-RL 10년·2026 재현, 실험 2 n_cap 재현, 상한 1을 준 사이 주 상한 함수 = t7rl.build_positions (2주·4주),
  2주 E 규칙 = 실험 2의 cap_rule.
- 판정 (미리 정함): 합격 = c1과 c2 모두에서 세 조건(동일가중 코스피 100%보다 CAGR↑·MDD↓·샤프↑) 통과.
  고르기 (이 탐색 안에서만) = 합격 판 중 kospi에서도 통과한 판이 있으면 그것만 남기고, c1 전체 MDD가 가장 작은 판,
  1%p 안이면 c1 샤프가 높은 판. 합격 판이 없으면 고르지 않고, c2에서 수익률이 가장 덜 모자란 판을 적는다.
- 한계: 같은 2016~2026 자료로 세 번째 고르는 것이라 결과가 부풀 위험이 더 크다. 12/1 이후 forward 자료로만 검증할 수 있다.
  DEC-38 발표 모델은 그대로 T7-80-RL이다.

실행 (저장소 루트, PowerShell, 창 1개, 약 3~4분. goal_screen·goal_e_rules·goal_robust 결과가 있어야 한다):
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\goal_turnover.py
결과: explore/b09/runs/goal/ (turnover.json, turnover_nav.csv, ledger_goal.jsonl)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import replace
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
from src.portfolio.risk_layer import sigma_series  # noqa: E402
from src.portfolio.rl_data import build_snapshots  # noqa: E402
from src.portfolio.rl_fold_report import ENGINE_TABLES, m9_schedule  # noqa: E402


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GR = _sibling("goal_robust")
ER, M8, Y26, GATE = GR.ER, GR.M8, GR.Y26, GR.GATE

RUNS = REPO / "explore" / "b09" / "runs"
OUT = RUNS / "goal"
LEDGER = OUT / "ledger_goal.jsonl"
TRACK = "목표 실험 3: 보유 120·사이 주 상한·회전율 줄이기 (사후 탐색, 2016~2026 전부 본 뒤)"
VARIANTS = {  # id: (설명, 보유 수, 청산 기준(rank >), 리밸런싱 간격(신호일 수))
    "nw_cap": ("보유 120 · 청산 > 180 · 2주", 120, 180, 2),
    "nxw_cap": ("보유 120 · 청산 > 220 · 2주", 120, 220, 2),
    "n4w_cap": ("보유 120 · 청산 > 180 · 4주", 120, 180, 4),
    "nx4w_cap": ("보유 120 · 청산 > 220 · 4주", 120, 220, 4),
    "w4_cap": ("보유 80 · 청산 > 140 · 4주", 80, 140, 4),
}
MODES = {"c1": "비용 1배", "c2": "비용 2배", "kospi": "M8 입력 코스피 종합 (비용 1배)"}
TIE_MDD = 0.01


def ledger_row(row: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False, default=float) + "\n")


def cadence_e(es_rl_week, m8_week, every: int) -> list[float]:
    """리밸런싱 주(0, every, 2·every, …번째 신호일)에 E = min(E_RL, E_M8)을 정하고 사이 주는 그 값을 기록한다."""
    if len(es_rl_week) != len(m8_week):
        raise ValueError("E_RL과 E_M8의 신호일 수가 다르다")
    out = [min(float(es_rl_week[i - i % every]), float(m8_week[i - i % every])) for i in range(len(es_rl_week))]
    if not all(0.0 < e <= 1.0 for e in out):
        raise ValueError("E가 (0, 1] 밖이다")
    return out


def main() -> dict:
    t_all = time.time()
    screen = json.loads((OUT / "screen.json").read_text(encoding="utf-8"))
    exp2 = json.loads((OUT / "robust.json").read_text(encoding="utf-8"))
    snav = pd.read_csv(OUT / "screen_nav.csv", parse_dates=["date"]).set_index("date")
    snav.index = pd.DatetimeIndex(snav.index).as_unit("ns")
    cfg = load_prereg(PREREG_PATH)
    h0, h1 = cfg["splits"]["holdout_signal_range"]
    run_date = Y26.today_kst()
    try:
        assert_outcome_dates_allowed([h0, h1], policy=t7rl.holdout_access_policy(cfg), allow_holdout=True, run_date=run_date)
    except GuardViolation as e:
        raise SystemExit(f"사전등록 개봉일이 {cfg['splits']['holdout_open_date']}라 2026 성과를 계산하지 않는다 ({e})") from e
    for k, (desc, *_r) in VARIANTS.items():
        ledger_row({"event": "plan", "id": f"goal3|{k}", "track": TRACK, "change": desc, "modes": list(MODES),
                    "why": "사용자 11/30 '실험 3 진행해줘': 비용 2배에서도 동일가중 코스피보다 CAGR↑·MDD↓·샤프↑인 판 찾기"})

    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    risk = RiskLayerParams.from_prereg(cfg)
    base_buf = BufferRuleParams.from_prereg(cfg)
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    checks: dict = {}

    # ---- 2016~2025 틀 (실험 2와 같다) ----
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

    def run10(buf, es, caps=None, stress=False, every=t7rl.EVERY):
        def eng(ledger: bool):
            return build_engine(inputs, cfg, stress=stress, record_ledger=ledger, cooldowns=m9.cooldowns,
                                event_liquidations=m9.liquidations)
        pos = (t7rl.build_positions(snaps, eng(False), buf, risk, es, trade_every=every) if caps is None
               else GR.build_positions_capped(snaps, eng(False), buf, risk, es, caps, trade_every=every))
        e = eng(True)
        rp = replay(pos, dates, e, last_period)
        nav = rr.as_ns(rp.nav)
        return pos, nav, rr.cd91_adjust(nav, rr.cash_fraction(e.ledger), cd91), summary(rp, inputs.bm_close, pos)

    rd = pd.read_csv(run_dir / "reference" / "wf_decisions.csv", parse_dates=["date"])
    rl10 = [float(x) for x in rd["exposure"]]
    es_rl10 = t7rl.expand(rl10, len(dates))
    m8_10 = [float(s.exposure) for s in snaps]

    # ---- 2026 틀 ----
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
    cd_all = t7rl.extend_monthly(pd.concat([cd0, cd_new[cd_new.index > cd0.index.max()]]).sort_index(), pd.Period("2026-11", freq="M"))[0]

    def run26(buf, es, caps=None, stress=False, every=t7rl.EVERY):
        def eng(ledger: bool):
            return build_engine(inputs, cfg, stress=stress, record_ledger=ledger, cooldowns=m9_26.cooldowns,
                                event_liquidations=m9_26.liquidations)
        pos = (t7rl.build_positions(snaps26, eng(False), buf, risk, es, trade_every=every) if caps is None
               else GR.build_positions_capped(snaps26, eng(False), buf, risk, es, caps, trade_every=every))
        e = eng(True)
        rp = replay(pos, run_dates, e, lp)
        nav = rr.as_ns(rp.nav)
        return pos, nav, rr.cd91_adjust(nav, rr.cash_fraction(e.ledger), cd_all), summary(rp, inputs.bm_close, pos)

    y26out = RUNS / "y2026"
    pb = pd.read_parquet(y26out / "positions" / "y_base.parquet")
    es_rl26 = [float(x) for x in pb.assign(date=pd.to_datetime(pb["date"])).groupby("date")["exposure"].first()
               .reindex(pd.to_datetime(run_dates))]
    m8_26 = [float(s.exposure) for s in snaps26]

    # ---- 확인 ----
    buf80 = t7rl.t7_buffer(base_buf)
    buf120 = replace(base_buf, enter_rank_max=120, exit_rank_greater_than=180, max_holdings=120)
    _, nav_b, _, _ = run10(buf80, es_rl10)
    rn = pd.read_csv(run_dir / "reference" / "wf_nav.csv", parse_dates=["date"])
    checks["base_10y_nav_rel_diff"] = rr.rel_diff(nav_b, pd.Series(rn["nav_raw"].to_numpy(float), index=pd.DatetimeIndex(rn["date"]).as_unit("ns")))
    _, nav_b26, _, _ = run26(buf80, es_rl26)
    n0 = pd.read_csv(y26out / "nav_daily_cash0.csv", parse_dates=["date"]).set_index("date")["y_base"]
    n0.index = pd.DatetimeIndex(n0.index).as_unit("ns")
    first26 = n0.index[0]
    checks["base_2026_nav_rel_diff"] = rr.rel_diff(nav_b26[nav_b26.index >= first26], n0)
    checks["cadence2_equals_cap_rule"] = (cadence_e(es_rl10, m8_10, 2) == GR.cap_rule(rl10, m8_10, len(dates))
                                          and cadence_e(es_rl26, m8_26, 2) == GR.cap_rule(es_rl26[0::t7rl.EVERY], m8_26, len(run_dates)))

    def eng10():
        return build_engine(inputs, cfg, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    for every in (2, 4):
        es = cadence_e(es_rl10, m8_10, every)
        a = GR.build_positions_capped(snaps, eng10(), buf120, risk, es, [1.0] * len(dates), trade_every=every)
        b = t7rl.build_positions(snaps, eng10(), buf120, risk, es, trade_every=every)
        checks[f"capped_builder_cap1_same_every{every}"] = Y26.positions_diff(a, b)["same"]
    _, _, adj_n, _ = run10(buf120, cadence_e(es_rl10, m8_10, 2))
    _, _, adj_n26, _ = run26(buf120, cadence_e(es_rl26, m8_26, 2))
    rn_ = ER.chain([adj_n, adj_n26[adj_n26.index >= first26]], cd_all)
    checks["n_cap_vs_exp2"] = max(abs(rn_[m] - exp2["runs"]["n_cap"][m]) for m in ("cagr", "mdd", "sharpe"))
    bad = [k for k, v in checks.items() if (isinstance(v, bool) and not v) or (isinstance(v, float) and v > M8.NAV_TOL_10Y)]
    if bad:
        raise SystemExit(f"확인 실패: {bad} {checks}")
    print(f"확인 통과: {json.dumps(checks, ensure_ascii=False, default=float)}, {time.time() - t_all:.0f}초", flush=True)

    # ---- 기준·코스피 종합 입력 ----
    ew = snav["동일가중 코스피 100%"]
    ew10, ew26 = ew[ew.index <= pd.Timestamp("2025-12-31")], ew[ew.index >= first26]
    B = ER.chain([ew10, ew26], cd_all)
    ew_sub = {"y16_20": GATE.metrics(ew10, fills10, cd91)["y16_20"], "y21_25": GATE.metrics(ew10, fills10, cd91)["y21_25"],
              "y2026": Y26.stats(ew26, first26, ew26.index[-1], cd_all)}
    crash_keys = list(screen["crash_windows"])
    kp = pd.read_parquet(Y26.kospi_file(None))
    kc = pd.Series(kp["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kp["date"])).as_unit("ns"))
    kc = kc.reindex(pd.DatetimeIndex(inputs.bm_close.index).as_unit("ns")).dropna()
    sg = sigma_series(kc, risk)
    tgt_k = float(sg[(sg.index >= "2011-01-01") & (sg.index <= "2015-12-31")].mean())
    rk = replace(risk, vol_target_annual=tgt_k)
    m8k_10, m8k_26 = GR.m8_at(dates, kc, rk), GR.m8_at(run_dates, kc, rk)

    runs, paths = {}, {}
    for v, (desc, nh, exit_gt, every) in VARIANTS.items():
        buf = replace(base_buf, enter_rank_max=nh, exit_rank_greater_than=exit_gt, max_holdings=nh)
        for mode in MODES:
            t = time.time()
            e10_m8, e26_m8 = (m8k_10, m8k_26) if mode == "kospi" else (m8_10, m8_26)
            es10, es26 = cadence_e(es_rl10, e10_m8, every), cadence_e(es_rl26, e26_m8, every)
            stress = mode == "c2"
            pos10, nav10, adj10, sm10 = run10(buf, es10, e10_m8, stress, every)
            pos26, nav26, adj26, sm26 = run26(buf, es26, e26_m8, stress, every)
            a26 = adj26[adj26.index >= first26]
            r = ER.chain([adj10, a26], cd_all)
            key = f"{v}|{mode}"
            paths[key] = r.pop("path")
            m10 = GATE.metrics(adj10, fills10, cd91)
            s26 = Y26.stats(adj26, first26, adj26.index[-1], cd_all)
            sub = {"y16_20": m10["y16_20"], "y21_25": m10["y21_25"], "y2026": {m: s26[m] for m in ("ret", "cagr", "mdd", "sharpe")}}
            r.update({"variant": v, "mode": mode, "desc": f"{desc} · {MODES[mode]}",
                      "pass": {"cagr": r["cagr"] > B["cagr"], "mdd": r["mdd"] < B["mdd"], "sharpe": r["sharpe"] > B["sharpe"]},
                      "cagr_margin_vs_ew": r["cagr"] - B["cagr"], "sub": sub,
                      "beats_ew_sub": {p: {m: (sub[p][m] < ew_sub[p][m]) if m == "mdd" else (sub[p][m] > ew_sub[p][m])
                                           for m in ("cagr", "mdd", "sharpe")} for p in sub},
                      "crash": {ck: float(paths[key].asof(pd.Timestamp(ck.split(" ")[0].split("~")[1])) /
                                          paths[key].asof(pd.Timestamp(ck.split(" ")[0].split("~")[0])) - 1) for ck in crash_keys},
                      "equity": [1.0 - float(sm10["mean_cash"]), 1.0 - float(sm26["mean_cash"])],
                      "turnover": [float(sm10["annual_turnover"]), float(sm26["annual_turnover"])],
                      "seconds": round(time.time() - t, 1)})
            r["pass"]["all"] = all(r["pass"].values())
            runs[key] = r
            print(f"  {key:15s} 전체 CAGR {GATE.pct(r['cagr'])} ({r['cagr_margin_vs_ew'] * 100:+.2f}%p)·MDD {r['mdd']:.1%}·"
                  f"샤프 {r['sharpe']:.2f} 회전율 {r['turnover'][0]:.2f} {'통과' if r['pass']['all'] else '미달'} ({r['seconds']:.0f}초)",
                  flush=True)

    ok = [v for v in VARIANTS if runs[f"{v}|c1"]["pass"]["all"] and runs[f"{v}|c2"]["pass"]["all"]]
    okk = [v for v in ok if runs[f"{v}|kospi"]["pass"]["all"]]
    pool = okk or ok
    pick = None
    if pool:
        best = min(runs[f"{v}|c1"]["mdd"] for v in pool)
        pick = max([v for v in pool if runs[f"{v}|c1"]["mdd"] <= best + TIE_MDD], key=lambda v: runs[f"{v}|c1"]["sharpe"])
    closest = max(VARIANTS, key=lambda v: runs[f"{v}|c2"]["cagr_margin_vs_ew"])
    out = {"design": "explore/b09/goal_turnover.py 머리말 (실행 전 고정 11/30, 사후 탐색)", "track": TRACK,
           "inputs": {"run_date": run_date.isoformat(), "prereg_open_date": cfg["splits"]["holdout_open_date"],
                      "prereg_open_date_git_head": Y26.prereg_open_in_head(), "kospi_vol_target": tgt_k},
           "checks": checks, "benchmark_ew100": {k: v for k, v in B.items() if k != "path"}, "benchmark_ew_sub": ew_sub,
           "runs": runs, "passed_c1_c2": ok, "passed_all_three": okk, "pick": pick, "closest_under_c2": closest,
           "seconds": round(time.time() - t_all, 1)}
    (OUT / "turnover.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(paths).rename_axis("date").to_csv(OUT / "turnover_nav.csv", encoding="utf-8")
    for k, r in runs.items():
        ledger_row({"event": "result", "id": f"goal3|{k}", "cagr": r["cagr"], "mdd": r["mdd"], "sharpe": r["sharpe"], "pass": r["pass"]["all"]})

    pct = GATE.pct
    print(f"\n기준 동일가중 코스피 100%: CAGR {pct(B['cagr'])}·MDD {B['mdd']:.1%}·샤프 {B['sharpe']:.2f}")
    print(f"  {'판':9s} | 비용 1배 CAGR(차이)·MDD·샤프 | 비용 2배 CAGR(차이)·MDD·샤프 | 코스피 입력 차이 | 회전율 10년 | 하락 구간 3곳 (비용 1배)")
    for v in VARIANTS:
        c1, c2, kk = runs[f"{v}|c1"], runs[f"{v}|c2"], runs[f"{v}|kospi"]
        cr = " / ".join(pct(x) for x in c1["crash"].values())
        print(f"  {v:9s} | {pct(c1['cagr'])}({c1['cagr_margin_vs_ew'] * 100:+.2f})·{c1['mdd']:.1%}·{c1['sharpe']:.2f} "
              f"{'O' if c1['pass']['all'] else 'x'} | {pct(c2['cagr'])}({c2['cagr_margin_vs_ew'] * 100:+.2f})·{c2['mdd']:.1%}·"
              f"{c2['sharpe']:.2f} {'O' if c2['pass']['all'] else 'x'} | {kk['cagr_margin_vs_ew'] * 100:+.2f} "
              f"{'O' if kk['pass']['all'] else 'x'} | {c1['turnover'][0]:.2f} | {cr}")
    print(f"비용 1·2배 합격 {ok}, 코스피 입력도 통과 {okk}, 고른 판 (이 탐색 안): {pick or '없음'}, "
          f"비용 2배에서 가장 가까운 판 {closest} | {time.time() - t_all:.0f}초")
    return out


if __name__ == "__main__":
    main()
