r"""B-09 목표 실험 2: e_cap이 우연인지 확인하고 수익률 여유를 늘려 본다 (재학습 없음, 사후 탐색).

목표 (11/30 사용자): 1순위 하락 구간 생존, 2016~2026 전체에서 동일가중 코스피 100%보다 CAGR↑·MDD↓·샤프↑.
실험 1 (goal_e_rules.py): e_cap(T7-80 바구니, 리밸런싱 주 E = min(E_RL, E_M8))이 CAGR 5.320% vs 5.253%·MDD 15.1% vs 50.6%·
  샤프 0.385 vs 0.252로 통과했다. 수익률 차이가 연 +0.07%p뿐이라 조건이 조금만 달라도 뒤집힐 수 있다.
사용자 11/30: "실험 2 진행해줘" (B 제안: 비용 2배, 구간별, 규칙 주변값, 바구니 120·pair32 + 상한)

실행 전 고정 (11/30, 이 실험의 결과를 보기 전)
- 틀은 실험 1과 같다 (T7-80-RL과 같은 신호·M9·엔진, 2016~2025와 2026 1/5~11/27을 이음, 현금 CD 91일물, 기준 동일가중 코스피 100%).
- 판 (E_RL = 고정 RL E 경로, E_M8 = 그 신호일 M8 E_t, E는 리밸런싱 주(격주)에 정한다):
  e_cap      실험 1 e_cap을 다시 만든다 (실험 1 결과와 같아야 한다)
  e_cap_c2   e_cap, 비용 2배 (사전등록 costs.stress_multiplier = 2: 수수료·슬리피지·매도세 모두 2배)
  s_vt090    e_cap, M8 목표 변동성 × 0.9 (14.15%)
  s_vt110    e_cap, M8 목표 변동성 × 1.1 (17.30%)
  s_kospi    e_cap, M8 입력을 코스피 종합으로 (목표 변동성은 같은 방법으로 다시 맞춤: 2011~2015 20일 변동성 평균)
  w_cap      e_cap + 사이 주에도 상한: 주식 합이 그 주 E_M8을 넘으면 E_M8로 줄인다 (줄인 몫은 현금)
  w_cap_c2   w_cap, 비용 2배
  n_cap      보유 120 바구니(진입 ≤ 120, 청산 > 180, 최대 120, T7-120-RL과 같다) + e_cap 규칙
  n_cap_c2   n_cap, 비용 2배
  p_cap      급락 점수·표시만 PM pair32 (10년 20261119_PM_pair32_B_test, 2026 20261130_PM_pair32_2026, T7-80-RL-p32와 같다) + e_cap 규칙
  p_cap_c2   p_cap, 비용 2배
  rl_c2      T7-80-RL, 비용 2배 (참고)
- 확인 (다르면 멈춘다): T7-80-RL을 다시 만들어 10년 고정 NAV·2026 본 실행과 같다. 스냅샷 E가 market_state_table과 같다.
  사이 주 상한 함수에 상한 1을 주면 t7rl.build_positions와 같다. 상한 없는 보유 120·pair32 판이 10년 탐색 결과
  (boost b00_x60_n120, gate g_p32의 CAGR·MDD)와 2026 본 실행 positions(y_n120, y_p32)와 같다. e_cap이 실험 1과 같다.
- 지표: 전체(이음) CAGR·MDD·샤프와 세 조건 통과, 2016~2020·2021~2025·2026 각각 동일가중 코스피와의 비교, 하락 구간 3곳, 평균 주식 비중, 회전율.
- 판정 (미리 정함):
  - e_cap 규칙의 강건성 = s_vt090·s_vt110·s_kospi·w_cap이 모두 세 조건을 통과하는가. 비용 2배(e_cap_c2)는 따로 적는다.
  - 고르기 (이 탐색 안에서만): 후보 e_cap·w_cap·n_cap·p_cap 중 세 조건 통과 판. 그중 비용 2배 판도 통과한 것이 있으면 그것만 남긴다.
    그다음 전체 MDD가 가장 작은 판, 1%p 안이면 샤프가 높은 판.
- 한계: 2016~2026을 모두 본 뒤 정한 규칙과 판이다. 수치는 부풀어 있을 수 있고 12/1 이후 forward 자료로만 검증할 수 있다.
  DEC-38 발표 모델은 그대로 T7-80-RL이다.

실행 (저장소 루트, PowerShell, 창 1개, 약 3~4분. goal_screen.py·goal_e_rules.py 결과가 있어야 한다):
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\goal_robust.py
결과: explore/b09/runs/goal/ (robust.json, robust_nav.csv, ledger_goal.jsonl)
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
from src.portfolio.risk_layer import market_state_table, sigma_series  # noqa: E402
from src.portfolio.rl_data import build_snapshots  # noqa: E402
from src.portfolio.rl_fold_report import ENGINE_TABLES, m9_schedule  # noqa: E402


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ER = _sibling("goal_e_rules")
M8, Y26, GATE = ER.M8, ER.Y26, ER.GATE

RUNS = REPO / "explore" / "b09" / "runs"
OUT = RUNS / "goal"
LEDGER = OUT / "ledger_goal.jsonl"
TRACK = "목표 실험 2: e_cap 강건성·바구니 (사후 탐색, 2016~2026 전부 본 뒤)"
P32_10 = "20261119_PM_pair32_B_test"
P32_26 = "20261130_PM_pair32_2026"
N120 = 120
CANDIDATES = ("e_cap", "w_cap", "n_cap", "p_cap")
ROBUST = ("s_vt090", "s_vt110", "s_kospi", "w_cap")
TIE_MDD = 0.01
TOL = 1e-12
DESC = {
    "e_cap": "e_cap (실험 1 다시)", "e_cap_c2": "e_cap, 비용 2배", "s_vt090": "e_cap, 목표 변동성 ×0.9",
    "s_vt110": "e_cap, 목표 변동성 ×1.1", "s_kospi": "e_cap, M8 입력 코스피 종합", "w_cap": "e_cap + 사이 주 상한",
    "w_cap_c2": "w_cap, 비용 2배", "n_cap": "보유 120 + e_cap 규칙", "n_cap_c2": "n_cap, 비용 2배",
    "p_cap": "pair32 표시 + e_cap 규칙", "p_cap_c2": "p_cap, 비용 2배", "rl_c2": "T7-80-RL, 비용 2배 (참고)",
}


def ledger_row(row: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False, default=float) + "\n")


def build_positions_capped(snaps, engine, buffer, risk, exposures, caps, trade_every: int = t7rl.EVERY) -> pd.DataFrame:
    """t7rl.build_positions와 같다. 다만 사이 주에도 주식 합이 caps[i]를 넘으면 caps[i]로 줄인다 (줄인 몫은 현금).
    리밸런싱 주는 exposures[i](이미 상한이 들어간 E)를 그대로 쓴다. 상한 1이면 원래 함수와 같다 (실행 때 확인)."""
    if len(exposures) != len(snaps) or len(caps) != len(snaps):
        raise ValueError("exposures·caps와 신호일 수가 다르다")
    state, holdings, obs = engine.initial_state(), set(), {}
    frames = []
    for i, snap in enumerate(snaps):
        cooldown = snap.cooldown
        hold_week = trade_every > 1 and i % trade_every != 0 and i > 0
        if hold_week:
            w_raw = pd.Series(obs, dtype="float64")
            w_raw = w_raw[w_raw.index.isin(snap.tickers)]
        else:
            sig = pd.DataFrame({"ticker": snap.tickers, "rank": snap.rank, "crash_flag": snap.crash_flag.astype(np.int8)})
            w_raw = t7rl.buffer_rule_weights(holdings, sig, snap.tickers, snap.tickers[cooldown], buffer)
        w = np.zeros(len(snap.tickers))
        if len(w_raw):
            w[np.array([snap.index[t] for t in w_raw.index], dtype=np.int64)] = w_raw.to_numpy()
        e = float(exposures[i])
        blocked = snap.crash_flag | cooldown
        w = t7rl.risk_layer_weights(w, blocked, snap.sector_code, 1.0 if hold_week else e, risk, "full")
        if hold_week and float(w.sum()) > float(caps[i]) + TOL:
            w = w * (float(caps[i]) / float(w.sum()))
            e = min(e, float(caps[i]))
        cash = t7rl.check_invariants(w, snap.sector_code, risk, "full")
        targets = {str(snap.tickers[j]): float(w[j]) for j in np.flatnonzero(w > 0.0)}
        frames.append(t7rl.positions_frame(snap.date, targets, cash, "buffer", e, snap.regime_mc))
        if i + 1 < len(snaps):
            res = engine.run_period(state, targets, snap.date, snaps[i + 1].date)
            state = res.state
            obs = {t: float(v) for t, v in res.weights_obs.items() if v > 0.0}
            holdings = set(obs)
    return pd.concat(frames, ignore_index=True)


def m8_at(dates, close: pd.Series, params) -> list[float]:
    e = market_state_table(close, params)["exposure"].reindex(pd.to_datetime(list(dates)))
    if e.isna().any():
        raise ValueError("M8 E_t가 없는 신호일이 있다")
    return [float(x) for x in e]


def cap_rule(rl_reb: list[float], m8_all: list[float], n: int) -> list[float]:
    m8_reb = m8_all[0::t7rl.EVERY]
    return ER.rule_path(rl_reb, m8_reb, lambda a, b: min(a, b), n)[0]


def main() -> dict:
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    screen = json.loads((OUT / "screen.json").read_text(encoding="utf-8"))
    exp1 = json.loads((OUT / "e_rules.json").read_text(encoding="utf-8"))
    snav = pd.read_csv(OUT / "screen_nav.csv", parse_dates=["date"]).set_index("date")
    snav.index = pd.DatetimeIndex(snav.index).as_unit("ns")
    cfg = load_prereg(PREREG_PATH)
    h0, h1 = cfg["splits"]["holdout_signal_range"]
    run_date = Y26.today_kst()
    try:
        assert_outcome_dates_allowed([h0, h1], policy=t7rl.holdout_access_policy(cfg), allow_holdout=True, run_date=run_date)
    except GuardViolation as e:
        raise SystemExit(f"사전등록 개봉일이 {cfg['splits']['holdout_open_date']}라 2026 성과를 계산하지 않는다 ({e})") from e
    for k, desc in DESC.items():
        ledger_row({"event": "plan", "id": f"goal2|{k}", "track": TRACK, "change": desc, "candidate": k in CANDIDATES,
                    "why": "사용자 11/30 '실험 2 진행해줘': 실험 1 e_cap 통과가 얇아(+0.07%p) 강건성 확인과 수익률 여유 늘리기"})

    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    risk = RiskLayerParams.from_prereg(cfg)
    base_buf = BufferRuleParams.from_prereg(cfg)
    buf80 = t7rl.t7_buffer(base_buf)
    buf120 = replace(base_buf, enter_rank_max=N120, exit_rank_greater_than=N120 + t7rl.BAND, max_holdings=N120)
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    checks: dict = {}

    # ---- 2016~2025 틀 ----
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
    p32 = io.read_table("signals", run_id=P32_10)
    p32["date"] = pd.to_datetime(p32["date"])
    p32 = p32[p32["date"].isin(pd.to_datetime(dates))].reset_index(drop=True)
    snaps_p32 = GATE.variant_snaps(snaps, {d: g.set_index("ticker")[["crash_prob", "crash_flag"]] for d, g in p32.groupby("date")},
                                   "p32", 0.0)
    _, _, cd91 = t7rl.frozen_inputs(run_dir, verify=False)
    k200 = rr.as_ns(inputs.bm_close)
    cal = k200.index[k200.index <= pd.Timestamp(last_period[1])]
    fills10 = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in pd.to_datetime(dates)])

    def run10(sn, buf, es, caps=None, stress=False):
        def eng(ledger: bool):
            return build_engine(inputs, cfg, stress=stress, record_ledger=ledger, cooldowns=m9.cooldowns,
                                event_liquidations=m9.liquidations)
        pos = (t7rl.build_positions(sn, eng(False), buf, risk, es) if caps is None
               else build_positions_capped(sn, eng(False), buf, risk, es, caps))
        e = eng(True)
        rp = replay(pos, dates, e, last_period)
        nav = rr.as_ns(rp.nav)
        return pos, nav, rr.cd91_adjust(nav, rr.cash_fraction(e.ledger), cd91), summary(rp, inputs.bm_close, pos)

    rd = pd.read_csv(run_dir / "reference" / "wf_decisions.csv", parse_dates=["date"])
    rl10 = [float(x) for x in rd["exposure"]]
    es_rl10 = t7rl.expand(rl10, len(dates))
    m8_10 = [float(s.exposure) for s in snaps]
    checks["snap_e_vs_market_state_10y"] = float(np.max(np.abs(np.array(m8_at(dates, inputs.bm_close, risk)) - np.array(m8_10))))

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
    p32_26 = Y26.read_signals(P32_26, dates26)
    snaps26_p32 = Y26.p32_snaps(snaps26, p32_26)
    _, _, cd0 = t7rl.frozen_inputs(run_dir)
    cd_new = t7rl.cd91_from_fred_csv(Y26.FRED_DIR / f"{Y26.CD91_SERIES}.csv")
    cd_all = t7rl.extend_monthly(pd.concat([cd0, cd_new[cd_new.index > cd0.index.max()]]).sort_index(), pd.Period("2026-11", freq="M"))[0]

    def run26(sn, buf, es, caps=None, stress=False):
        def eng(ledger: bool):
            return build_engine(inputs, cfg, stress=stress, record_ledger=ledger, cooldowns=m9_26.cooldowns,
                                event_liquidations=m9_26.liquidations)
        pos = (t7rl.build_positions(sn, eng(False), buf, risk, es) if caps is None
               else build_positions_capped(sn, eng(False), buf, risk, es, caps))
        e = eng(True)
        rp = replay(pos, run_dates, e, lp)
        nav = rr.as_ns(rp.nav)
        return pos, nav, rr.cd91_adjust(nav, rr.cash_fraction(e.ledger), cd_all), summary(rp, inputs.bm_close, pos)

    y26out = RUNS / "y2026"
    pb = pd.read_parquet(y26out / "positions" / "y_base.parquet")
    es_rl26 = pb.assign(date=pd.to_datetime(pb["date"])).groupby("date")["exposure"].first().reindex(pd.to_datetime(run_dates)).tolist()
    rl26 = [float(x) for x in es_rl26[0::t7rl.EVERY]]
    m8_26 = [float(s.exposure) for s in snaps26]
    checks["snap_e_vs_market_state_2026"] = float(np.max(np.abs(np.array(m8_at(run_dates, inputs.bm_close, risk)) - np.array(m8_26))))
    if max(checks["snap_e_vs_market_state_10y"], checks["snap_e_vs_market_state_2026"]) > TOL:
        raise SystemExit(f"스냅샷 E가 market_state_table과 다르다: {checks}")

    # ---- 확인: T7-80-RL, 사이 주 상한 함수, 상한 없는 120·p32 ----
    _, nav_b, _, _ = run10(snaps, buf80, es_rl10)
    rn = pd.read_csv(run_dir / "reference" / "wf_nav.csv", parse_dates=["date"])
    checks["base_10y_nav_rel_diff"] = rr.rel_diff(nav_b, pd.Series(rn["nav_raw"].to_numpy(float), index=pd.DatetimeIndex(rn["date"]).as_unit("ns")))
    pos_b26, nav_b26, _, _ = run26(snaps26, buf80, es_rl26)
    n0 = pd.read_csv(y26out / "nav_daily_cash0.csv", parse_dates=["date"]).set_index("date")["y_base"]
    n0.index = pd.DatetimeIndex(n0.index).as_unit("ns")
    first26 = n0.index[0]
    checks["base_2026_nav_rel_diff"] = rr.rel_diff(nav_b26[nav_b26.index >= first26], n0)
    es_cap10 = cap_rule(rl10, m8_10, len(dates))
    es_cap26 = cap_rule(rl26, m8_26, len(run_dates))
    ones10, ones26 = [1.0] * len(dates), [1.0] * len(run_dates)

    def eng10(ledger=False):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    def eng26(ledger=False):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9_26.cooldowns, event_liquidations=m9_26.liquidations)

    checks["capped_builder_cap1_same_10y"] = Y26.positions_diff(build_positions_capped(snaps, eng10(), buf80, risk, es_cap10, ones10),
                                                                t7rl.build_positions(snaps, eng10(), buf80, risk, es_cap10))["same"]
    checks["capped_builder_cap1_same_2026"] = Y26.positions_diff(build_positions_capped(snaps26, eng26(), buf80, risk, es_cap26, ones26),
                                                                 t7rl.build_positions(snaps26, eng26(), buf80, risk, es_cap26))["same"]
    _, _, adj_n, _ = run10(snaps, buf120, es_rl10)
    _, _, adj_p, _ = run10(snaps_p32, buf80, es_rl10)
    bn = json.loads((RUNS / "boost" / "runs" / "b00_x60_n120.json").read_text(encoding="utf-8"))["cd91"]["all"]
    bp = json.loads((RUNS / "gate" / "runs" / "g_p32.json").read_text(encoding="utf-8"))["cd91"]["all"]
    mn, mp = GATE.metrics(adj_n, fills10, cd91)["all"], GATE.metrics(adj_p, fills10, cd91)["all"]
    checks["n120_10y_vs_boost"] = max(abs(mn["cagr"] - bn["cagr"]), abs(mn["mdd"] - bn["mdd"]))
    checks["p32_10y_vs_gate"] = max(abs(mp["cagr"] - bp["cagr"]), abs(mp["mdd"] - bp["mdd"]))
    pn26, _, _, _ = run26(snaps26, buf120, es_rl26)
    pp26, _, _, _ = run26(snaps26_p32, buf80, es_rl26)
    checks["n120_2026_positions_same"] = Y26.positions_diff(pn26, pd.read_parquet(y26out / "positions" / "y_n120.parquet"))["same"]
    checks["p32_2026_positions_same"] = Y26.positions_diff(pp26, pd.read_parquet(y26out / "positions" / "y_p32.parquet"))["same"]
    bad = [k for k, v in checks.items() if (isinstance(v, bool) and not v) or (isinstance(v, float) and v > M8.NAV_TOL_10Y)]
    if bad:
        raise SystemExit(f"확인 실패: {bad} {checks}")
    print(f"확인 통과 (T7-80-RL·사이 주 상한 함수·보유 120·pair32): {json.dumps(checks, ensure_ascii=False, default=float)}, "
          f"{time.time() - t_all:.0f}초", flush=True)

    # ---- 기준: 동일가중 코스피 ----
    ew = snav["동일가중 코스피 100%"]
    ew10, ew26 = ew[ew.index <= pd.Timestamp("2025-12-31")], ew[ew.index >= first26]
    B = ER.chain([ew10, ew26], cd_all)
    ew_sub = {"y16_20": GATE.metrics(ew10, fills10, cd91)["y16_20"], "y21_25": GATE.metrics(ew10, fills10, cd91)["y21_25"],
              "y2026": Y26.stats(ew26, first26, ew26.index[-1], cd_all)}
    crash_keys = list(screen["crash_windows"])

    # ---- 판 E 경로 ----
    kp = pd.read_parquet(Y26.kospi_file(None))
    kc = pd.Series(kp["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kp["date"])).as_unit("ns"))
    kc = kc.reindex(pd.DatetimeIndex(inputs.bm_close.index).as_unit("ns"))
    sg = sigma_series(kc.dropna(), risk)
    tgt_k = float(sg[(sg.index >= "2011-01-01") & (sg.index <= "2015-12-31")].mean())
    vt = risk.require_vol_target()
    alt = {"s_vt090": (inputs.bm_close, replace(risk, vol_target_annual=vt * 0.9)),
           "s_vt110": (inputs.bm_close, replace(risk, vol_target_annual=vt * 1.1)),
           "s_kospi": (kc.dropna(), replace(risk, vol_target_annual=tgt_k))}
    plan = {  # id: (스냅샷 10년, 스냅샷 2026, 바구니, E 10년, E 2026, 사이 주 상한 10년, 2026, 비용 2배)
        "e_cap": (snaps, snaps26, buf80, es_cap10, es_cap26, None, None, False),
        "e_cap_c2": (snaps, snaps26, buf80, es_cap10, es_cap26, None, None, True),
        "w_cap": (snaps, snaps26, buf80, es_cap10, es_cap26, m8_10, m8_26, False),
        "w_cap_c2": (snaps, snaps26, buf80, es_cap10, es_cap26, m8_10, m8_26, True),
        "n_cap": (snaps, snaps26, buf120, es_cap10, es_cap26, None, None, False),
        "n_cap_c2": (snaps, snaps26, buf120, es_cap10, es_cap26, None, None, True),
        "p_cap": (snaps_p32, snaps26_p32, buf80, es_cap10, es_cap26, None, None, False),
        "p_cap_c2": (snaps_p32, snaps26_p32, buf80, es_cap10, es_cap26, None, None, True),
        "rl_c2": (snaps, snaps26, buf80, es_rl10, es_rl26, None, None, True),
    }
    for k, (close, params) in alt.items():
        e10, e26 = m8_at(dates, close, params), m8_at(run_dates, close, params)
        plan[k] = (snaps, snaps26, buf80, cap_rule(rl10, e10, len(dates)), cap_rule(rl26, e26, len(run_dates)), None, None, False)

    runs, paths = {}, {}
    for k in DESC:
        t = time.time()
        sn10, sn26, buf, e10, e26, c10, c26, stress = plan[k]
        pos10, nav10, adj10, sm10 = run10(sn10, buf, e10, c10, stress)
        pos26, nav26, adj26, sm26 = run26(sn26, buf, e26, c26, stress)
        a26 = adj26[adj26.index >= first26]
        r = ER.chain([adj10, a26], cd_all)
        paths[k] = r.pop("path")
        m10 = GATE.metrics(adj10, fills10, cd91)
        s26 = Y26.stats(adj26, first26, adj26.index[-1], cd_all)
        sub = {"y16_20": m10["y16_20"], "y21_25": m10["y21_25"], "y2026": {m: s26[m] for m in ("ret", "cagr", "mdd", "sharpe")}}
        beats = {p: {m: (sub[p][m] < ew_sub[p][m]) if m == "mdd" else (sub[p][m] > ew_sub[p][m]) for m in ("cagr", "mdd", "sharpe")}
                 for p in sub}
        r.update({"desc": DESC[k], "candidate": k in CANDIDATES, "stress_costs": stress,
                  "pass": {"cagr": r["cagr"] > B["cagr"], "mdd": r["mdd"] < B["mdd"], "sharpe": r["sharpe"] > B["sharpe"]},
                  "cagr_margin_vs_ew": r["cagr"] - B["cagr"], "sub": sub, "beats_ew_sub": beats,
                  "crash": {key: float(paths[k].asof(pd.Timestamp(key.split(" ")[0].split("~")[1])) /
                                       paths[k].asof(pd.Timestamp(key.split(" ")[0].split("~")[0])) - 1) for key in crash_keys},
                  "equity": [1.0 - float(sm10["mean_cash"]), 1.0 - float(sm26["mean_cash"])],
                  "turnover": [float(sm10["annual_turnover"]), float(sm26["annual_turnover"])],
                  "seconds": round(time.time() - t, 1)})
        r["pass"]["all"] = all(r["pass"].values())
        runs[k] = r
        print(f"  {k:9s} 전체 CAGR {GATE.pct(r['cagr'])} (동일가중 대비 {r['cagr_margin_vs_ew'] * 100:+.2f}%p)·MDD {r['mdd']:.1%}·"
              f"샤프 {r['sharpe']:.2f} {'통과' if r['pass']['all'] else '미달'} ({r['seconds']:.0f}초)", flush=True)
    e1 = exp1["runs"]["e_cap"]
    checks["e_cap_vs_exp1"] = max(abs(runs["e_cap"][m] - e1[m]) for m in ("cagr", "mdd", "sharpe"))
    if checks["e_cap_vs_exp1"] > 1e-9:
        raise SystemExit(f"e_cap이 실험 1 결과와 다르다: {checks['e_cap_vs_exp1']}")

    robust = all(runs[k]["pass"]["all"] for k in ROBUST)
    passed = [k for k in CANDIDATES if runs[k]["pass"]["all"]]
    stressed = [k for k in passed if runs[f"{k}_c2"]["pass"]["all"]]
    pool = stressed or passed
    pick = None
    if pool:
        best = min(runs[k]["mdd"] for k in pool)
        pick = max([k for k in pool if runs[k]["mdd"] <= best + TIE_MDD], key=lambda k: runs[k]["sharpe"])
    out = {"design": "explore/b09/goal_robust.py 머리말 (실행 전 고정 11/30, 사후 탐색)", "track": TRACK,
           "inputs": {"run_date": run_date.isoformat(), "prereg_open_date": cfg["splits"]["holdout_open_date"],
                      "prereg_open_date_git_head": Y26.prereg_open_in_head(), "kospi_vol_target": tgt_k, "vol_target": vt},
           "checks": checks, "benchmark_ew100": {k: v for k, v in B.items() if k != "path"}, "benchmark_ew_sub": ew_sub,
           "runs": runs, "robust_rule": robust, "passed": passed, "passed_under_stress": stressed, "pick": pick,
           "seconds": round(time.time() - t_all, 1)}
    (OUT / "robust.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(paths).rename_axis("date").to_csv(OUT / "robust_nav.csv", encoding="utf-8")
    for k, r in runs.items():
        ledger_row({"event": "result", "id": f"goal2|{k}", "cagr": r["cagr"], "mdd": r["mdd"], "sharpe": r["sharpe"], "pass": r["pass"]["all"]})

    pct = GATE.pct
    print(f"\n기준 동일가중 코스피 100%: CAGR {pct(B['cagr'])}·MDD {B['mdd']:.1%}·샤프 {B['sharpe']:.2f} | "
          f"2016~2020 {pct(ew_sub['y16_20']['cagr'])}·{ew_sub['y16_20']['mdd']:.1%} | 2021~2025 {pct(ew_sub['y21_25']['cagr'])}·"
          f"{ew_sub['y21_25']['mdd']:.1%} | 2026 {pct(ew_sub['y2026']['ret'])}·{ew_sub['y2026']['mdd']:.1%}")
    print(f"  {'판':9s} {'CAGR':>7s} {'차이':>7s} {'MDD':>6s} {'샤프':>5s} | 2016~20 · 2021~25 · 2026 수익률 | 하락 구간 3곳 | 판정")
    for k, r in runs.items():
        s = r["sub"]
        cr = " / ".join(pct(v) for v in r["crash"].values())
        print(f"  {k:9s} {pct(r['cagr']):>7s} {r['cagr_margin_vs_ew'] * 100:+6.2f}p {r['mdd']:6.1%} {r['sharpe']:5.2f} | "
              f"{pct(s['y16_20']['cagr'])} · {pct(s['y21_25']['cagr'])} · {pct(s['y2026']['ret'])} | {cr} | "
              f"{'통과' if r['pass']['all'] else '미달(' + '/'.join(m for m in ('cagr', 'mdd', 'sharpe') if not r['pass'][m]) + ')'}")
    print(f"e_cap 규칙 강건성 (목표 변동성 ±10%·코스피 종합 입력·사이 주 상한 모두 통과): {'예' if robust else '아니오'}")
    print(f"통과 후보 {passed}, 비용 2배도 통과 {stressed}, 고른 판 (이 탐색 안): {pick or '없음'} | {time.time() - t_all:.0f}초")
    return out


if __name__ == "__main__":
    main()
