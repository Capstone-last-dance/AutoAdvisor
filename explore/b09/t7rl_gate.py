r"""B-09 탐색 I: T7-80-RL 바구니 안에서 급락 점수 쓰기 (재학습 없음).

사용자 (11/24): "A의 급락 모델 코드 보고 개선 실험 진행하면 어떨까?" → B 제안(모델 대신 바구니 규칙) → "그래 진행하자"

배경 (성과를 보지 않은 사전 확인, 11/24)
- 그 주 4주 평균 순위 80위 안 후보 중 급락 표시는 A v7 0.80%(주당 0.6개), PM pair32 1.38%(1.1개)뿐이다.
  급락 모델은 U_t 전체의 상위 10%를 표시하는데, 대부분 A 순위 모델이 이미 낮게 매긴 종목이다.
  11/19에도 pair32를 이전 B 모델에 넣었을 때 거의 바뀌지 않았다 (b09_explore 14절). 그래서 급락 모델 자체보다
  바구니 안에서 급락 점수를 쓰는 규칙을 바꿔 본다.

실행 전 고정 (11/24, 결과를 보기 전)
- 정책·E: 고정 파일 reports/20261120_B_t7rl의 walk-forward E 경로(reference/wf_decisions.csv) 그대로다.
  RL 관측(고정 바구니 가격)도 그대로다. 바꾸는 것은 종목별 급락 표시(crash_flag)뿐이다.
  표시가 하는 일은 지금과 같다: 표시 종목은 새로 사지 않고, 들고 있으면 그 주에 0%로 판다 (사이 주 포함).
  판 몫은 다른 종목에 다시 나누지 않고 현금으로 둔다.
- 판 7개:
  g_base    기준 = T7-80-RL (A v7 `20261117_A_wfnews`, U_t 상위 10% 표시)
  g_off     표시 끔. 진단용(지금 급락 모델이 T7-80-RL에 주는 효과)이다. 사전등록 M8 Step 1을 빼는 것이라 고르지 않는다
  g_p32     점수만 PM pair32 (`20261119_PM_pair32_B_test`, U_t 상위 10% 표시, SHA-256 50e3a8…)
  g_v7b10   A v7 표시 + 바구니 후보(그 주 4주 평균 순위 ≤ 140) 안 A v7 crash_prob 상위 ceil(10% × 후보 수)
  g_v7b20   같은 규칙, 20%
  g_p32b10  pair32 표시 + 바구니 후보 안 pair32 crash_prob 상위 10%
  g_p32b20  같은 규칙, 20%
  바구니 안 순서: crash_prob 큰 순, 같으면 순위가 나쁜 순, 그다음 종목코드 순.
- 지표: 현금 = CD 91일물 (t7rl_report.cd91_adjust, 엔진 일별 현금 비중). CAGR·MDD·샤프·누적 수익률.
  샤프 = 일간 (수익 − CD 91일물) 평균 ÷ 표준편차 × √252. 화면과 표는 CD 91일물만 보인다. 현금 0 값은 JSON official_cash0에만 둔다.
- 통과: 기준 대비 (a) 2016~2025 CAGR이 높고 (b) 2016~2020·2021~2025 CAGR이 낮지 않고
  (c) 2016~2025·2016~2020·2021~2025 MDD가 모두 크지 않다 (탐색 H와 같다).
- 고르기: g_off를 뺀 통과 판 중 2016~2025 CAGR 최고. 0.05%p 안이면 바꾼 것이 적은 판(점수 교체 1, 바구니 규칙 1).
  통과한 판이 없으면 T7-80-RL 그대로다.
- 해석 (미리 정함):
  - g_off와 g_base의 차이 = 지금 급락 모델이 T7-80-RL에 주는 효과.
  - A v7 점수 판(g_v7b*)을 고르면 판정 모델은 바꾸지 않는다. A의 홀드아웃 신호에 그대로 쓸 수 있으므로,
    12/11 개봉 전에 PM 승인을 받으면 홀드아웃 보조 비교로 넣는다.
  - pair32 판을 고르면 2026 점수를 PM이 따로 만들어야 한다. pair32는 2016~2025 결과를 보고 고른 PM 탐색 판이라 더 부풀어 있을 수 있다.
- 한계: 2016~2025는 이미 본 구간이다 (33절부터 판 35개 남짓, 탐색 H 11판 뒤 6판 추가). 고른 판은 사후 선택이다.
  판정은 12/11 홀드아웃 한 번이다. 2026 자료는 읽지 않는다.

실행 (저장소 루트, main 체크아웃, PowerShell, 창 1개, 약 2분. main의 src/portfolio/t7rl.py를 쓴다):
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\t7rl_gate.py
  (--check: 입력·표시만 확인하고 성과는 계산하지 않는다)
결과: explore/b09/runs/gate/ (gate_runs.csv, gate_judgment.json, ledger_gate.jsonl).
끊기면 같은 명령을 다시 돌린다. 끝난 판은 runs/gate/runs/{id}.json에서 읽고 건너뛴다.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import io  # noqa: E402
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

OUT = REPO / "explore" / "b09" / "runs" / "gate"
RUNS = OUT / "runs"
LEDGER = OUT / "ledger_gate.jsonl"
P32_RUN = "20261119_PM_pair32_B_test"
P32_SHA = "50e3a822be32f809aeb2c61aaa3f25da16500874779a97fc694a04a5769456c6"
CAND = t7rl.N + t7rl.BAND  # 바구니 후보 = 그 주 4주 평균 순위 ≤ 140 (보유 종목의 청산 경계)
# id: (점수, 바구니 안 비율, 바꾼 것 수, 설명)
VARIANTS = {
    "g_base": ("v7", 0.0, 0, "기준 T7-80-RL: A v7 U_t 상위 10% 표시"),
    "g_off": (None, 0.0, 1, "표시 끔 (진단용, 고르지 않음)"),
    "g_p32": ("p32", 0.0, 1, "점수만 PM pair32, U_t 상위 10% 표시"),
    "g_v7b10": ("v7", 0.10, 1, "A v7 표시 + 바구니 후보 안 A v7 상위 10%"),
    "g_v7b20": ("v7", 0.20, 1, "A v7 표시 + 바구니 후보 안 A v7 상위 20%"),
    "g_p32b10": ("p32", 0.10, 2, "pair32 표시 + 바구니 후보 안 pair32 상위 10%"),
    "g_p32b20": ("p32", 0.20, 2, "pair32 표시 + 바구니 후보 안 pair32 상위 20%"),
}
BASE = "g_base"
DIAGNOSTIC = {"g_off"}
TIE = 0.0005
NAV_TOL = 1e-12
SHOW = ("all", "y16_20", "y21_25", "y24_25")


def ledger_row(row: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False, default=float) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def basket_top(rank: np.ndarray, prob: np.ndarray, tickers: np.ndarray, frac: float) -> np.ndarray:
    """후보(rank ≤ CAND) 중 prob 상위 ceil(frac × 후보 수)개 표시 (prob 큰 순, 같으면 rank 나쁜 순, 그다음 종목코드 순)."""
    out = np.zeros(len(rank), dtype=bool)
    cand = np.flatnonzero(rank <= CAND)
    k = math.ceil(round(frac * len(cand), 9))
    if k <= 0:
        return out
    order = sorted(cand, key=lambda j: (-prob[j], -int(rank[j]), str(tickers[j])))
    out[np.asarray(order[:k], dtype=np.int64)] = True
    return out


def variant_snaps(snaps: list, p32: dict, score: str | None, frac: float) -> list:
    """snaps의 crash_prob·crash_flag만 바꾼 스냅샷. 다른 값(순위·쿨다운·업종)은 그대로다."""
    out = []
    for s in snaps:
        if score is None:
            prob, flag = s.crash_prob.copy(), np.zeros(len(s.tickers), dtype=bool)
        elif score == "v7":
            prob, flag = s.crash_prob.copy(), s.crash_flag.copy()
        else:
            g = p32[pd.Timestamp(s.date)].reindex(s.tickers)
            if g.isna().any().any():
                raise ValueError(f"{s.date}: pair32에 없는 U_t 종목이 있다")
            prob = g["crash_prob"].to_numpy(dtype=np.float64)
            flag = g["crash_flag"].to_numpy() == 1
        if frac > 0.0:
            flag = flag | basket_top(s.rank, prob, s.tickers, frac)
        out.append(replace(s, crash_prob=prob, crash_flag=flag))
    return out


def flag_counts(snaps: list) -> dict[str, float]:
    in80 = [int((s.crash_flag & (s.rank <= t7rl.N)).sum()) for s in snaps]
    in140 = [int((s.crash_flag & (s.rank <= CAND)).sum()) for s in snaps]
    tot = [int(s.crash_flag.sum()) for s in snaps]
    return {"per_week_rank80": float(np.mean(in80)), "per_week_rank140": float(np.mean(in140)),
            "per_week_all": float(np.mean(tot))}


def metrics(nav: pd.Series, fills: pd.DatetimeIndex, cd91: pd.Series) -> dict[str, dict[str, float]]:
    out = {}
    for p, (y0, y1) in rr.PERIODS.items():
        cagr, mdd = rr.period_stats(nav, y0, y1, fills)
        start = fills[fills.year == y0][0]
        s = nav[(nav.index >= start) & (nav.index.year <= y1)]
        s = s / s.iloc[0]
        r = s.pct_change().to_numpy()[1:]
        ex = r - t7rl.cash_daily(s.index, cd91)[1:]
        out[p] = {"cagr": cagr, "mdd": mdd, "cum": float(s.iloc[-1] - 1.0),
                  "sharpe": float(ex.mean() / ex.std(ddof=1) * math.sqrt(252))}
    return out


def yearly(nav: pd.Series, first_fill: pd.Timestamp) -> dict[int, float]:
    yl = nav.groupby(nav.index.year).last()
    out = {int(y): float(v) for y, v in (yl / yl.shift(1) - 1).items() if y >= 2017}
    out[2016] = float(nav[nav.index.year == 2016].iloc[-1] / nav[nav.index >= first_fill].iloc[0] - 1)
    return dict(sorted(out.items()))


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%".replace("+-", "−")


def main(check_only: bool = False) -> dict:
    t_all = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    planned = set()
    if LEDGER.exists():
        planned = {json.loads(s).get("id") for s in LEDGER.read_text(encoding="utf-8").splitlines() if '"plan"' in s}
    for k, (score, frac, nch, desc) in VARIANTS.items():
        if f"gate|{k}" not in planned:
            ledger_row({"event": "plan", "id": f"gate|{k}", "track": "I 바구니 안 급락 점수 (37절 후보)", "change": desc,
                        "why": "사용자 11/24: 급락 모델 개선 실험. 바구니 80 중 급락 표시가 주당 0.6개뿐이라 바구니 규칙을 바꿔 본다. "
                               "재학습 없음, 고정 E 경로"})

    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    p32_path = io.ROOT / io._relative_path("signals", None, P32_RUN)
    checks: dict = {"pair32_sha256_ok": sha256(p32_path) == P32_SHA}
    if not checks["pair32_sha256_ok"]:
        raise RuntimeError(f"pair32 신호 지문이 PM 묶음과 다르다: {p32_path}")

    cfg = load_prereg(PREREG_PATH)
    risk = RiskLayerParams.from_prereg(cfg)
    buffer = t7rl.t7_buffer(BufferRuleParams.from_prereg(cfg))
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    all_dates = signal_dates(tables["universe"], bm.index, FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE)
    dates = [d for d in all_dates if int(d[:4]) in rr.YEARS]
    keep = pd.to_datetime(dates)
    sig = io.read_table("signals", run_id=rr.SIG_RUN)
    sig["date"] = pd.to_datetime(sig["date"])
    sig = sig[sig["date"].isin(keep)].reset_index(drop=True)
    p32 = io.read_table("signals", run_id=P32_RUN)
    p32["date"] = pd.to_datetime(p32["date"])
    p32 = p32[p32["date"].isin(keep)].reset_index(drop=True)
    # pair32는 A v7과 종목·순위가 같고 급락 열만 다르다 (11/19 확인을 다시 한다)
    a = sig.sort_values(["date", "ticker"]).reset_index(drop=True)
    b = p32.sort_values(["date", "ticker"]).reset_index(drop=True)
    checks["pair32_same_keys_rank"] = bool(len(a) == len(b) and (a[["date", "ticker", "rank"]].equals(b[["date", "ticker", "rank"]]))
                                           and np.array_equal(a["rank_score"].to_numpy(), b["rank_score"].to_numpy()))
    if not checks["pair32_same_keys_rank"]:
        raise RuntimeError("pair32와 A v7의 종목·순위가 다르다")
    checks["pair32_changed_flags"] = int((a["crash_flag"].to_numpy() != b["crash_flag"].to_numpy()).sum())
    p32_by_date = {d: g.set_index("ticker")[["crash_prob", "crash_flag"]] for d, g in p32.groupby("date")}

    members = members_by_date(tables["universe"], dates)
    feats = feature_table(tables["prices"], bm, members, risk)
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    m9 = m9_schedule(rr.M9_RUN, all_dates[0], all_dates[-1])
    last_period = period_end(inputs.bm_close.index, dates[-1], rr.YEARS[-1])
    snaps = build_snapshots(dates, t7rl.smooth_signals(sig), feats, tables["universe"], tables["sector"], inputs.bm_close,
                            m9.cooldown_at, risk)
    print(f"입력 읽음: 신호일 {len(dates)}개 ({dates[0]}~{dates[-1]}), {time.time() - t_all:.0f}초", flush=True)

    vs = {k: variant_snaps(snaps, p32_by_date, score, frac) for k, (score, frac, _, _) in VARIANTS.items()}
    checks["base_flags_equal_signals"] = all(np.array_equal(x.crash_flag, s.crash_flag) for x, s in zip(vs[BASE], snaps))
    if not checks["base_flags_equal_signals"]:
        raise RuntimeError("기준 판 표시가 A v7 신호와 다르다")
    counts = {k: flag_counts(v) for k, v in vs.items()}
    for k, c in counts.items():
        print(f"  {k}: 주당 표시 순위 ≤ 80 {c['per_week_rank80']:.1f}개, ≤ 140 {c['per_week_rank140']:.1f}개, "
              f"전체 {c['per_week_all']:.1f}개", flush=True)
    if check_only:
        print("확인만 했다 (성과 계산 안 함): " + json.dumps(checks, ensure_ascii=False))
        return {"checks": checks, "flag_counts": counts}

    rd = pd.read_csv(run_dir / "reference" / "wf_decisions.csv", parse_dates=["date"])
    es = t7rl.expand(rd["exposure"].tolist(), len(dates))
    px, raw, cd91 = t7rl.frozen_inputs(run_dir, verify=False)
    k200 = rr.as_ns(inputs.bm_close)
    cal = k200.index[k200.index <= pd.Timestamp(last_period[1])]
    fills = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in pd.to_datetime(dates)])

    def engine(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    def execute(name: str) -> dict:
        cache = RUNS / f"{name}.json"
        if cache.exists():
            print(f"  {name}: 끝난 판, 건너뜀", flush=True)
            return json.loads(cache.read_text(encoding="utf-8"))
        t = time.time()
        pos = t7rl.build_positions(vs[name], engine(False), buffer, risk, es)
        eng = engine(True)
        rp = replay(pos, dates, eng, last_period)
        nav = rr.as_ns(rp.nav)
        sm = summary(rp, inputs.bm_close, pos)
        adj = rr.cd91_adjust(nav, rr.cash_fraction(eng.ledger), cd91)
        held = pos[pos["ticker"] != CASH].groupby("date").size()
        res = {"cd91": metrics(adj, fills, cd91), "yearly_cd91": yearly(adj, fills[0]),
               "official_cash0": {p: dict(zip(("cagr", "mdd"), rr.period_stats(nav, y0, y1, fills)))
                                  for p, (y0, y1) in rr.PERIODS.items()},
               "annual_turnover": float(sm["annual_turnover"]), "mean_cash": float(sm["mean_cash"]),
               "mean_holdings": float(held.mean()), "seconds": round(time.time() - t, 1)}
        if name == BASE:
            rn = pd.read_csv(run_dir / "reference" / "wf_nav.csv", parse_dates=["date"])
            frozen = pd.Series(rn["nav_raw"].to_numpy(float), index=pd.DatetimeIndex(rn["date"]).as_unit("ns"))
            res["base_nav_rel_diff"] = rr.rel_diff(nav, frozen)
            if not res["base_nav_rel_diff"] <= NAV_TOL:
                raise RuntimeError(f"기준 판 NAV가 고정 기록과 다르다: {res['base_nav_rel_diff']}")
        cache.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        m = res["cd91"]["all"]
        print(f"  {name}: 2016~2025 CAGR {pct(m['cagr'])}·MDD {m['mdd']:.1%}·샤프 {m['sharpe']:.2f}·누적 {pct(m['cum'])}, "
              f"회전율 {res['annual_turnover']:.2f} (CD 91일물, {res['seconds']:.0f}초)", flush=True)
        return res

    runs: dict[str, dict] = {}
    for k, (score, frac, nch, desc) in VARIANTS.items():
        r = execute(k)
        r.update({"score": score, "basket_frac": frac, "n_changed": nch, "desc": desc, **counts[k]})
        runs[k] = r

    base = runs[BASE]["cd91"]
    ok = []
    for k, r in runs.items():
        c = r["cd91"]
        r["pass"] = bool(k != BASE and c["all"]["cagr"] > base["all"]["cagr"]
                         and c["y16_20"]["cagr"] >= base["y16_20"]["cagr"] and c["y21_25"]["cagr"] >= base["y21_25"]["cagr"]
                         and all(c[p]["mdd"] <= base[p]["mdd"] for p in ("all", "y16_20", "y21_25")))
        if r["pass"] and k not in DIAGNOSTIC:
            ok.append(k)
    pick = BASE
    if ok:
        best = max(runs[k]["cd91"]["all"]["cagr"] for k in ok)
        near = [k for k in ok if runs[k]["cd91"]["all"]["cagr"] >= best - TIE]
        pick = min(near, key=lambda k: (runs[k]["n_changed"], -runs[k]["cd91"]["all"]["cagr"]))

    rows = []
    for k, r in runs.items():
        row = {"id": k, "score": r["score"], "basket_frac": r["basket_frac"]}
        for p in SHOW:
            for m in ("cagr", "mdd", "sharpe", "cum"):
                row[f"{m}_{p}"] = r["cd91"][p][m]
        row.update({"per_week_rank80": r["per_week_rank80"], "per_week_rank140": r["per_week_rank140"],
                    "mean_holdings": r["mean_holdings"], "turnover": r["annual_turnover"], "mean_cash": r["mean_cash"],
                    "pass": r["pass"]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "gate_runs.csv", index=False, encoding="utf-8-sig")
    out = {"design": "explore/b09/t7rl_gate.py 머리말 (실행 전 고정 11/24)",
           "cash": "CD 91일물 (표·화면). 공식 현금 0은 runs[*].official_cash0",
           "checks": checks | {"base_nav_rel_diff": runs[BASE].get("base_nav_rel_diff")},
           "base": BASE, "pick": pick, "passed": ok, "diagnostic": sorted(DIAGNOSTIC), "runs": runs,
           "seconds": round(time.time() - t_all, 1)}
    (OUT / "gate_judgment.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k, r in runs.items():
        ledger_row({"event": "result", "id": f"gate|{k}", "cash": "cd91",
                    **{f"{m}_{p}": r["cd91"][p][m] for p in SHOW for m in ("cagr", "mdd", "sharpe", "cum")},
                    "turnover": r["annual_turnover"], "pass": r["pass"]})

    print("\n판정 (현금 = CD 91일물, 2016~2025 | 2016~2020 | 2021~2025)")
    for k, r in runs.items():
        c = r["cd91"]
        mark = "기준" if k == BASE else ("통과" if r["pass"] else "탈락") + (" (진단용)" if k in DIAGNOSTIC else "")
        print(f"  {k:9s} {pct(c['all']['cagr'])}·{c['all']['mdd']:.1%}·샤프 {c['all']['sharpe']:.2f}·누적 {pct(c['all']['cum'])}"
              f" | {pct(c['y16_20']['cagr'])}·{c['y16_20']['mdd']:.1%} | {pct(c['y21_25']['cagr'])}·{c['y21_25']['mdd']:.1%}"
              f" | 회전율 {r['annual_turnover']:.2f} | {mark}")
    print(f"고른 판: {pick}" + (" (T7-80-RL 그대로)" if pick == BASE else "") + f", {out['seconds']:.0f}초")
    return out


if __name__ == "__main__":
    main(check_only="--check" in sys.argv[1:])
