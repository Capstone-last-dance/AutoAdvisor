r"""B-09 탐색 H: T7-80-RL 실행 규칙 손보기. MDD는 늘리지 않고 CAGR을 올린다 (재학습 없음).

사용자 (11/23): "MDD는 증가하지 않고 CAGR 및 수익이 늘어나는 방안으로 최대한 다 적용하자. 보고할 때는 CD 91일물 수치만"

실행 전 고정 (11/23, 결과를 보기 전)
- 정책: 고정 파일 reports/20261120_B_t7rl의 폴드 2016~2025 정책 55개(best.zip) 그대로다. 관측 특성도 고정 바구니
  (T7 보유 80 E = 1) 가격과 FRED 그대로다. 그래서 E는 무거래 띠로만 바뀐다. 노출 수준은 RL이 정한 그대로다.
- 바꾸는 실행 규칙 3개 (비용·분산 쪽):
  1. E 무거래 띠 b ∈ {0, 0.10, 0.15}: 리밸런싱 결정일에 |E 정책 − 직전 적용 E| < b이면 직전 E를 그대로 쓴다.
     내부 장부(관측의 '지금 비중')는 적용한 E를 따라간다.
  2. 종목 청산 띠 x ∈ {60, 100}: 보유 종목은 rank > N + x일 때 판다.
  3. 보유 수 N ∈ {80, 120}: 진입 rank ≤ N, 최대 N종목.
  12판이다 (기준 b0·x60·n80 포함, 새 판 11개). 기준 판은 고정 NAV(reference/wf_nav.csv)와 같아야 한다 (상대 1e-12).
- 뺀 것: 평균 비중 키우기는 MDD가 커진다. 시총 가중은 종목 한도 10%에 잘린 몫이 현금이 되고, 2016~2025 대형주 강세를
  이미 알아 가장 사후적이다 (20절).
- 지표: 현금 = CD 91일물 (t7rl_report.cd91_adjust, 엔진 일별 현금 비중). 화면과 표는 CD 91일물만 보인다.
  공식(현금 0) 값은 boost_judgment.json의 official_cash0에만 둔다 (C·PM 공식 판정용).
- 통과: 기준 T7-80-RL 대비 (a) 2016~2025 CAGR이 높고 (b) 2016~2020·2021~2025 CAGR이 낮지 않고
  (c) 2016~2025·2016~2020·2021~2025 MDD가 모두 크지 않다.
- 고르기: 통과한 판 중 2016~2025 CAGR 최고. 0.05%p 안이면 바꾼 규칙 수가 적은 판. 통과한 판이 없으면 T7-80-RL 그대로다.
- 한계: 2016~2025는 이미 본 구간이다 (33절부터 판 35개 남짓 뒤 11판 추가). 고른 판은 사후 선택이다.
  판정은 12/11 홀드아웃 한 번이다. 바꾸려면 PM 승인, deviation_log, 바꾸기 전 규칙 결과 보고가 필요하다 (26절).
- 2026 자료는 읽지 않는다. 코스피 종합 파일은 2025-12-31에서 자른다.

실행 (저장소 루트, main 체크아웃, PowerShell, 창 1개, 15~25분 추정. main의 src/portfolio/t7rl.py를 쓴다):
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\t7rl_boost.py
결과: explore/b09/runs/boost/ (boost_runs.csv, boost_judgment.json, ledger_boost.jsonl).
끊기면 같은 명령을 다시 돌린다. 끝난 판은 runs/boost/runs/{id}.json에서 읽고 건너뛴다.
"""
from __future__ import annotations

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
from src.portfolio import t7rl  # noqa: E402
from src.portfolio import t7rl_report as rr  # noqa: E402
from src.portfolio.buffer_wf_report import period_end, replay, summary  # noqa: E402
from src.portfolio.engine_adapter import build_engine, engine_inputs  # noqa: E402
from src.portfolio.env_check_report import (FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE, TABLES, feature_table,  # noqa: E402
                                            kospi200, members_by_date, signal_dates)
from src.portfolio.params import PREREG_PATH, BufferRuleParams, RiskLayerParams, load_prereg  # noqa: E402
from src.portfolio.rl_data import build_snapshots  # noqa: E402
from src.portfolio.rl_fold_report import ENGINE_TABLES, m9_schedule  # noqa: E402

OUT = REPO / "explore" / "b09" / "runs" / "boost"
RUNS = OUT / "runs"
LEDGER = OUT / "ledger_boost.jsonl"
E_BANDS = (0.0, 0.10, 0.15)
EXIT_BANDS = (60, 100)
HOLDS = (80, 120)
BASE = (0.0, 60, 80)
TIE = 0.0005
NAV_TOL = 1e-12
KOSPI_PATH = REPO / "files" / "A_files" / "A_kospi_plain_20261119" / "index_kospi_plain_20261119.parquet"
DATA_END = pd.Timestamp("2025-12-31")
SHOW = ("all", "y16_20", "y21_25", "y24_25")


def vid(b: float, x: int, n: int) -> str:
    return f"b{int(round(b * 100)):02d}_x{x}_n{n}"


def n_changed(v: tuple[float, int, int]) -> int:
    return sum(a != c for a, c in zip(v, BASE))


def ledger_row(row: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False, default=float) + "\n")


def band_path(px: pd.Series, fm: pd.DataFrame, policy_for, rc: np.ndarray, rate: float, tax: float, b: float,
              w0: float = t7rl.E_C53) -> pd.DataFrame:
    """t7rl.exposure_path와 같다. 다만 |E 정책 − 직전 적용 E| < b이면 직전 E를 쓰고, 장부는 적용 E를 따라간다 (b = 0이면 같다)."""
    days = pd.DatetimeIndex(px.index)
    p = px.to_numpy(dtype=float)
    dd = pd.DatetimeIndex(fm["date"])
    dec = days.get_indexer(dd)
    if (dec < 0).any() or not (np.diff(dec) > 0).all():
        raise ValueError("결정일이 바구니 가격 달력에 없거나 오름차순이 아니다")
    X = fm[list(t7rl.FEATS)].to_numpy(dtype=float)
    book = t7rl.Book(p, int(dec[0]), w0, rc, rate, tax)
    rows, prev = [], None
    for k, d in enumerate(dd):
        pol = policy_for(d)
        w = book.weight()
        e, _ = pol.exposure(X[k], w)
        use = e if (prev is None or b <= 0.0 or abs(e - prev) >= b - 1e-9) else prev
        rows.append({"date": d, "fold": pol.fold, "book_weight": w, "e_policy": e, "exposure": use})
        prev = use
        j = int(dec[k + 1]) if k + 1 < len(dec) else len(p) - 1
        if j > book.i:
            book.run(j, use)
    return pd.DataFrame(rows)


def stats(nav: pd.Series, fills: pd.DatetimeIndex) -> dict[str, dict[str, float]]:
    return {p: dict(zip(("cagr", "mdd"), rr.period_stats(nav, y0, y1, fills))) for p, (y0, y1) in rr.PERIODS.items()}


def yearly(nav: pd.Series) -> dict[int, float]:
    yl = nav.groupby(nav.index.year).last()
    out = {int(y): float(v) for y, v in (yl / yl.shift(1) - 1).items() if y >= 2017}
    out[2016] = float(nav[nav.index.year == 2016].iloc[-1] / nav.iloc[0] - 1)
    return dict(sorted(out.items()))


def main() -> dict:
    t_all = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    variants = [(b, x, n) for b in E_BANDS for x in EXIT_BANDS for n in HOLDS]
    planned = set()
    if LEDGER.exists():
        planned = {json.loads(s).get("id") for s in LEDGER.read_text(encoding="utf-8").splitlines() if '"plan"' in s}
    for v in variants:
        if f"boost|{vid(*v)}" not in planned:
            ledger_row({"event": "plan", "id": f"boost|{vid(*v)}", "track": "H 실행 규칙 (36절 후보)",
                        "change": f"E 무거래 띠 {v[0]:g}, 청산 rank > N + {v[1]}, 보유 {v[2]}",
                        "why": "사용자 11/23: MDD는 늘리지 않고 CAGR을 올린다. 재학습 없음, 고정 정책 55개"})

    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    cfg = load_prereg(PREREG_PATH)
    risk = RiskLayerParams.from_prereg(cfg)
    buffer0 = BufferRuleParams.from_prereg(cfg)
    rate, tax = t7rl.cost_rates(cfg)
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    all_dates = signal_dates(tables["universe"], bm.index, FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE)
    dates = [d for d in all_dates if int(d[:4]) in rr.YEARS]
    sig = io.read_table("signals", run_id=rr.SIG_RUN)
    sig["date"] = pd.to_datetime(sig["date"])
    sig = sig[sig["date"].isin(pd.to_datetime(dates))].reset_index(drop=True)
    members = members_by_date(tables["universe"], dates)
    feats = feature_table(tables["prices"], bm, members, risk)
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    m9 = m9_schedule(rr.M9_RUN, all_dates[0], all_dates[-1])
    last_period = period_end(inputs.bm_close.index, dates[-1], rr.YEARS[-1])
    snaps = build_snapshots(dates, t7rl.smooth_signals(sig), feats, tables["universe"], tables["sector"], inputs.bm_close,
                            m9.cooldown_at, risk)
    print(f"입력 읽음: 신호일 {len(dates)}개 ({dates[0]}~{dates[-1]}), {time.time() - t_all:.0f}초", flush=True)

    def engine(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    n_dates = len(dates)
    k200 = rr.as_ns(inputs.bm_close)
    cal = k200.index[k200.index <= pd.Timestamp(last_period[1])]
    fills = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in pd.to_datetime(dates)])
    px, raw, cd91 = t7rl.frozen_inputs(run_dir)
    fm = t7rl.feature_matrix(px, t7rl.us_table(raw), dates[0::t7rl.EVERY])
    rc = t7rl.cash_daily(px.index, cd91)
    pols = {y: t7rl.load_policy(y, run_dir, verify=False) for y in rr.YEARS}
    paths = {b: band_path(px, fm, lambda d: pols[d.year], rc, rate, tax, b) for b in E_BANDS}
    ref = run_dir / "reference"
    rd = pd.read_csv(ref / "wf_decisions.csv", parse_dates=["date"])
    checks = {"base_decisions_max_abs_diff": float(np.max(np.abs(paths[0.0]["exposure"].to_numpy() - rd["exposure"].to_numpy())))}
    if checks["base_decisions_max_abs_diff"] != 0.0:
        raise RuntimeError(f"기준 E 경로가 고정 기록과 다르다: {checks}")
    print("E 경로: " + ", ".join(f"띠 {b:g} 바꾼 횟수 {int((paths[b]['exposure'].diff().abs() > 1e-9).sum())}, "
                                 f"평균 E {paths[b]['exposure'].mean():.3f}" for b in E_BANDS), flush=True)

    def execute(name: str, es_reb: list[float], buf: BufferRuleParams) -> dict:
        cache = RUNS / f"{name}.json"
        if cache.exists():
            print(f"  {name}: 끝난 판, 건너뜀", flush=True)
            return json.loads(cache.read_text(encoding="utf-8"))
        t = time.time()
        pos = t7rl.build_positions(snaps, engine(False), buf, risk, t7rl.expand(es_reb, n_dates))
        eng = engine(True)
        rp = replay(pos, dates, eng, last_period)
        nav = rr.as_ns(rp.nav)
        sm = summary(rp, inputs.bm_close, pos)
        adj = rr.cd91_adjust(nav, rr.cash_fraction(eng.ledger), cd91)
        res = {"cd91": stats(adj, fills), "yearly_cd91": yearly(adj), "official_cash0": stats(nav, fills),
               "annual_turnover": float(sm["annual_turnover"]), "mean_cash": float(sm["mean_cash"]),
               "seconds": round(time.time() - t, 1)}
        if name == vid(*BASE):
            rn = pd.read_csv(ref / "wf_nav.csv", parse_dates=["date"])
            frozen = pd.Series(rn["nav_raw"].to_numpy(float), index=pd.DatetimeIndex(rn["date"]).as_unit("ns"))
            res["base_nav_rel_diff"] = rr.rel_diff(nav, frozen)
            if not res["base_nav_rel_diff"] <= NAV_TOL:
                raise RuntimeError(f"기준 판 NAV가 고정 기록과 다르다: {res['base_nav_rel_diff']}")
        cache.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        a = res["cd91"]["all"]
        print(f"  {name}: 2016~2025 CAGR {a['cagr']:+.2%}·MDD {a['mdd']:.1%}, 회전율 {res['annual_turnover']:.2f} "
              f"(CD 91일물, {res['seconds']:.0f}초)", flush=True)
        return res

    runs: dict[str, dict] = {}
    for v in variants:
        b, x, n = v
        buf = replace(buffer0, enter_rank_max=n, exit_rank_greater_than=n + x, max_holdings=n)
        r = execute(vid(*v), paths[b]["exposure"].tolist(), buf)
        es = paths[b]["exposure"]
        r.update({"e_band": b, "exit_band": x, "holdings": n, "mean_e": float(es.mean()),
                  "e_changes": int((es.diff().abs() > 1e-9).sum()), "n_changed": n_changed(v)})
        runs[vid(*v)] = r
    c53 = execute("c53", [t7rl.E_C53] * len(paths[0.0]), replace(buffer0, enter_rank_max=80, exit_rank_greater_than=140,
                                                                   max_holdings=80))

    # 코스피 종합 (순수지수, 배당 제외, 2025-12-31에서 자름) 46.6% + CD 91일물 현금, 100%. 엔진 밖 근사 (매일 같은 비중, 비용 없음)
    kf = pd.read_parquet(KOSPI_PATH)
    kf = kf[pd.to_datetime(kf["date"]) <= DATA_END]
    kospi = pd.Series(kf["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kf["date"])).as_unit("ns"))
    kospi = kospi.reindex(cal)
    if kospi.isna().any():
        raise ValueError("코스피 종합 거래일이 코스피 200과 다르다")
    rk = kospi.pct_change().fillna(0.0).to_numpy()
    rcash = t7rl.cash_daily(cal, cd91)
    refs = {"T7-80-C53": c53["cd91"]}
    for name, w in (("코스피 종합 46.6% + 현금", t7rl.E_C53), ("코스피 종합 100%", 1.0)):
        nav = pd.Series(np.cumprod(1.0 + w * rk + (1.0 - w) * rcash), index=cal)
        refs[name] = stats(nav, fills)

    base = runs[vid(*BASE)]["cd91"]
    for k, r in runs.items():
        c = r["cd91"]
        r["pass"] = bool(c["all"]["cagr"] > base["all"]["cagr"]
                         and c["y16_20"]["cagr"] >= base["y16_20"]["cagr"] and c["y21_25"]["cagr"] >= base["y21_25"]["cagr"]
                         and all(c[p]["mdd"] <= base[p]["mdd"] + 1e-12 for p in ("all", "y16_20", "y21_25")))
    ok = [k for k, r in runs.items() if r["pass"]]
    pick = vid(*BASE)
    if ok:
        best = max(runs[k]["cd91"]["all"]["cagr"] for k in ok)
        near = [k for k in ok if runs[k]["cd91"]["all"]["cagr"] >= best - TIE]
        pick = min(near, key=lambda k: (runs[k]["n_changed"], -runs[k]["cd91"]["all"]["cagr"]))

    rows = []
    for k, r in runs.items():
        row = {"id": k, "e_band": r["e_band"], "exit_band": r["exit_band"], "holdings": r["holdings"]}
        for p in SHOW:
            row[f"cagr_{p}"], row[f"mdd_{p}"] = r["cd91"][p]["cagr"], r["cd91"][p]["mdd"]
        row.update({"mean_e": r["mean_e"], "e_changes": r["e_changes"], "turnover": r["annual_turnover"], "pass": r["pass"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "boost_runs.csv", index=False, encoding="utf-8-sig")
    out = {"design": "explore/b09/t7rl_boost.py 머리말 (실행 전 고정 11/23)", "cash": "CD 91일물 (표·화면). 공식 현금 0은 runs[*].official_cash0",
           "checks": checks | {"base_nav_rel_diff": runs[vid(*BASE)].get("base_nav_rel_diff")},
           "base": vid(*BASE), "pick": pick, "passed": ok, "refs_cd91": refs, "runs": runs,
           "seconds": round(time.time() - t_all, 1)}
    (OUT / "boost_judgment.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k, r in runs.items():
        ledger_row({"event": "result", "id": f"boost|{k}", "cash": "cd91", **{f"{m}_{p}": r["cd91"][p][m] for p in SHOW
                    for m in ("cagr", "mdd")}, "turnover": r["annual_turnover"], "pass": r["pass"], "picked": k == pick})

    pd.set_option("display.width", 220)
    show = table.copy()
    for c in show.columns:
        if c.startswith("cagr"):
            show[c] = show[c].map(lambda v: f"{v:+.2%}")
        elif c.startswith("mdd"):
            show[c] = show[c].map(lambda v: f"{v:.1%}")
    print("\n[CD 91일물] 판별 결과 (cagr·mdd: all = 2016~2025, y16_20, y21_25, y24_25)")
    print(show.drop(columns=["e_band", "exit_band", "holdings"]).to_string(index=False))
    print("\n[CD 91일물] 대조")
    for name, s in refs.items():
        print(f"  {name}: " + ", ".join(f"{p} {s[p]['cagr']:+.2%}·{s[p]['mdd']:.1%}" for p in SHOW))
    print(f"\n통과 {len(ok)}개: {ok}\n고른 판: {pick} ({'T7-80-RL 그대로' if pick == vid(*BASE) else '바꾸려면 PM 승인'})")
    print(f"끝 ({(time.time() - t_all) / 60:.0f}분). 결과: {OUT.relative_to(REPO).as_posix()}/")
    return out


if __name__ == "__main__":
    main()
