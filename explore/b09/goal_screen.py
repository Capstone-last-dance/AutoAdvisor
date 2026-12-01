r"""B-09 목표 점검: 2016~2026 전체에서 동일가중 코스피보다 수익률↑·MDD↓·샤프↑인 판이 있는가 (엔진 안 씀, 진단).

11/30 사용자: "1순위 목표는 하락 구간에서 살아 남는 거고, 동일 가중 코스피보다는 수익률이 높고 MDD가 작고 샤프가 높은 모델이야.
전체 2016년부터 2026년까지 위 조건을 충족하는 모델이 있는지 찾고 없으면 어떻게 하면 충족할 수 있는지 실험해보자"
- 구간: 2016~2025 walk-forward(첫 체결일 2016-01-11 ~ 2025-12-30)와 2026(1/5 ~ 11/27)을 이어 붙인다. 2026은 현금에서 새로 시작한다.
  두 구간 사이(2025-12-30 ~ 2026-01-05)는 빠진다. 모든 판과 지수가 같은 날짜를 쓴다.
- 동일가중 코스피: bench_ew.py와 같은 식. 신호일에 KOSPI 시장 보통주(스팩 제외, 종가 있음)를 다음 거래일 종가에 같은 비중으로 사서
  다음 체결일 종가까지 들고 간다 (주중 비중은 가격대로 흐름, 비용 없음). 2026도 같은 식 (1/2~11/20 신호일, 마지막 묶음은 11/27 종가까지).
- 지표 (현금 = CD 91일물): 누적, CAGR = (1+누적)^(252/거래일 수) − 1, MDD(이어 붙인 일별 경로),
  샤프 = 일간 (수익 − CD 91일물) 평균 ÷ 표준편차 × √252 (두 구간의 일간 값을 이어서, 이음 날은 뺀다).
- 조건: CAGR > 동일가중 코스피, MDD < 동일가중 코스피, 샤프 > 동일가중 코스피.
  기준 두 가지: (a) 동일가중 코스피 100%, (b) 그 판의 평균 주식 비중만큼 동일가중 + 나머지 CD 91일물 (구간마다 그 구간 비중).
- 하락 구간: 동일가중 코스피 100%가 고점에서 15% 넘게 내린 구간(고점 → 저점)마다 각 판의 수익률.
- 일별 값이 없는 판(T7-80-RL-p32·T7-120-RL·T7-80-C53의 10년)은 누적·CAGR만 정확하고, MDD는 두 구간 중 큰 값(하한), 샤프는 없다.
실행: .\.venv\Scripts\python.exe -I -X utf8 explore\b09\goal_screen.py   (약 30초)
결과: explore/b09/runs/goal/screen.json, screen_nav.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.portfolio import t7rl  # noqa: E402

RUNS = REPO / "explore" / "b09" / "runs"
OUT = RUNS / "goal"
P = REPO / "data" / "processed"
SEG = {"10y": ("2016-01-01", "2025-12-31", "2025-12-30"), "2026": ("2026-01-01", "2026-11-20", "2026-11-27")}
DD_EPISODE = 0.15

idx = pd.read_parquet(P / "index.parquet")
cal_all = pd.DatetimeIndex(pd.to_datetime(idx.loc[idx["index_code"] == "KOSPI200", "date"])).as_unit("ns").sort_values()
u = pd.read_parquet(P / "universe.parquet")
u["date"] = pd.to_datetime(u["date"]).astype("datetime64[ns]")
t = pd.read_parquet(P / "tickers.parquet")
common = set(t.loc[(t["security_type"] == "common") & ~t["name"].str.contains("스팩", na=False), "ticker"].astype(str))
px = pq.read_table(P / "prices.parquet", columns=["date", "ticker", "market", "close"],
                   filters=[("date", ">=", pd.Timestamp("2015-12-01"))]).to_pandas()
px["date"] = pd.to_datetime(px["date"]).astype("datetime64[ns]")
px["ticker"] = px["ticker"].astype(str)
cd = t7rl.extend_monthly(t7rl.cd91_from_fred_csv(RUNS / "y2026" / "fred" / "IR3TIB01KRM156N.csv"), pd.Period("2026-11", freq="M"))[0]


def ew_segment(lo: str, hi_sig: str, end: str) -> pd.Series:
    """bench_ew.ew_nav와 같은 식 (매주 다시 맞춤). 첫 체결일 종가 = 1."""
    cal = cal_all[cal_all <= pd.Timestamp(end)]
    dates = pd.DatetimeIndex(sorted(u["date"].unique()))
    dates = dates[(dates >= lo) & (dates <= hi_sig)]
    fills = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in dates])
    sig = px[px["date"].isin(dates) & (px["market"] == "KOSPI") & px["ticker"].isin(common) & (px["close"] > 0)]
    mem = {d: g["ticker"].tolist() for d, g in sig.groupby("date")}
    need = sorted({x for v in mem.values() for x in v})
    C = px[px["ticker"].isin(need)].pivot(index="date", columns="ticker", values="close").reindex(cal).astype(float)
    C = C.where(C > 0).ffill()
    nav, out = 1.0, {}
    for j, d in enumerate(dates):
        a = fills[j]
        b = fills[j + 1] if j + 1 < len(dates) else cal[-1]
        seg = C.loc[a:b, [x for x in mem[d] if x in C.columns]]
        seg = seg.loc[:, seg.iloc[0].notna()]
        for day, v in seg.div(seg.iloc[0]).mean(axis=1).items():
            out[day] = nav * v
        nav = out[b]
    s = pd.Series(out).sort_index()
    return s / s.iloc[0]


def mix(nav: pd.Series, w: float) -> pd.Series:
    r = nav.pct_change().fillna(0.0).to_numpy()
    rc = t7rl.cash_daily(nav.index, cd)
    return pd.Series(np.cumprod(1.0 + w * r + (1.0 - w) * rc), index=nav.index)


def read_nav(path: Path, col: str) -> pd.Series:
    f = pd.read_csv(path, parse_dates=["date"]).set_index("date")[col].astype(float)
    f.index = pd.DatetimeIndex(f.index).as_unit("ns")
    return f / f.iloc[0]


def metrics(segs: list[pd.Series]) -> dict:
    """구간 NAV(각각 첫 값 1)를 이어 붙인 지표."""
    parts, level, ex = [], 1.0, []
    n = 0
    for s in segs:
        parts.append(s * level)
        level = float(parts[-1].iloc[-1])
        r = s.pct_change().to_numpy()[1:]
        ex.append(r - t7rl.cash_daily(s.index, cd)[1:])
        n += len(s) - 1
    path = pd.concat(parts)
    path = path[~path.index.duplicated(keep="last")]
    ex = np.concatenate(ex)
    cum = float(level - 1.0)
    return {"cum": cum, "cagr": (1.0 + cum) ** (252 / n) - 1.0, "mdd": float((1 - path / path.cummax()).max()),
            "sharpe": float(ex.mean() / ex.std(ddof=1) * np.sqrt(252)), "days": n, "path": path}


ew = {k: ew_segment(*v) for k, v in SEG.items()}
bench_old = json.loads((RUNS / "bench_ew.json").read_text(encoding="utf-8"))["kospi_ew_weekly"]["all"]
kp = pd.read_parquet(REPO / "files" / "A_files" / "A_kospi_plain_20261130" / "index_kospi_plain_20261130.parquet")
kc = pd.Series(kp["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kp["date"])).as_unit("ns"))
kos = {k: (kc.reindex(ew[k].index) / kc.reindex(ew[k].index).iloc[0]) for k in SEG}

y26 = RUNS / "y2026"
nd = pd.read_csv(y26 / "nav_daily.csv", parse_dates=["date"]).set_index("date")
nd.index = pd.DatetimeIndex(nd.index).as_unit("ns")
judg = json.loads((y26 / "y2026_judgment.json").read_text(encoding="utf-8"))
eq26 = judg["equity_match"]["candidate_equity"]
m8 = json.loads((RUNS / "m8" / "m8_judgment.json").read_text(encoding="utf-8"))
models = {
    "T7-80-RL (발표 모델)": ([read_nav(REPO / "reports" / "20261120_B_t7rl" / "reference" / "wf_nav.csv", "nav"), nd["y_base"] / nd["y_base"].iloc[0]],
                          (0.395505, eq26["y_base"])),
    "사전등록 전략": ([read_nav(OUT / "c11_daily_nav_buffer_full.csv", "nav_cd91"), nd["y_pre"] / nd["y_pre"].iloc[0]],
                (0.882674, eq26["y_pre"])),
    "T7-80-M8 (사후 탐색)": ([read_nav(RUNS / "m8" / "nav_10y_m8.csv", "nav_cd91"), read_nav(RUNS / "m8" / "nav_2026_m8.csv", "nav_cd91")],
                         (m8["y2016_2025"]["t7m8"]["mean_equity"], m8["y2026"]["t7m8"]["mean_equity"])),
}
for k in models:
    for s, e in zip(models[k][0], ew.values()):
        if not s.index.equals(e.index):
            raise SystemExit(f"{k}: 날짜가 동일가중 코스피와 다르다 ({s.index[0].date()}~{s.index[-1].date()} vs {e.index[0].date()}~{e.index[-1].date()})")

res, paths = {}, {}
B = metrics(list(ew.values()))
res["동일가중 코스피 100%"] = B
res["코스피 종합 100%"] = metrics(list(kos.values()))
for k, (segs, (w10, w26)) in models.items():
    res[k] = metrics(segs)
    res[k]["equity"] = [w10, w26]
    res[k + " | 같은 비중 동일가중"] = metrics([mix(ew["10y"], w10), mix(ew["2026"], w26)])
# 10년 일별 값이 없는 판: 누적·CAGR 정확, MDD 하한
for k, rel, col in (("T7-80-RL-p32", "gate/runs/g_p32.json", "y_p32"), ("T7-120-RL", "boost/runs/b00_x60_n120.json", "y_n120"),
                    ("T7-80-C53", "boost/runs/c53.json", "y_c53")):
    a = json.loads((RUNS / rel).read_text(encoding="utf-8"))["cd91"]["all"]
    y = json.loads((RUNS / rel).read_text(encoding="utf-8"))["yearly_cd91"]
    cum10 = a.get("cum", float(np.prod([1 + v for v in y.values()])) - 1)
    r26 = judg["runs"][col]
    cum = (1 + cum10) * (1 + r26["ret"]) - 1
    res[k] = {"cum": cum, "cagr": (1 + cum) ** (252 / B["days"]) - 1, "mdd_lower_bound": max(a["mdd"], r26["mdd"]), "sharpe": None}


def passes(r: dict, b: dict) -> dict:
    mdd = r.get("mdd", r.get("mdd_lower_bound"))
    out = {"cagr": r["cagr"] > b["cagr"], "mdd": mdd < b["mdd"],
           "sharpe": (r["sharpe"] > b["sharpe"]) if r.get("sharpe") is not None else None}
    out["all"] = bool(out["cagr"] and out["mdd"] and out["sharpe"])
    return out


# 하락 구간 (동일가중 코스피 100% 기준)
p = B["path"]
dd = 1 - p / p.cummax()
episodes, i = [], 0
peak_day = p.index[0]
while i < len(p):
    if dd.iloc[i] == 0:
        peak_day = p.index[i]
        i += 1
        continue
    j = i
    while j < len(p) and dd.iloc[j] > 0:
        j += 1
    win = dd.iloc[i:j]
    if win.max() >= DD_EPISODE:
        episodes.append((peak_day, win.idxmax(), float(win.max())))
    i = j
crash = {}
for a, b, depth in episodes:
    key = f"{a.date()}~{b.date()} (동일가중 −{depth:.0%})"
    crash[key] = {}
    for k, r in res.items():
        if "path" in r:
            q = r["path"]
            crash[key][k] = float(q.asof(b) / q.asof(a) - 1)

out = {"design": "explore/b09/goal_screen.py 머리말 (11/30 사용자 목표)", "check_ew_10y_vs_bench_ew_json":
       {m: abs(metrics([ew["10y"]])[m] - bench_old[m]) for m in ("cagr", "mdd", "cum")},
       "benchmark": {k: v for k, v in B.items() if k != "path"}, "runs": {}, "crash_windows": crash}
for k, r in res.items():
    if k.startswith("동일가중 코스피 100%"):
        continue
    row = {m: v for m, v in r.items() if m != "path"}
    row["pass_vs_ew100"] = passes(r, B)
    if "| 같은 비중 동일가중" not in k and (k + " | 같은 비중 동일가중") in res:
        row["pass_vs_ew_same_equity"] = passes(r, res[k + " | 같은 비중 동일가중"])
    out["runs"][k] = row
(OUT / "screen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
pd.DataFrame({k: r["path"] for k, r in res.items() if "path" in r}).rename_axis("date").to_csv(OUT / "screen_nav.csv", encoding="utf-8")

f = lambda x: "—" if x is None else f"{x * 100:+.1f}%"  # noqa: E731
print("동일가중 코스피 10년 다시 계산 vs bench_ew.json 차이:", {m: f"{v:.1e}" for m, v in out["check_ew_10y_vs_bench_ew_json"].items()})
print(f"\n2016-01-11 ~ 2026-11-27 (두 구간 이음, 현금 CD 91일물, 거래일 {B['days']}일)")
print(f"  {'판':34s} 누적      CAGR    MDD     샤프  | 동일가중 100% 대비 / 같은 비중 동일가중 대비")
for k, r in res.items():
    mdd = r.get("mdd", r.get("mdd_lower_bound"))
    sh = "—" if r.get("sharpe") is None else f"{r['sharpe']:.2f}"
    tag = ""
    if k in out["runs"]:
        a = out["runs"][k]["pass_vs_ew100"]
        tag = f"| 100%: {'통과' if a['all'] else '미달'} ({'/'.join(m for m in ('cagr', 'mdd', 'sharpe') if a[m] is False) or '-'})"
        if "pass_vs_ew_same_equity" in out["runs"][k]:
            b2 = out["runs"][k]["pass_vs_ew_same_equity"]
            tag += f" / 같은 비중: {'통과' if b2['all'] else '미달'} ({'/'.join(m for m in ('cagr', 'mdd', 'sharpe') if b2[m] is False) or '-'})"
    lb = "≥" if "mdd_lower_bound" in r else " "
    print(f"  {k:34s} {f(r['cum']):>8s} {f(r['cagr']):>7s} {lb}{mdd:6.1%}  {sh:>5s} {tag}")
print("\n하락 구간 (동일가중 코스피 100% 고점 → 저점) 수익률")
for key, v in crash.items():
    print(f"  {key}: " + ", ".join(f"{k.split(' |')[0] if '|' not in k else k}: {f(x)}" for k, x in v.items()
                                   if "같은 비중" not in k))
