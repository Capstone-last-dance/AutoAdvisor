r"""코스피 동일가중·U_t 동일가중·코스피 종합을 후보 3개와 같은 구간·같은 식으로 잰다 (벤치마크 진단, 엔진 안 씀).

11/26 사용자 요청 "코스피 동일가중과 후보 3개 비교". 결과 읽기용 진단이다 (약 15초).
  .\.venv\Scripts\python.exe -X utf8 explore\b09\bench_ew.py
결과: explore/b09/runs/bench_ew.json. 후보 3개 수치는 gate/runs/g_base.json·g_p32.json, boost/runs/b00_x60_n120.json (CD 91일물).
- 신호일: data/processed/universe.parquet의 2016~2025 신호일(520개). 체결일 = 신호일 다음 거래일(코스피 200 거래일).
- 동일가중: 체결일 종가에 같은 비중으로 사고 다음 체결일 종가까지 보유(주중 비중은 가격대로 흘러감), 비용 없음.
  명세 4.5절 보조 벤치마크 EW와 같은 방식 (explore/b09/bench_kospi.py ew_nav와 같은 식).
- 코스피 동일가중 종목: 신호일에 prices의 market이 KOSPI이고 종가가 있는 보통주(tickers security_type = common, 이름에 '스팩' 제외).
- U_t 동일가중 종목: 신호일 universe in_universe.
- 지표: t7rl_report.period_stats(첫 체결일 종가부터, 252/n 연율화, 일별 MDD), 연도별 수익은 후보 JSON과 같은 식.
- 주식 40% 판 (11/26 사용자: 후보 평균 주식 비중에 맞춘다): w = 1 − T7-80-RL mean_cash(신호일 목표 현금 비중 평균),
  나머지는 CD 91일물(고정 입력), 매일 같은 비중·비용 없음. t7rl_boost의 '코스피 종합 46.6% + 현금'과 같은 식이라
  그 저장값(boost_judgment.json refs_cd91)을 w = E_C53으로 다시 만들어 대조한다.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "explore" / "b09" / "runs" / "bench_ew.json"
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.portfolio import t7rl_report as rr

END = pd.Timestamp("2025-12-30")
P = REPO / "data" / "processed"

idx = pd.read_parquet(P / "index.parquet")
k200 = idx[idx["index_code"] == "KOSPI200"]
cal = pd.DatetimeIndex(pd.to_datetime(k200["date"])).as_unit("ns").sort_values()
cal = cal[cal <= END]

u = pd.read_parquet(P / "universe.parquet")
u["date"] = pd.to_datetime(u["date"]).astype("datetime64[ns]")
dates = pd.DatetimeIndex(sorted(u["date"].unique()))
dates = dates[(dates >= "2016-01-01") & (dates <= "2025-12-31")]
fills = pd.DatetimeIndex([cal[cal.searchsorted(d, side="right")] for d in dates])

t = pd.read_parquet(REPO / "files" / "A_files" / "tickers.parquet")
common = set(t.loc[(t["security_type"] == "common") & ~t["name"].str.contains("스팩", na=False), "ticker"].astype(str))

px = pq.read_table(P / "prices.parquet", columns=["date", "ticker", "market", "close"],
                   filters=[("date", ">=", pd.Timestamp("2015-12-01")), ("date", "<=", END)]).to_pandas()
px["date"] = pd.to_datetime(px["date"]).astype("datetime64[ns]")
px["ticker"] = px["ticker"].astype(str)

sig = px[px["date"].isin(dates) & (px["market"] == "KOSPI") & px["ticker"].isin(common) & (px["close"] > 0)]
mem_kospi = {d: g["ticker"].tolist() for d, g in sig.groupby("date")}
uu = u[u["in_universe"].astype(bool) & u["date"].isin(dates)]
mem_ut = {d: g["ticker"].astype(str).tolist() for d, g in uu.groupby("date")}

need = sorted({x for v in list(mem_kospi.values()) + list(mem_ut.values()) for x in v})
C = (px[px["ticker"].isin(need)].pivot(index="date", columns="ticker", values="close")
     .reindex(cal).astype(float))
C = C.where(C > 0).ffill()


def ew_nav(members: dict, rebal: list[int]) -> tuple[pd.Series, dict]:
    """rebal: 다시 맞추는 신호일 번호. 각 구간 [체결일, 다음 맞춤 체결일] 동안 같은 비중으로 산 뒤 보유."""
    nav, out, extreme, n_names = 1.0, {}, [], []
    for j, k in enumerate(rebal):
        d, a = dates[k], fills[k]
        b = fills[rebal[j + 1]] if j + 1 < len(rebal) else cal[-1]
        cols = [x for x in members[d] if x in C.columns]
        seg = C.loc[a:b, cols]
        seg = seg.loc[:, seg.iloc[0].notna()]
        rel = seg.div(seg.iloc[0])
        n_names.append(seg.shape[1])
        last = rel.iloc[-1]
        for x in last.index[(last > 3) | (last < 0.3)]:
            extreme.append((str(d.date()), x, round(float(last[x]), 3)))
        for day, v in rel.mean(axis=1).items():
            out[day] = nav * v
        nav = out[b]
    return pd.Series(out).sort_index(), {"mean_names": float(np.mean(n_names)), "extreme": extreme}


def stats(nav: pd.Series) -> dict:
    out = {}
    for p, (y0, y1) in rr.PERIODS.items():
        cagr, mdd = rr.period_stats(nav, y0, y1, fills)
        start = fills[fills.year == y0][0]
        s = nav[(nav.index >= start) & (nav.index.year <= y1)]
        out[p] = {"cagr": cagr, "mdd": mdd, "cum": float(s.iloc[-1] / s.iloc[0] - 1), "n": len(s) - 1}
    yl = nav.groupby(nav.index.year).last()
    yr = {int(y): float(v) for y, v in (yl / yl.shift(1) - 1).items() if y >= 2017}
    yr[2016] = float(nav[nav.index.year == 2016].iloc[-1] / nav[nav.index >= fills[0]].iloc[0] - 1)
    out["yearly"] = dict(sorted(yr.items()))
    return out


res = {"n_dates": len(dates), "first_fill": str(fills[0].date()), "last_day": str(cal[-1].date())}
every = list(range(len(dates)))
quarter = [k for k in every if k == 0 or dates[k].quarter != dates[k - 1].quarter]
navs = {}
for name, mem, reb in (("kospi_ew_weekly", mem_kospi, every), ("kospi_ew_quarterly", mem_kospi, quarter),
                       ("ut_ew_weekly", mem_ut, every)):
    nav, info = ew_nav(mem, reb)
    navs[name] = nav
    res[name] = stats(nav) | {"mean_names": info["mean_names"], "n_extreme": len(info["extreme"]),
                              "extreme_sample": info["extreme"][:15]}

kf = pd.read_parquet(REPO / "files" / "A_files" / "A_kospi_plain_20261119" / "index_kospi_plain_20261119.parquet")
kospi = pd.Series(kf["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kf["date"])).as_unit("ns")).reindex(cal)
if kospi.isna().any():
    raise ValueError("코스피 종합 거래일이 코스피 200과 다르다")
navs["kospi_cap"] = kospi[kospi.index >= fills[0]] / kospi[fills[0]]
res["kospi_cap"] = stats(navs["kospi_cap"])

# 주식 40% 판: 후보 평균 주식 비중만 주식, 나머지 CD 91일물 (매일 같은 비중, 비용 없음)
from src.portfolio import t7rl  # noqa: E402

_, _, cd91 = t7rl.frozen_inputs(verify=False)
RUNS = REPO / "explore" / "b09" / "runs"
cand = {k: json.loads((RUNS / p).read_text(encoding="utf-8")) for k, p in
        (("base", "gate/runs/g_base.json"), ("p32", "gate/runs/g_p32.json"), ("n120", "boost/runs/b00_x60_n120.json"))}
W = 1.0 - float(cand["base"]["mean_cash"])
days = cal[cal >= fills[0]]
rc = t7rl.cash_daily(days, cd91)


def mix(nav: pd.Series, w: float) -> pd.Series:
    s = nav.reindex(days)
    if s.isna().any():
        raise ValueError("섞을 NAV에 빈 거래일이 있다")
    r = s.pct_change().fillna(0.0).to_numpy()
    return pd.Series(np.cumprod(1.0 + w * r + (1.0 - w) * rc), index=days)


res["w_equity"] = W
res["candidate_equity"] = {k: 1.0 - float(v["mean_cash"]) for k, v in cand.items()}
for name in ("kospi_cap", "kospi_ew_weekly", "kospi_ew_quarterly", "ut_ew_weekly"):
    res[f"{name}_w40"] = stats(mix(navs[name], W))

refs = json.loads((RUNS / "boost" / "boost_judgment.json").read_text(encoding="utf-8"))["refs_cd91"]
ref = next(v for k, v in refs.items() if "46.6" in k)
again = stats(mix(navs["kospi_cap"], t7rl.E_C53))
res["check_kospi_466_max_diff"] = max(abs(again[p][m] - ref[p][m]) for p in ("all", "y16_20", "y21_25", "y24_25")
                                      for m in ("cagr", "mdd"))

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", res["n_dates"], res["first_fill"], res["last_day"])
