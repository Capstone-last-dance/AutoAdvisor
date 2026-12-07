r"""B-09 탐색 리포트의 표·그림 (B 소유). 결과는 '탐색'이고 KPI 판정에 쓰지 않는다 (R-15).

입력은 이미 커밋된 nw_cap 결과 묶음 `reports/20261130_B_nwcap/`뿐이다 (일별 NAV, positions, 신호일별 E, CD 91일물).
입력 파일 지문은 그 묶음의 manifest.json과 맞대고, 다르면 멈춘다.
출력 `reports/20261206_B_b09/`: metrics.json, config.yaml, git_commit.txt, tables/*.csv, figures/*.png.
본문 `report.md`는 사람이 쓴다. 이 코드는 report.md를 만들거나 지우지 않는다.

지표 (C-12 공식 계산 `src/backtest/c12_report.py`의 `_stats`·`benchmark_mix`와 같은 정의, PR #96)
- 구간(2016~2025, 2026)마다 현금 100%에서 시작한다. nw_cap NAV는 첫 체결 직전 1에서 시작한 엔진 값이라 누적·CAGR에
  첫 체결 비용이 들어간다. 동일가중 코스피·코스피 종합·혼합판은 첫 체결일 종가 = 1이다.
- 누적 = 끝 NAV − 1. 두 구간을 이을 때는 앞 구간 끝 NAV에 다음 구간 NAV를 곱한다 (사이 휴장 간격의 수익은 없다).
- CAGR·MDD는 C M5 함수(`src/backtest/metrics.py`)로 잰다. CAGR의 거래일 수 = 구간마다 (날짜 수 − 1)의 합.
- 샤프 = 일간 (수익 − CD 91일물) 평균 ÷ 표준편차(ddof = 1) × √252. 구간 첫날(첫 체결일)의 수익은 넣지 않는다.
- CD 91일물 일간 = (1 + 앞 거래일이 속한 달의 연율)^(달력일 ÷ 365) − 1 (`t7rl.cash_daily`).
- 같은 비중 혼합판: 매일 주식 w + CD 91일물 (1 − w), 비용 없음. w = 구간마다 nw_cap positions의 1 − CASH 평균
  (2016~2025 38.81%, 2026 32.09%. C-12 코스피 혼합판과 같다).
- 위 정의로 낸 nw_cap·동일가중 코스피·코스피 종합·코스피 혼합판 값이 C-12 공식 표(반올림 값, `C12_TABLE`)와
  반올림 자릿수 안에서 같지 않으면 멈춘다.

B가 더한 표 (C-12에 없음)
- 동일가중 코스피 + CD 91일물 혼합판 (같은 w).
- 나눈 구간: 2016~2025 경로를 2020년 마지막 거래일에서 나눈다. 2021~2025는 그날 종가 = 1에서 잰다.
- 하락장: 코스피 종합이 고점에서 20% 넘게 내린 구간(고점일 → 저점일 종가, BEAR_MARKETS)마다 판별 수익률과
  구간 안 최대 낙폭. 날짜가 이은 코스피 종합 경로의 고점·저점이고 20% 넘게 내렸는지 확인하고, 아니면 멈춘다.
  2026-12-07 사용자 요청으로 12/6판의 '이은 동일가중 코스피가 고점에서 15% 이상 내린 구간'
  (explore/b09/goal_screen.py 정의)에서 바꿨다. 12/6판은 2026 구간이 동일가중 고점(4/29)에서 시작해,
  코스피 종합이 오른 4/29~6/22까지 하락 구간에 넣었다.
- 노출: 신호일별 E·E_RL·E_M8 (e_path.csv) 요약과 평균 주식 비중.

실행 (저장소 루트): python -m src.portfolio.b09_report [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.backtest import metrics as m5
from src.common import io
from src.portfolio import t7nw, t7rl
from src.portfolio.params import PREREG_PATH
from src.portfolio.risk_layer import CASH
from src.portfolio.t7nw_report import today_kst
from src.portfolio.vol_target_report import _git_commit

RUN_ID = "20261206_B_b09"
OUT = io.ROOT / "reports" / RUN_ID
SRC = t7nw.SEED_DIR  # reports/20261130_B_nwcap
MADE_BY = "src/portfolio/b09_report.py"
LABEL = "탐색 (R-15). KPI 판정에 쓰지 않는다"
SEGMENTS = ("2016_2025", "2026")
NAV_FILES = {"2016_2025": "nav_daily_2016_2025.csv", "2026": "nav_daily_2026.csv"}
POS_FILES = {"2016_2025": "positions/nw_cap_2016_2025.parquet", "2026": "positions/nw_cap_2026.parquet"}
INPUT_FILES = (*NAV_FILES.values(), *POS_FILES.values(), "e_path.csv", "cd91_monthly.csv")
SPLIT_YEAR = 2020  # 2016~2025를 이 해 마지막 거래일에서 나눈다
BEAR_DEPTH = 0.20  # 하락장: 코스피 종합이 고점에서 이만큼 넘게 내린 구간
BEAR_LOOKBACK = 250  # 하락장 고점은 그 앞 이 거래일 수 안에서도 가장 높아야 한다 (중간 반등의 고점이 아님)
# 코스피 종합 하락장 (이름, 고점일, 저점일). 2026-12-07 사용자 요청 ("6월부터 하락장 같던데").
# 2018 하락장과 2020 코로나 폭락은 따로 본다 (2019-01-03 저점 뒤 반등). 고점을 되찾을 때까지를 한 구간으로 보면
# 2018-01-29 → 2020-03-19가 한 구간이다. 2026은 7/30 → 9/23 반등이 6/22 고점을 넘지 못해 한 하락장으로 본다.
BEAR_MARKETS = (
    ("2018 하락장", "2018-01-29", "2019-01-03"),
    ("2020 코로나 폭락", "2020-01-22", "2020-03-19"),
    ("2021~2022 하락장", "2021-07-06", "2022-09-30"),
    ("2026 하락장", "2026-06-22", "2026-11-25"),
)
GENERATED = ("metrics.json", "config.yaml", "git_commit.txt", "tables", "figures")  # 이 코드가 쓰는 것 (report.md 제외)

NAMES = {  # 판 → 표 이름
    "nw_cap": "nw_cap",
    "ew_kospi": "동일가중 코스피",
    "kospi": "코스피 종합",
    "kospi_cash_mix": "코스피 종합 + 현금 (같은 비중)",
    "ew_cash_mix": "동일가중 코스피 + 현금 (같은 비중)",
}
PERIODS = {"2016_2025": "2016~2025", "2026": "2026", "chained": "이은 전체",
           "2016_2020": "2016~2020", "2021_2025": "2021~2025"}
# C-12 공식 표 (reports/20261201_C_c12_dec39_v2/README.md, 2026-12-01, PR #96): 2016~2025 누적, 2026 누적, 이은 CAGR·MDD·샤프
C12_TABLE = {
    "nw_cap": {"2016_2025": 0.7333, "2026": 0.0449, "cagr": 0.0577, "mdd": 0.1641, "sharpe": 0.448},
    "ew_kospi": {"2016_2025": 0.9246, "2026": -0.1069, "cagr": 0.0525, "mdd": 0.5061, "sharpe": 0.252},
    "kospi": {"2016_2025": 1.2240, "2026": 0.1028, "cagr": 0.0885, "mdd": 0.4846, "sharpe": 0.382},
    "kospi_cash_mix": {"2016_2025": 0.5999, "2026": 0.0874, "cagr": 0.0537, "mdd": 0.1776, "sharpe": 0.401},
}
C12_TOL = {"2016_2025": 5e-5, "2026": 5e-5, "cagr": 5e-5, "mdd": 5e-5, "sharpe": 5e-4}  # 반올림 자릿수의 절반

# 그림 (dataviz 기본 팔레트 1~3번, 밝은 면 검증 통과: 인접 CVD ΔE 9.2, 정상 시각 27.6. 3번 aqua는 대비 2.74라 값 표를 같이 둔다)
SURFACE, INK, INK2, MUTED, GRID, AXIS, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
COLORS = {"nw_cap": "#2a78d6", "ew_kospi": "#eb6834", "kospi": "#1baf7a"}
SHORT = {"nw_cap": "nw_cap", "ew_kospi": "동일가중", "kospi": "코스피 종합"}  # 그림 안 라벨 (범례는 NAMES)
FONT = "Malgun Gothic"
DPI = 200


# ---------------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------------

def read_nav(src: Path, segment: str) -> pd.DataFrame:
    """B 일별 NAV (열 nw_cap·nw_cap_cash0·ew_kospi·kospi), 날짜 색인."""
    f = pd.read_csv(src / NAV_FILES[segment])
    days = pd.DatetimeIndex(pd.to_datetime(f.pop("date"))).as_unit("ns")
    if days.has_duplicates or not days.is_monotonic_increasing:
        raise ValueError(f"{NAV_FILES[segment]}: 날짜가 중복됐거나 정렬되지 않았다")
    f.index = days
    return f.astype("float64")


def read_cd91(src: Path) -> pd.Series:
    """cd91_monthly.csv (월, %) → 월별 연율 (소수, t7rl.cash_daily 입력)."""
    f = pd.read_csv(src / "cd91_monthly.csv")
    return pd.Series(f["cd91_pct"].to_numpy(dtype=float) / 100.0, index=pd.PeriodIndex(f["month"], freq="M"))


def stock_weight(p: pd.DataFrame) -> float:
    """1 − 신호일별 CASH 목표 비중 평균 (C-12 `stock_fraction`과 같다)."""
    cash = p.loc[p["ticker"] == CASH, "target_weight"]
    if len(cash) != p["date"].nunique():
        raise ValueError("신호일마다 CASH 행이 하나씩 있어야 한다")
    return 1.0 - float(cash.mean())


# ---------------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------------

def stats(parts: Sequence[pd.Series], monthly: pd.Series, first_fill_cost: bool = False) -> tuple[dict[str, Any], pd.Series]:
    """구간 NAV를 이은 누적·CAGR·MDD·샤프와 경로 (C c12_report._stats와 같은 정의).
    first_fill_cost=False면 구간마다 첫 값 = 1로 맞춘다. True면 값을 그대로 쓴다 (첫 체결 직전 1에서 시작한 엔진 NAV)."""
    level, scaled, excess, days = 1.0, [], [], 0
    for part in parts:
        v = part.astype("float64")
        if not first_fill_cost:
            v = v / float(v.iloc[0])
        excess.append(v.pct_change().to_numpy()[1:] - t7rl.cash_daily(v.index, monthly)[1:])
        scaled.append(v * level)
        level = float(scaled[-1].iloc[-1])
        days += len(v) - 1
    path = pd.concat(scaled)
    if path.index.has_duplicates:
        raise ValueError("이을 구간의 날짜가 겹친다")
    e = np.concatenate(excess)
    return ({"start": str(path.index[0].date()), "end": str(path.index[-1].date()), "days": int(days),
             "cum": level - 1.0, "cagr": m5.cagr([1.0, level], trading_days=days),
             "mdd": m5.max_drawdown(path.to_numpy()),
             "sharpe": float(e.mean() / e.std(ddof=1) * np.sqrt(252.0))}, path)


def mix(level: pd.Series, monthly: pd.Series, w: float) -> pd.Series:
    """매일 주식 w + CD 91일물 1 − w (비용 없음)의 NAV, 첫날 = 1 (C c11_report.benchmark_mix와 같은 식)."""
    if not 0.0 <= w <= 1.0:
        raise ValueError("주식 비중은 0~1이어야 한다")
    px = level.to_numpy(dtype=float)
    r = w * (px[1:] / px[:-1] - 1.0) + (1.0 - w) * t7rl.cash_daily(level.index, monthly)[1:]
    return pd.Series(np.r_[1.0, np.cumprod(1.0 + r)], index=level.index)


def split_year_end(nav: pd.Series, year: int = SPLIT_YEAR) -> tuple[pd.Series, pd.Series]:
    """year 마지막 거래일에서 나눈다. 앞 = 시작 ~ 그날, 뒤 = 그날 ~ 끝 (그날 종가가 뒤 구간의 기준)."""
    upto = nav.index[nav.index.year <= year]
    if len(upto) < 2 or len(upto) == len(nav):
        raise ValueError(f"{year}년 앞뒤로 나눌 수 없다")
    cut = upto[-1]
    return nav.loc[:cut], nav.loc[cut:]


def bear_markets(paths: Mapping[str, pd.Series], windows: Sequence[tuple[str, str, str]] = BEAR_MARKETS,
                 depth: float = BEAR_DEPTH, lookback: int = BEAR_LOOKBACK) -> list[dict[str, Any]]:
    """코스피 종합 하락장마다 판별 수익률(고점일 → 저점일 종가)과 구간 안 최대 낙폭 (손실 크기, 양수).
    고점일이 그 앞 lookback 거래일과 구간 안에서 코스피 종합이 가장 높은 날이고, 저점일이 구간 안에서 가장 낮은
    날이며, depth 넘게 내렸는지 확인한다. 아니면 멈춘다."""
    k = paths["kospi"]
    out = []
    for name, a, b in windows:
        peak, trough = pd.Timestamp(a), pd.Timestamp(b)
        if peak not in k.index or trough not in k.index or not peak < trough:
            raise ValueError(f"{name}: 고점일·저점일이 코스피 종합 거래일이 아니거나 순서가 틀렸다")
        win = k.loc[peak:trough]
        if win.idxmax() != peak or k.loc[:peak].iloc[-lookback:].idxmax() != peak:
            raise ValueError(f"{name}: {a}은 코스피 종합 고점이 아니다")
        if win.idxmin() != trough:
            raise ValueError(f"{name}: {b}은 구간 안 코스피 종합 저점이 아니다")
        fall = float(win.iloc[-1] / win.iloc[0] - 1.0)
        if fall > -depth:
            raise ValueError(f"{name}: 코스피 종합 하락 {fall:.1%}가 {depth:.0%}에 못 미친다")
        returns, mdd = {}, {}
        for n, p in paths.items():
            w = p.loc[peak:trough]
            returns[n] = float(w.iloc[-1] / w.iloc[0] - 1.0)
            mdd[n] = m5.max_drawdown(w.to_numpy())
        out.append({"name": name, "peak": a, "trough": b, "kospi_drawdown": -fall,
                    "returns": returns, "mdd_in_window": mdd})
    return out


def exposure_summary(e: pd.DataFrame, weights: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """구간마다 리밸런싱 결정의 E·E_RL·E_M8 요약과 평균 주식 비중 (체결한 신호일만)."""
    out = {}
    for seg in SEGMENTS:
        g = e[(e["segment"] == seg) & e["executed"]]
        r = g[g["rebalance"]]
        out[seg] = {"signal_dates": int(len(g)), "rebalances": int(len(r)),
                    "e_mean": float(r["e"].mean()), "e_min": float(r["e"].min()), "e_max": float(r["e"].max()),
                    "e_rl_mean": float(r["e_rl"].mean()), "e_m8_mean": float(r["e_m8"].mean()),
                    "m8_lower": int((r["e_m8"] < r["e_rl"] - 1e-12).sum()),  # E = E_M8 (M8 상한이 RL보다 낮음)
                    "rl_lower": int((r["e_rl"] < r["e_m8"] - 1e-12).sum()),  # E = E_RL
                    "stock_weight_mean": float(weights[seg])}
    return out


def compute(src: Path = SRC, verify: bool = True) -> dict[str, Any]:
    """입력 묶음에서 표·그림에 쓸 값을 모두 계산한다 (파일은 쓰지 않는다)."""
    if verify:
        t7rl.verify_files(list(INPUT_FILES), src)
    cd = read_cd91(src)
    nav = {seg: read_nav(src, seg) for seg in SEGMENTS}
    weights = {seg: stock_weight(pd.read_parquet(src / POS_FILES[seg])) for seg in SEGMENTS}
    series = {}  # 판 → 구간 → 일별 NAV
    for seg in SEGMENTS:
        f = nav[seg]
        series.setdefault("nw_cap", {})[seg] = f["nw_cap"]
        series.setdefault("ew_kospi", {})[seg] = f["ew_kospi"] / f["ew_kospi"].iloc[0]
        series.setdefault("kospi", {})[seg] = f["kospi"] / f["kospi"].iloc[0]
        series.setdefault("kospi_cash_mix", {})[seg] = mix(f["kospi"], cd, weights[seg])
        series.setdefault("ew_cash_mix", {})[seg] = mix(f["ew_kospi"], cd, weights[seg])
    table, paths = {}, {}
    for name, segs in series.items():
        costed = name == "nw_cap"
        row = {seg: stats([segs[seg]], cd, costed)[0] for seg in SEGMENTS}
        row["chained"], paths[name] = stats([segs[s] for s in SEGMENTS], cd, costed)
        early, late = split_year_end(segs["2016_2025"])
        row["2016_2020"] = stats([early], cd, costed)[0]
        row["2021_2025"] = stats([late], cd, False)[0]
        table[name] = row
    check = c12_check(table)
    bears = bear_markets(paths)
    e = pd.read_csv(src / "e_path.csv", parse_dates=["date"])
    sha = {f: t7rl.sha256(src / f) for f in INPUT_FILES}
    return {"table": table, "paths": paths, "weights": weights, "c12_check": check, "bear_markets": bears,
            "exposure": exposure_summary(e, weights), "e_path": e, "segments": series, "source_sha256": sha}


def c12_check(table: Mapping[str, Mapping[str, Mapping[str, float]]]) -> dict[str, Any]:
    """C-12 공식 표와 반올림 자릿수 안에서 같은지 본다. 다르면 멈춘다."""
    out, bad = {}, []
    for name, want in C12_TABLE.items():
        got = {"2016_2025": table[name]["2016_2025"]["cum"], "2026": table[name]["2026"]["cum"],
               "cagr": table[name]["chained"]["cagr"], "mdd": table[name]["chained"]["mdd"],
               "sharpe": table[name]["chained"]["sharpe"]}
        out[name] = {k: {"b": got[k], "c12": want[k], "diff": got[k] - want[k]} for k in want}
        bad += [f"{name} {k} {got[k]:.6f} ≠ {want[k]}" for k in want if abs(got[k] - want[k]) > C12_TOL[k]]
    if bad:
        raise ValueError("C-12 공식 표와 다르다: " + "; ".join(bad))
    return out


# ---------------------------------------------------------------------------
# 표
# ---------------------------------------------------------------------------

def performance_frame(table: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> pd.DataFrame:
    rows = []
    for name, row in table.items():
        for period, s in row.items():
            rows.append({"strategy": name, "name": NAMES[name], "period": period, "period_name": PERIODS[period],
                         "start": s["start"], "end": s["end"], "trading_days": s["days"], "cum": s["cum"],
                         "cagr": s["cagr"], "mdd": s["mdd"], "sharpe": s["sharpe"]})
    order = {p: i for i, p in enumerate(PERIODS)}
    f = pd.DataFrame(rows)
    return f.sort_values(["period", "strategy"], key=lambda c: c.map(order) if c.name == "period"
                         else c.map({n: i for i, n in enumerate(NAMES)})).reset_index(drop=True)


def bear_frame(bears: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for k, b in enumerate(bears, 1):
        row = {"bear": k, "name": b["name"], "peak": b["peak"], "trough": b["trough"],
               "kospi_drawdown": b["kospi_drawdown"]}
        row.update({f"return_{n}": b["returns"][n] for n in NAMES})
        row.update({f"mdd_in_window_{n}": b["mdd_in_window"][n] for n in NAMES})
        rows.append(row)
    return pd.DataFrame(rows)


def exposure_frame(exposure: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([{"segment": seg, **v} for seg, v in exposure.items()])


def nav_frame(paths: Mapping[str, pd.Series]) -> pd.DataFrame:
    days = paths["nw_cap"].index
    f = pd.DataFrame({name: p.reindex(days).to_numpy() for name, p in paths.items()}, index=days)
    if f.isna().any().any():
        raise ValueError("이은 NAV의 날짜가 판마다 다르다")
    return f.rename_axis("date").reset_index()


# ---------------------------------------------------------------------------
# 그림 (matplotlib, PNG)
# ---------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": FONT, "axes.unicode_minus": False, "font.size": 9,
                         "svg.fonttype": "none", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
    return plt


def signed(x: float, digits: int = 1) -> str:
    """+4.5% / -10.7% (맑은 고딕에 U+2212 빼기 기호가 없어 그림에는 '-'를 쓴다)."""
    return f"{x * 100:+.{digits}f}%"


def _style(ax, percent: bool = False) -> None:
    from matplotlib.ticker import FuncFormatter
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.grid(axis="y", color=GRID, linewidth=0.75, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=MUTED, labelcolor=MUTED, length=0, labelsize=8.5)
    if percent:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))


def _spread(ys: Sequence[float], gap: float) -> np.ndarray:
    """라벨 높이를 순서는 지키고 서로 gap 이상 떨어지게 옮긴다 (전체를 원래 높이 쪽으로 가운데 맞춤)."""
    y = np.asarray(ys, dtype=float)
    order = np.argsort(y)
    pos = y[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos -= (pos - y[order]).mean()
    out = np.empty_like(pos)
    out[order] = pos
    return out


def _end_labels(ax, ends: Mapping[str, tuple[pd.Timestamp, float, str]], x_text: pd.Timestamp, gap: float) -> None:
    """선 끝 점 (계열 색, 면 색 고리)과 값 라벨 (글자는 잉크 색). 라벨이 겹치면 띄우고 가는 연결선을 긋는다."""
    names = list(ends)
    ys = _spread([ends[n][1] for n in names], gap)
    for n, y_text in zip(names, ys):
        x, y, text = ends[n]
        ax.plot([x], [y], marker="o", markersize=6, markerfacecolor=COLORS[n], markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=5, clip_on=False)
        if abs(y_text - y) > gap * 0.05:
            ax.plot([x, x_text], [y, y_text], color=AXIS, linewidth=0.75, zorder=4, clip_on=False)
        ax.text(x_text, y_text, " " + text, va="center", ha="left", color=INK, fontsize=8.5, clip_on=False)


def _header(fig, title: str, subtitle: str, names: Sequence[str]) -> None:
    from matplotlib.lines import Line2D
    fig.text(0.075, 0.975, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.075, 0.935, subtitle, ha="left", va="top", fontsize=8.5, color=INK2)
    handles = [Line2D([0], [0], color=COLORS[n], linewidth=2, solid_capstyle="round") for n in names]
    fig.legend(handles, [NAMES[n] for n in names], loc="upper left", bbox_to_anchor=(0.068, 0.905), ncol=len(names),
               frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=1.6, columnspacing=1.4)


def fig_nav_drawdown(paths: Mapping[str, pd.Series], bands: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
                     title: str, subtitle: str, out: Path, x_pad_days: int, year_ticks: bool = True) -> None:
    """위: 누적 NAV, 아래: 고점 대비 낙폭. 회색 띠 = 하락 구간. 선 끝 값과 판별 최대 낙폭 점에 라벨."""
    plt = _plt()
    import matplotlib.dates as mdates
    names = ("nw_cap", "ew_kospi", "kospi")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.0, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    fig.subplots_adjust(left=0.075, right=0.80, top=0.85, bottom=0.07, hspace=0.12)
    start = min(p.index[0] for p in paths.values())
    end = max(p.index[-1] for p in paths.values())
    for a, b in bands:
        for ax in (a1, a2):
            ax.axvspan(a, b, color=BAND, linewidth=0, zorder=0)
    for n in reversed(names):  # nw_cap을 맨 위에
        p = paths[n]
        dd = (p / p.cummax() - 1.0) * 100.0
        z = 3 if n == "nw_cap" else 2
        a1.plot(p.index, p.to_numpy(), color=COLORS[n], linewidth=1.5, solid_joinstyle="round",
                solid_capstyle="round", zorder=z)
        a2.plot(dd.index, dd.to_numpy(), color=COLORS[n], linewidth=1.5, solid_joinstyle="round",
                solid_capstyle="round", zorder=z)
    _style(a1)
    _style(a2, percent=True)
    lo = min(float(p.min()) for p in paths.values())
    hi = max(float(p.max()) for p in paths.values())
    x_text = end + pd.Timedelta(days=x_pad_days)
    # 끝 값 = 끝 NAV − 1 (누적, C-12와 같은 기준: nw_cap은 첫 체결 직전 1)
    _end_labels(a1, {n: (paths[n].index[-1], float(paths[n].iloc[-1]),
                         f"{SHORT[n]} {signed(float(paths[n].iloc[-1]) - 1.0)}") for n in names},
                x_text, gap=(hi - lo) * 0.075)
    # 최대 낙폭 점 (라벨은 점 오른쪽, 같은 높이)
    low = 0.0
    for n in names:
        p = paths[n]
        dd = (p / p.cummax() - 1.0) * 100.0
        t = dd.idxmin()
        low = min(low, float(dd.loc[t]))
        a2.plot([t], [dd.loc[t]], marker="o", markersize=6, markerfacecolor=COLORS[n], markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=5, clip_on=False)
        a2.annotate(f"{SHORT[n]} {dd.loc[t]:.1f}%", (t, dd.loc[t]), xytext=(7, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8, color=INK, annotation_clip=False, zorder=6,
                    bbox={"boxstyle": "square,pad=0.15", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85})
    a1.set_ylabel("누적 NAV (시작 = 1)", color=MUTED, fontsize=8.5)
    a2.set_ylabel("고점 대비 낙폭", color=MUTED, fontsize=8.5)
    a2.set_ylim(low - 6.0, 3.0)
    a1.set_xlim(start, end + pd.Timedelta(days=2))
    if year_ticks:
        a2.xaxis.set_major_locator(mdates.YearLocator(base=2))
        a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        from matplotlib.ticker import FuncFormatter
        a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11)))
        a2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{mdates.num2date(v).month}월"))
    _header(fig, title, subtitle, names)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)


def fig_exposure(e: pd.DataFrame, summary: Mapping[str, Mapping[str, Any]], out: Path) -> None:
    """리밸런싱 주의 E = min(E_RL, E_M8)(파랑, 맨 위)와 E_RL(진회색)·E_M8(회색).
    파란 선 위로 보이는 회색 선이 그 주에 E를 정하지 않은 쪽이다."""
    plt = _plt()
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    rl_ink = INK2
    fig, ax = plt.subplots(figsize=(8.0, 4.1))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.70, bottom=0.10)
    for seg in SEGMENTS:
        g = e[(e["segment"] == seg) & e["executed"] & e["rebalance"]].sort_values("date")
        ax.step(g["date"], g["e_m8"] * 100.0, where="post", color=MUTED, linewidth=1.5, zorder=1)
        ax.step(g["date"], g["e_rl"] * 100.0, where="post", color=rl_ink, linewidth=1.5, zorder=2)
        ax.step(g["date"], g["e"] * 100.0, where="post", color=COLORS["nw_cap"], linewidth=1.5, zorder=3)
    _style(ax, percent=True)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a, b = summary["2016_2025"], summary["2026"]
    fig.text(0.075, 0.965, "nw_cap 주식 비중 E (리밸런싱 주)", ha="left", va="top", fontsize=12, fontweight="bold",
             color=INK)
    fig.text(0.075, 0.905, "E = min(E_RL, E_M8). 파란 선 위로 보이는 회색 선이 그 주에 E를 정하지 않은 쪽이다. "
             "2026은 현금에서 새로 시작했다.", ha="left", va="top", fontsize=8.5, color=INK2)
    fig.text(0.075, 0.855, f"E를 정한 쪽: 2016~2025 리밸런싱 {a['rebalances']}번 중 RL {a['rl_lower']}번·M8 "
             f"{a['m8_lower']}번, 2026 {b['rebalances']}번 중 RL {b['rl_lower']}번·M8 {b['m8_lower']}번 (나머지는 둘이 같음).",
             ha="left", va="top", fontsize=8.5, color=INK2)
    handles = [Line2D([0], [0], color=c, linewidth=2) for c in (COLORS["nw_cap"], rl_ink, MUTED)]
    fig.legend(handles, ["E (nw_cap 주식 비중)", "E_RL (RL 정책)", "E_M8 (M8 변동성 상한)"], loc="upper left",
               bbox_to_anchor=(0.068, 0.81), ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=1.6,
               columnspacing=1.4)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# 쓰기
# ---------------------------------------------------------------------------

def _write_text(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))  # 줄 끝은 LF 그대로


def _write_csv(f: pd.DataFrame, path: Path) -> None:
    f.to_csv(path, index=False, lineterminator="\n", encoding="utf-8", float_format="%.10g")


def config(made: str) -> dict[str, Any]:
    """설정 사본 (R-10): 입력, 정의, nw_cap 규칙 상수, 그림 설정."""
    return {
        "run_id": RUN_ID, "made_by": MADE_BY, "made": made, "label": LABEL,
        "source": {"run_id": t7nw.SEED_RUN_ID, "files": list(INPUT_FILES)},
        "periods": {"2016_2025": "첫 체결일 2016-01-11 ~ 2025-12-30 종가", "2026": "첫 체결일 2026-01-05 ~ 2026-11-27 종가",
                    "split_year": SPLIT_YEAR},
        "cash": "CD 91일물 (FRED IR3TIB01KRM156N 월평균, cd91_monthly.csv), 연율을 달력일로 복리",
        "same_exposure_weight": "구간마다 nw_cap positions의 1 − CASH 평균",
        "bear_markets": {"rule": "코스피 종합이 고점에서 20% 넘게 내린 구간, 고점일 → 저점일 종가",
                         "depth": BEAR_DEPTH, "lookback_trading_days": BEAR_LOOKBACK,
                         "windows": [{"name": n, "peak": a, "trough": b} for n, a, b in BEAR_MARKETS],
                         "changed": "2026-12-07 사용자 요청. 12/6판은 동일가중 코스피가 15% 이상 내린 구간"},
        "c12_table": C12_TABLE, "c12_tolerance": C12_TOL,
        "nw_cap": {"model_id": t7nw.MODEL_ID, "holdings": t7nw.N, "exit_rank_greater_than": t7nw.N + t7nw.BAND,
                   "rebalance_every_weeks": t7nw.EVERY, "constructor": t7nw.CONSTRUCTOR,
                   "exposure": "리밸런싱 주 E = min(E_RL, E_M8), 사이 주 주식 합이 E_M8을 넘으면 E_M8로 줄인다",
                   "forward_start": str(t7nw.START.date())},
        "prereg": {"path": "configs/prereg.yaml", "sha256": t7rl.sha256(PREREG_PATH)},
        "figures": {"dpi": DPI, "font": FONT, "colors": COLORS, "surface": SURFACE},
    }


def write(res: Mapping[str, Any], out: Path, commit: str, made: str) -> list[str]:
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    _write_text(out / "git_commit.txt", commit)
    _write_text(out / "config.yaml", yaml.safe_dump(config(made), allow_unicode=True, sort_keys=False))
    _write_csv(performance_frame(res["table"]), out / "tables" / "performance.csv")
    _write_csv(bear_frame(res["bear_markets"]), out / "tables" / "bear_markets.csv")
    _write_csv(exposure_frame(res["exposure"]), out / "tables" / "exposure.csv")
    _write_csv(nav_frame(res["paths"]), out / "tables" / "daily_nav_chained.csv")
    bands = [(pd.Timestamp(b["peak"]), pd.Timestamp(b["trough"])) for b in res["bear_markets"]]
    fig_nav_drawdown({n: res["paths"][n] for n in COLORS}, bands,
                     "nw_cap과 비교 기준: 누적 NAV와 낙폭 (2016-01 ~ 2026-11)",
                     "현금 CD 91일물. 2016~2025와 2026은 각각 현금에서 시작해 이었다. 회색 띠는 코스피 종합이 "
                     "고점에서 20% 넘게 내린 하락장이다.", out / "figures" / "nav_drawdown.png", x_pad_days=120)
    p26 = {n: res["segments"][n]["2026"] for n in COLORS}
    bands26 = [(a, b) for a, b in bands if b >= p26["nw_cap"].index[0]]
    fig_nav_drawdown(p26, bands26, "2026년: 누적 NAV와 낙폭 (1/5 ~ 11/27)",
                     "현금 CD 91일물. nw_cap은 첫 체결 비용 포함, 비교 기준은 비용 없음.",
                     out / "figures" / "nav_2026.png", x_pad_days=8, year_ticks=False)
    fig_exposure(res["e_path"], res["exposure"], out / "figures" / "exposure.png")
    files = ["config.yaml", "git_commit.txt", "tables/performance.csv", "tables/bear_markets.csv",
             "tables/exposure.csv", "tables/daily_nav_chained.csv", "figures/nav_drawdown.png", "figures/nav_2026.png",
             "figures/exposure.png"]
    metrics = {
        "run_id": RUN_ID, "made_by": MADE_BY, "made": made, "label": LABEL,
        "source": {"run_id": t7nw.SEED_RUN_ID, "sha256": res["source_sha256"]},
        "definitions": "src/portfolio/b09_report.py 머리말 (C-12 공식 계산과 같은 정의)",
        "equity_weight": res["weights"], "strategies": {n: {"name": NAMES[n], **res["table"][n]} for n in NAMES},
        "c12_check": res["c12_check"], "bear_markets": res["bear_markets"], "exposure": res["exposure"],
        "files": files,
    }
    _write_text(out / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=1) + "\n")
    return ["metrics.json", *files]


def clear_generated(out: Path) -> None:
    """이 코드가 쓴 것만 지운다 (report.md 등 사람이 쓴 파일은 그대로)."""
    for name in GENERATED:
        p = out / name
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="B-09 탐색 리포트의 표·그림 (nw_cap)")
    ap.add_argument("--out", default=str(OUT), help=f"결과 폴더 (기본 reports/{RUN_ID})")
    ap.add_argument("--overwrite", action="store_true", help="이 코드가 쓴 파일이 있으면 지우고 다시 쓴다 (report.md는 그대로)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if any((out / n).exists() for n in GENERATED):
        if not a.overwrite:
            raise SystemExit(f"{out}에 이미 결과가 있다. 다시 만들려면 --overwrite")
    commit = _git_commit()  # 결과 폴더를 쓰기 전에 (R-10)
    res = compute()
    if any((out / n).exists() for n in GENERATED):
        clear_generated(out)
    files = write(res, out, commit, str(today_kst()))
    t = res["table"]
    print(f"{RUN_ID} → {out}")
    print(f"{'판':28s} {'2016~2025':>10s} {'2026':>8s} {'CAGR':>7s} {'MDD':>7s} {'샤프':>6s}")
    for n in NAMES:
        c = t[n]["chained"]
        print(f"{NAMES[n]:28s} {t[n]['2016_2025']['cum']:>+10.2%} {t[n]['2026']['cum']:>+8.2%} "
              f"{c['cagr']:>7.2%} {c['mdd']:>7.2%} {c['sharpe']:>6.3f}")
    print(f"C-12 공식 표와 같음 (4판 × 5값). 파일 {len(files)}개")
    return res


if __name__ == "__main__":
    main(sys.argv[1:])
