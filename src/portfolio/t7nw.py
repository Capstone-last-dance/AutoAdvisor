r"""run_weekly 4·5단계 (2026-12-04 신호일부터): B forward 모델 nw_cap의 공식 목표 비중 (B 소유).

결정 (2026-11-30 사용자, PM 승인 DEC-39 2026-12-01)
- "우리의 forward model로는 nw_cap을 사용하자", "A안으로 가자. 즉 portfolio에서 표시되는 주식 비중은 nw_cap 모델의
  비중으로 결정되는 걸로" → START(12/4) 신호일부터 공식 positions/{t}.parquet(대시보드 '모델 포트폴리오', forward 기록)을
  이 규칙으로 만든다. 그 전 신호일은 사전등록 버퍼 규칙 그대로다 (weekly.m4_step). B 병행 T7-80-C53은 11/27로 끝낸다.
- 공식 성과 평가는 2026-11-27 종가까지다. 11/30 이후 forward 기록은 대시보드에 보유 종목을 넘기는 용도이고 성과 평가에
  넣지 않는다. nw_cap 규칙은 explore/b09/goal_turnover.py (목표 실험 3)에서 나왔다.
- "두번의 forward test는 사후 기록으로 nw_cap을 사용한 값으로 교체하자" → 11/20·11/27 forward 기록(마감 후 기록)은
  nw_cap 사후 기록으로 본다. 값은 2026 nw_cap 백테스트를 11/27 종가까지 이은 목표다 (reports/20261130_B_nwcap/forward/,
  src/portfolio/t7nw_report.py). 실제 보유 재생에 이 두 기록을 넣어 12/4는 11/27 보유에서 이어진다.
  forward 기록 자체(ft-late-* 태그·positions)는 바꾸지 않는다 (12/1 D 제안, PM DEC-39. 6.8절 '커밋한 신호는 고치지 않는다').

규칙 (목표 실험 3 nw_cap과 같다. 같은 입력이면 build_positions_capped와 같은 positions, tests/portfolio/test_t7nw.py)
- 순위: 종목마다 rank_score를 ML 신호일(ml_signals_from부터, 게시된 정식 forward 태그 + t) 중 최근 4개 평균으로 바꾸고
  U_t 안에서 다시 매긴다 (t7c53.smoothed_signals와 같다).
- 격주: START를 0번으로 신호일(주마다 마지막 거래일)을 센다. 기록이 빠진 주도 센다. 짝수 번째가 리밸런싱 주다.
- 실제 보유: 공식 기록(positions_from부터, 정식 태그)을 현금 100%에서 C 엔진(사전등록 비용, M9)에 차례로 넣은 t 종가 보유.
  START 전 신호일 중 정식 기록이 없는 11/20·11/27은 nw_cap 사후 기록으로 채운다 (정식 기록이 있으면 그것을 쓰고, 다르면 경고).
  사후 기록을 읽지 못하면 멈춘다 (대체 규칙 없음. 저장소 파일이라 다시 받아 다시 실행한다).
  기록이 없는 주는 리밸런싱 없이 직전 보유를 유지한다 (weekly.m4_step과 같다).
- 리밸런싱 주: 버퍼 규칙(보유 중 rank ≤ 180 유지, 120종목까지 rank ≤ 120을 순위대로 더함, 같은 비중) → crash_flag·M9 쿨다운
  차단 → 종목 10%·업종 30% 한도 → 모든 종목에 E = min(E_RL, E_M8)을 곱한다.
- 사이 주: 목표 = t 종가 실제 보유 비중 (U_t 밖·차단 종목 0, 한도 넘는 몫만 줄임, E를 다시 곱하지 않음). 주식 합이 그 주
  E_M8을 넘으면 E_M8로 줄인다 (줄인 몫은 현금). exposure 열 = 직전 리밸런싱 주 E (줄였으면 E_M8과 작은 쪽).
- E_M8 = M8 Step 4~5 (코스피 200 20일 변동성 목표, 0.30~1, 모멘텀 붕괴 국면 0.70 상한).
- E_RL = T7-80-RL의 고정 PPO 정책(폴드 2026, 5시드 행동 평균, reports/20261120_B_t7rl)이 리밸런싱 결정일에 정한 비중.
  관측은 t7rl과 같다: 바구니(T7-80, E = 1) 가격 특성 8개 + VIX 2개 + 내부 장부 비중.
  - 바구니 가격 = 고정 2011~2025 → 2026 1/2~11/27 (DEC-38 2026 실행의 E = 1 바구니, 고정) → 다리: 11/27 종가 보유를 그대로
    든 가격 (forward 바구니 첫 체결일 종가까지) → forward E = 1 바구니 NAV (START부터 같은 순위·격주, 현금에서 시작, C 엔진).
    11/20·11/27 forward 기록은 마감 후 기록(ft-late-*)이라 정식 태그 읽기에 없다. 그래서 forward 바구니는 START부터다.
  - 내부 장부: 2026-01-02 비중 0.466107에서 시작해 2026 결정 24개(고정)와 forward 결정을 따른다 (현금 CD 91일물).
    지난 forward 결정은 실행 때마다 다시 계산한다 (정책은 결정적이다. FRED 값이 늦게 들어오면 달라질 수 있어 로그에 남긴다).
  - 미국 값: FRED VIXCLS·BAA10Y·DEXKOUS·NASDAQCOM. 2025년까지는 고정 파일, 그 뒤는 실행 때 내려받는다 (data/raw/fred,
    FRED_API_KEY가 있으면 API, 없으면 fredgraph.csv. 실패하면 지난 내려받기 파일). CD 91일물은 2026-11까지 고정, 그 뒤는 내려받기.
    값이 있는 행이 없는 응답과 캐시보다 짧은 응답으로는 캐시를 덮지 않는다 (A #108 리뷰).
  - E_RL 입력(FRED·정책·고정 파일)을 읽지 못하면 (RlInputUnavailable) E_RL = 1로 보고 E = E_M8로 기록하고 deviation으로
    남긴다 (RECORD_WITHOUT_RL. M9가 없을 때의 PM 11/9 결정과 같은 방식, PM 승인 DEC-39).
    계산 중 다른 오류(코드·데이터 문제)는 대체하지 않고 멈춘다. 기록·태그 전에 멈춰야 고칠 수 있다 (A #108 리뷰).
- 기록: positions 9.3절 열 (constructor = buffer, exposure = 위 E, regime_mc = M8 Step 5), CASH 행 포함, 합 1.

고정 입력 reports/20261130_B_t7nw/ (src/portfolio/t7nw_freeze.py가 만든다, SHA-256은 manifest.json).
11/20·11/27 사후 기록 reports/20261130_B_nwcap/forward/positions/ (src/portfolio/t7nw_report.py가 만든다, 같은 폴더 manifest.json).
환경 점검 (run_weekly 전에): python -m src.portfolio.t7nw --check [--date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common import io
from src.portfolio import t7c53, t7rl, weekly
from src.portfolio.buffer_rule import buffer_rule_weights
from src.portfolio.buffer_wf_report import daily_nav
from src.portfolio.engine_adapter import engine_inputs
from src.portfolio.params import BufferRuleParams, RiskLayerParams
from src.portfolio.risk_layer import (check_invariants, compute_regime_mc, market_state, positions_frame,
                                      risk_layer_weights)

MODEL_ID = "nw_cap"
START = pd.Timestamp("2026-12-04")  # 공식 비중을 nw_cap으로 만드는 첫 신호일 (t7c53.END와 같다)
N, BAND, EVERY = 120, 60, 2  # 보유 120, 청산 rank > 180, 격주
CONSTRUCTOR = "buffer"
TOL = 1e-12
RUN_ID = "20261130_B_t7nw"
RUN_DIR = io.ROOT / "reports" / RUN_ID
FROZEN_FILES = ("inputs/basket_px_2026.csv", "inputs/basket_hold_20261127.csv", "inputs/decisions_2026.csv",
                "inputs/cd91_2026.csv")
BRIDGE_FROM = pd.Timestamp("2026-11-27")  # 2026 바구니 가격의 마지막 날 (= 다리의 시작 종가)
CD91_FROZEN_LAST = pd.Period("2026-11", freq="M")  # 2026 실행이 쓴 CD 91일물 마지막 달 (10월 값으로 채움)
FRED_DIR = io.ROOT / "data" / "raw" / "fred"
CD91_SERIES = "IR3TIB01KRM156N"
FRED_SERIES = (*t7rl.US_SERIES, CD91_SERIES)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRED_API = "https://api.stlouisfed.org/fred/series/observations?series_id={}&api_key={}&file_type=json"
US_WARN_DAYS, US_MAX_DAYS = 4, 10  # 결정일과 쓴 미국 날짜(VIX)의 간격: 넘으면 경고, 더 넘으면 E_RL을 쓰지 않는다
RECORD_WITHOUT_RL = True  # E_RL 입력(RlInputUnavailable)을 못 구하면 E = E_M8로 기록하고 deviation으로 남긴다 (PM DEC-39). False면 멈춘다
PLAN_KEY = "b_nw"  # 4단계가 5단계에 넘기는 Plan
SEED_RUN_ID = "20261130_B_nwcap"  # nw_cap 결과 묶음 (t7nw_report): C 인계 + 11/20·11/27 사후 기록
SEED_DIR = io.ROOT / "reports" / SEED_RUN_ID
SEED_DATES = ("2026-11-20", "2026-11-27")  # nw_cap 사후 기록으로 보는 forward 기록 (마감 후 기록, 사용자 11/30)


class RlInputUnavailable(RuntimeError):
    """E_RL 입력(FRED·정책·고정 파일)을 구하지 못했다. E = E_M8 대체 규칙(DEC-39)은 이 오류에만 쓴다."""


class FredUnavailable(RlInputUnavailable):
    """FRED 값을 받지 못했거나 결정일에 비해 너무 오래됐다."""


def _rl_input(what: str, load: Callable[[], Any]) -> Any:
    """E_RL 입력 하나를 읽는다. 읽다가 난 오류만 RlInputUnavailable로 바꾼다 (계산 중 오류는 그대로 멈춘다, A #108 리뷰)."""
    try:
        return load()
    except RlInputUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 — 입력 읽기 한 단계만 감싼다 (SB3 버전·zip·파일·SHA 오류 형식이 여러 가지다)
        raise RlInputUnavailable(f"E_RL 입력({what})을 읽지 못했다 ({type(exc).__name__})") from exc


# ---------------------------------------------------------------------------
# 비중 규칙
# ---------------------------------------------------------------------------

def nw_buffer(buffer: BufferRuleParams) -> BufferRuleParams:
    """사전등록 버퍼 규칙에서 보유 수만 바꾼다: 진입 rank ≤ 120, 청산 rank > 180, 최대 120종목."""
    return replace(buffer, enter_rank_max=N, exit_rank_greater_than=N + BAND, max_holdings=N)


def uses(date: str | pd.Timestamp) -> bool:
    """date의 공식 비중을 nw_cap으로 만드는가 (START부터)."""
    return pd.Timestamp(date) >= START


def m8_exposure(bm_close: pd.Series, date: str | pd.Timestamp, risk: RiskLayerParams) -> float:
    """M8 Step 4~5의 E_t (snapshot.exposure, market_state_table과 같다)."""
    return float(market_state(bm_close, date, risk).exposure)


def nw_positions(inputs: weekly.ForwardInputs, held: Mapping[str, float], rebalance: bool, exposure: float,
                 cap: float | None, buffer: BufferRuleParams, risk: RiskLayerParams) -> pd.DataFrame:
    """규칙대로 t의 positions를 만든다. held = t 종가 실제 보유 비중.
    리밸런싱 주는 버퍼 규칙 같은 비중에 exposure를 곱하고, 사이 주는 held를 그대로 두되 주식 합이 cap을 넘으면 cap으로 줄인다."""
    universe = set(inputs.universe)
    if rebalance:
        w_raw = buffer_rule_weights(set(held), inputs.signals, inputs.universe, inputs.cooldown, buffer)
        mult = float(exposure)
    else:
        w_raw = pd.Series({k: v for k, v in held.items() if k in universe}, dtype="float64")
        mult = 1.0  # 이미 E가 곱해진 실제 비중
    w_raw = w_raw[w_raw > 0.0]
    tickers = [str(x) for x in w_raw.index]
    crash = dict(zip(inputs.signals["ticker"].astype(str), inputs.signals["crash_flag"]))
    blocked = np.array([(tk not in universe) or crash.get(tk, 0) == 1 or (tk in inputs.cooldown) for tk in tickers],
                       dtype=bool)
    labels = np.array([inputs.sectors.get(tk, risk.unknown_sector_label) for tk in tickers], dtype=object)
    codes = pd.factorize(labels)[0].astype(np.int64)
    w = risk_layer_weights(w_raw.to_numpy(dtype=float), blocked, codes, mult, risk, "full")
    e = float(exposure)
    if not rebalance and cap is not None and float(w.sum()) > float(cap) + TOL:
        w = w * (float(cap) / float(w.sum()))
        e = min(e, float(cap))
    cash = check_invariants(w, codes, risk, "full")
    targets = {tk: float(x) for tk, x in zip(tickers, w) if x > 0.0}
    regime = compute_regime_mc(inputs.date, bm_close=inputs.bm_close, params=risk)
    return positions_frame(inputs.date, targets, cash, CONSTRUCTOR, e, regime)


def build_positions_capped(snaps: Sequence[Any], engine: Any, buffer: BufferRuleParams, risk: RiskLayerParams,
                           exposures: Sequence[float], caps: Sequence[float], trade_every: int = EVERY,
                           to_close: bool = False) -> pd.DataFrame:
    """백테스트 규칙 (목표 실험 2·3, explore/b09/goal_robust.py와 같은 함수): t7rl.build_positions와 같고, 사이 주에도
    주식 합이 caps[i]를 넘으면 caps[i]로 줄인다. exposures[i] = i번째 신호일의 E (리밸런싱 주 min(E_RL, E_M8)을 사이 주에 편 값).
    상한이 1이면 t7rl.build_positions와 같다.
    to_close=True면 신호일 사이를 run_to_signal_close(다음 신호일 종가까지)로 잇는다. 보유 경로는 run_period와 같고,
    마지막 신호일 다음 거래일 가격 없이도 마지막 신호일 목표까지 만든다 (11/27 사후 기록용)."""
    if len(exposures) != len(snaps) or len(caps) != len(snaps):
        raise ValueError("exposures·caps와 신호일 수가 다르다")
    step = engine.run_to_signal_close if to_close else engine.run_period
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
            w_raw = buffer_rule_weights(holdings, sig, snap.tickers, snap.tickers[cooldown], buffer)
        w = np.zeros(len(snap.tickers))
        if len(w_raw):
            w[np.array([snap.index[t] for t in w_raw.index], dtype=np.int64)] = w_raw.to_numpy()
        e = float(exposures[i])
        blocked = snap.crash_flag | cooldown
        w = risk_layer_weights(w, blocked, snap.sector_code, 1.0 if hold_week else e, risk, "full")
        if hold_week and float(w.sum()) > float(caps[i]) + TOL:
            w = w * (float(caps[i]) / float(w.sum()))
            e = min(e, float(caps[i]))
        cash = check_invariants(w, snap.sector_code, risk, "full")
        targets = {str(snap.tickers[j]): float(w[j]) for j in np.flatnonzero(w > 0.0)}
        frames.append(positions_frame(snap.date, targets, cash, CONSTRUCTOR, e, snap.regime_mc))
        if i + 1 < len(snaps):
            res = step(state, targets, snap.date, snaps[i + 1].date)
            state = res.state
            obs = {t: float(v) for t, v in res.weights_obs.items() if v > 0.0}
            holdings = set(obs)
    return pd.concat(frames, ignore_index=True)


def cadence_exposures(e_rl: Sequence[float], e_m8: Sequence[float], every: int = EVERY) -> list[float]:
    """리밸런싱 주(0, every, …번째)에 E = min(E_RL, E_M8)을 정하고 사이 주는 그 값을 쓴다 (goal_turnover.cadence_e)."""
    if len(e_rl) != len(e_m8):
        raise ValueError("E_RL과 E_M8의 신호일 수가 다르다")
    return [min(float(e_rl[i - i % every]), float(e_m8[i - i % every])) for i in range(len(e_rl))]


def smoothed_by_date(current: pd.DataFrame, past: Mapping[str, pd.DataFrame], start: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """신호일마다 4주 평균 순위 signals. past 중 start 이후 t 전의 ML 신호(model_version ≠ baseline)와 t를 쓴다.
    t의 행은 t7c53.smoothed_signals와 같다. 앞 날짜의 행은 그날까지의 신호로만 만든다 (이동 평균은 과거 방향)."""
    if (current["model_version"] == "baseline").any():
        raise ValueError("신호일 t의 signals가 ML 신호가 아니다 (baseline). nw_cap은 ML 신호부터다")
    t = pd.Timestamp(pd.to_datetime(current["date"]).iloc[0])
    used = [df for d, df in sorted(past.items())
            if start <= pd.Timestamp(d) < t and not (df["model_version"] == "baseline").any()]
    allsig = pd.concat([*used, current], ignore_index=True)
    allsig["date"] = pd.to_datetime(allsig["date"])
    sm = t7rl.smooth_signals(allsig)
    return {d.strftime("%Y-%m-%d"): g.reset_index(drop=True) for d, g in sm.groupby("date")}


def basket_run(dates: Sequence[str], available: Mapping[str, weekly.ForwardInputs], end: str, engine: Any,
               buffer: BufferRuleParams, risk: RiskLayerParams) -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    """forward E = 1 바구니 (T7-80): dates(START ~ end 전 신호일) 중 입력이 있는 날마다 목표를 만들고 다음 입력일(없으면 end)
    종가까지 C 엔진으로 돌린다. 입력이 없는 주는 리밸런싱 없이 들고 간다 (격주 번호는 dates에서 센다).
    engine은 record_ledger=True로 새로 만든 엔진이다. 반환: (원장 일별 NAV (첫 체결일 ~ end), 신호일별 목표 positions).
    입력일이 없으면 빈 Series와 빈 dict."""
    kept = [d for d in dates if d in available]
    if not kept:
        return pd.Series(dtype="float64"), {}
    run = getattr(engine, "run_to_signal_close", None)
    if run is None:
        raise RuntimeError("엔진에 run_to_signal_close가 없다 (C PR #22가 필요하다)")
    state, held, frames = engine.initial_state(), {}, {}
    for d, nxt in zip(kept, [*kept[1:], end]):
        pos = nw_positions(available[d], held, list(dates).index(d) % EVERY == 0, 1.0, None, buffer, risk)
        res = run(state, weekly._targets(pos, d), d, nxt)
        state, frames[d] = res.state, pos
        held = {str(k): float(v) for k, v in res.weights_obs.items() if v > 0.0}
    return daily_nav(engine.ledger), frames


# ---------------------------------------------------------------------------
# 11/20·11/27 사후 기록 (사용자 11/30)
# ---------------------------------------------------------------------------

def seed_file(date: str) -> str:
    """사후 기록 파일 (SEED_DIR 기준 경로). t7nw 보유 재생에만 쓴다. forward 기록(ft-late-*)은 바꾸지 않는다 (PM DEC-39)."""
    return f"forward/positions/{date}.parquet"


def load_seed(run_dir: Path = SEED_DIR, verify: bool = True) -> dict[str, pd.DataFrame]:
    """11/20·11/27 nw_cap 사후 기록 {신호일: positions}. SHA-256은 run_dir/manifest.json과 맞춘다 (t7nw_report가 만든다)."""
    files = [seed_file(d) for d in SEED_DATES]
    if verify:
        t7rl.verify_files(files, run_dir)
    out = {}
    for d, f in zip(SEED_DATES, files):
        p = pd.read_parquet(run_dir / f)
        io.validate("positions", p)
        if p.empty or (pd.to_datetime(p["date"]) != pd.Timestamp(d)).any():
            raise ValueError(f"사후 기록 {f}의 날짜가 {d}가 아니다")
        out[d] = p
    return out


def _same_targets(a: pd.DataFrame, b: pd.DataFrame, date: str) -> bool:
    x, y = weekly._targets(a, date), weekly._targets(b, date)
    return x.keys() == y.keys() and all(abs(x[k] - y[k]) <= TOL for k in x)


def _with_seed(ctx, recorded: Mapping[str, pd.DataFrame], rec_dates: Sequence[str]) -> dict[str, pd.DataFrame]:
    """START 전 신호일 중 정식 기록이 없는 SEED_DATES(11/20·11/27, 마감 후 기록)는 nw_cap 사후 기록으로 채운다.
    정식 기록이 있으면 그것을 쓰고, 사후 기록과 다르면 경고한다. 사후 기록을 읽지 못하면 멈춘다: 승인된 대체 규칙이 없고
    (현금에서 시작한 기록은 태그 뒤 다시 기록할 수 없다), 저장소 파일이라 다시 받아 다시 실행하면 된다 (A #108 리뷰)."""
    out = dict(recorded)
    want = [d for d in rec_dates if d in SEED_DATES and pd.Timestamp(d) < START]
    if not want:
        return out
    try:
        seed = load_seed()
    except Exception as exc:  # 대체하지 않고 멈춘다 (도움말만 붙인다)
        raise RuntimeError(f"nw_cap 사후 기록({SEED_RUN_ID}/{seed_file('YYYY-MM-DD')}, {', '.join(want)})을 읽지 못했다 "
                           f"({type(exc).__name__}: {exc}). 저장소 파일을 다시 받아(git pull·checkout) 다시 실행한다") from exc
    used = []
    for d in want:
        if d in out:
            if not _same_targets(out[d], seed[d], d):
                ctx.log.warning("4단계 B nw_cap: %s 정식 기록이 nw_cap 사후 기록과 다르다. 정식 기록으로 재생한다", d)
            continue
        out[d] = seed[d]
        used.append(d)
    if used:
        ctx.log.info("4단계 B nw_cap: %s는 nw_cap 사후 기록(%s)으로 보유를 재생한다", ", ".join(used), SEED_RUN_ID)
    return out


# ---------------------------------------------------------------------------
# E_RL: 바구니 가격, 미국 값, 장부
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Frozen:
    """2026 실행에서 고정한 forward 입력 (reports/20261130_B_t7nw/inputs)."""

    px26: pd.Series  # 2026-01-02 ~ 11-27 바구니 가격 (2025 고정 가격에 이어짐)
    hold: dict[str, float]  # 2026 E = 1 바구니의 11/27 종가 보유 비중 (나머지는 현금)
    decisions: pd.DataFrame  # 2026 리밸런싱 결정일, exposure, book_weight (24행)
    cd26: pd.Series  # 2026-01 ~ 2026-11 CD 91일물 (월 → 연금리)


def load_frozen(run_dir: Path = RUN_DIR, verify: bool = True) -> Frozen:
    if verify:
        t7rl.verify_files(FROZEN_FILES, run_dir)
    d = run_dir / "inputs"
    b = pd.read_csv(d / "basket_px_2026.csv", parse_dates=["date"])
    px = pd.Series(b["px"].to_numpy(dtype=float), index=pd.DatetimeIndex(b["date"]).as_unit("ns"), name="px")
    h = pd.read_csv(d / "basket_hold_20261127.csv", dtype={"ticker": str})
    dec = pd.read_csv(d / "decisions_2026.csv", parse_dates=["date"])
    if px.index[-1] != BRIDGE_FROM or not px.index.is_monotonic_increasing:
        raise ValueError("2026 바구니 가격이 11/27에서 끝나는 오름차순이 아니다")
    if h["ticker"].duplicated().any() or (h["weight"] <= 0).any() or h["weight"].sum() > 1.0 + 1e-9:
        raise ValueError("11/27 바구니 보유 비중이 잘못됐다")
    return Frozen(px, dict(zip(h["ticker"], h["weight"].astype(float))), dec, t7rl.read_cd91(d / "cd91_2026.csv"))


def bridge_px(start_px: float, hold: Mapping[str, float], closes: pd.DataFrame, start: pd.Timestamp,
              end: pd.Timestamp) -> pd.Series:
    """start 종가의 보유(hold: 종목 → 비중, 나머지는 현금)를 end 종가까지 그대로 든 가격 (start 다음 거래일 ~ end).
    가격이 끊긴 종목(정지·폐지)은 마지막 가격으로 둔다. 비용·M9 청산은 넣지 않는다 (한 주 남짓의 다리라 근사)."""
    cols = sorted(hold)
    miss = [c for c in cols if c not in closes.columns]
    if miss:
        raise ValueError(f"다리 보유 종목이 가격 표에 없다: {miss[:5]}")
    seg = closes.loc[start:end, cols].ffill()
    if seg.empty or seg.index[0] != start:
        raise ValueError(f"가격 표에 다리 시작일 {start.date()}이 없다")
    base = seg.iloc[0]
    if base.isna().any():
        raise ValueError(f"다리 시작일 {start.date()} 종가가 없는 보유 종목이 있다")
    w = pd.Series(hold, dtype="float64")[cols]
    val = seg.div(base).mul(w, axis=1).sum(axis=1) + (1.0 - float(w.sum()))
    return (float(start_px) * val).iloc[1:].rename("px")


def assemble_px(px_frozen: pd.Series, frozen: Frozen, closes: pd.DataFrame, fwd_nav: pd.Series,
                calendar: Sequence[Any], end: str | pd.Timestamp) -> pd.Series:
    """바구니 가격 = 2011~2025 고정 + 2026 고정(~11/27) + 다리(~forward 첫 체결일) + forward E = 1 NAV. end까지 거래일마다 값이 있다."""
    end = pd.Timestamp(end)
    days = pd.DatetimeIndex(pd.to_datetime(list(calendar))).as_unit("ns").sort_values()
    px26 = frozen.px26[frozen.px26.index <= end]
    parts = [px_frozen, px26]
    if end > BRIDGE_FROM:
        fill = fwd_nav.index[0] if len(fwd_nav) else end
        if fill > end:
            raise ValueError("forward 바구니 첫 체결일이 끝날 뒤다")
        bridge = bridge_px(float(frozen.px26.iloc[-1]), frozen.hold, closes, BRIDGE_FROM, pd.Timestamp(fill))
        parts.append(bridge)
        if len(fwd_nav):
            nav = fwd_nav.astype("float64")
            nav.index = pd.DatetimeIndex(nav.index).as_unit("ns")
            tail = nav[(nav.index > fill) & (nav.index <= end)]
            parts.append((float(bridge.iloc[-1]) * tail / float(nav.iloc[0])).rename("px"))
    px = pd.concat(parts)
    px.index = pd.DatetimeIndex(px.index).as_unit("ns")
    after = px.index[px.index > px_frozen.index[-1]]
    want = days[(days > px_frozen.index[-1]) & (days <= end)]
    if not after.equals(want):
        raise ValueError("바구니 가격 날짜가 거래일 달력과 다르다 (2026 고정 가격·다리·forward NAV 확인)")
    if not np.isfinite(px.to_numpy()).all() or (px <= 0).any():
        raise ValueError("바구니 가격에 빈 값이나 0 이하 값이 있다")
    return px.rename("px")


def _env_key(name: str) -> str:
    """환경 변수 → 없으면 저장소 루트 .env(git 제외)의 NAME=값. 값은 어디에도 출력·기록하지 않는다."""
    v = os.environ.get(name, "").strip()
    if v:
        return v
    p = io.ROOT / ".env"
    if not p.exists():
        return ""
    raw = p.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, val = s.partition("=")
        if k.strip().removeprefix("export ").strip() == name:
            return val.strip().strip('"').strip("'")
    return ""


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _last_value_date(data: bytes) -> str | None:
    """fredgraph.csv 형식(날짜, 값, 빈 값은 '.')에서 값이 있는 가장 늦은 날짜(YYYY-MM-DD). 값이 하나도 없으면 None."""
    last = None
    for line in data.decode("utf-8", "replace").splitlines()[1:]:
        day, _, value = line.partition(",")
        try:
            ok = np.isfinite(float(value))
        except ValueError:
            continue
        if ok and (last is None or day.strip() > last):
            last = day.strip()
    return last


def _write_atomic(path: Path, data: bytes) -> None:
    """임시 파일에 다 쓴 뒤 바꿔 넣는다 (쓰다가 멈춰도 캐시가 반쯤 지워지지 않게)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def fred_csv(series: str, fetch: Callable[[str], bytes] = _fetch) -> bytes:
    """FRED 한 계열을 fredgraph.csv 형식(날짜, 값, 빈 값은 '.')으로 받는다. FRED_API_KEY가 있으면 API.
    실패하거나 값이 있는 행이 없으면 (빈 응답, A #108 리뷰) FredUnavailable (메시지에 주소·키를 넣지 않는다)."""
    key = _env_key("FRED_API_KEY")
    try:
        if key:
            obs = json.loads(fetch(FRED_API.format(series, key)))["observations"]
            data = (f"observation_date,{series}\n" + "".join(f"{o['date']},{o['value']}\n" for o in obs)).encode("utf-8")
        else:
            data = fetch(FRED_URL.format(series))
    except Exception as e:  # noqa: BLE001 — 키가 든 주소가 오류 문장에 섞이지 않게 형식만 남긴다
        raise FredUnavailable(f"FRED {series} 내려받기 실패 ({type(e).__name__})") from None
    head = data[:40].decode("utf-8", "replace").lower()
    if not (head.startswith("observation_date") or head.startswith("date")):
        raise FredUnavailable(f"FRED {series}: CSV가 아니다")
    if _last_value_date(data) is None:  # observations: [] 같은 빈 응답으로 캐시를 덮지 않는다
        raise FredUnavailable(f"FRED {series}: 값이 있는 행이 없다 (빈 응답)")
    return data


def fred_inputs(cache: Path = FRED_DIR, download: bool = True, fetch: Callable[[str], bytes] = _fetch
                ) -> tuple[dict[str, pd.Series], pd.Series, dict[str, Any]]:
    """(미국 4계열, CD 91일물 월 → 연금리, 기록). 내려받아 cache에 쓰고, 실패하면 cache의 지난 파일을 쓴다.
    내려받은 값이 캐시보다 짧으면(값이 있는 마지막 날이 더 이르면) 캐시를 덮지 않는다. 캐시에도 값이 없으면 멈춘다."""
    cache.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {}
    for k in FRED_SERIES:
        p = cache / f"{k}.csv"
        old = _last_value_date(p.read_bytes()) if p.exists() else None
        how = "cache"
        if download:
            try:
                data = fred_csv(k, fetch)
                if old is not None and _last_value_date(data) < old:
                    how = "cache (내려받은 값이 캐시보다 짧다)"
                else:
                    _write_atomic(p, data)
                    how = "download"
            except FredUnavailable:
                how = "cache (내려받기 실패)"
        if how != "download" and old is None:
            raise FredUnavailable(f"FRED {k}: 쓸 값이 없다 (내려받기 {'실패' if download else '안 함'}, "
                                  f"{cache.name} 캐시에 값 없음)")
        rec[k] = {"source": how, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    us = {k: t7rl.read_fred_csv(cache / f"{k}.csv") for k in t7rl.US_SERIES}
    for k, s in us.items():
        rec[k]["last"] = str(s.index[-1].date()) if len(s) else None
    cd = t7rl.cd91_from_fred_csv(cache / f"{CD91_SERIES}.csv")
    rec[CD91_SERIES]["last"] = str(cd.index[-1]) if len(cd) else None
    return us, cd, rec


def us_lag_days(raw: Mapping[str, pd.Series], decision: pd.Timestamp) -> int:
    """결정일과 그 앞 마지막 VIX 값 날짜의 간격 (달력일)."""
    vix = raw["VIXCLS"]
    before = vix.index[vix.index < pd.Timestamp(decision)]
    if len(before) == 0:
        raise FredUnavailable("결정일 앞에 VIX 값이 없다")
    return int((pd.Timestamp(decision) - before[-1]).days)


@dataclass(frozen=True)
class _Recorded:
    """2026 결정처럼 이미 정해진 E를 돌려주는 정책 자리 (장부를 이어 가는 데만 쓴다)."""

    fold: int
    e: float

    def exposure(self, x: np.ndarray, weight: float) -> tuple[float, list[int]]:
        return float(self.e), [-1] * len(t7rl.SEEDS)


def rl_path(px: pd.Series, us: pd.DataFrame, cd: pd.Series, decisions: pd.DataFrame, forward_dates: Sequence[Any],
            policy: Any, rate: float, tax: float) -> pd.DataFrame:
    """2026 결정(고정 E, 정책을 부르지 않음) 뒤에 forward_dates의 E_RL을 정책으로 정한다. 장부는 2026-01-02 비중 E_C53에서
    시작해 이어진다 (t7rl.exposure_path). 2026 결정일의 장부 비중이 고정 파일과 다르면 멈춘다. 반환: exposure_path 결과 전체."""
    d26 = list(pd.DatetimeIndex(pd.to_datetime(decisions["date"])).as_unit("ns"))
    fwd = list(pd.DatetimeIndex(pd.to_datetime(list(forward_dates))).as_unit("ns"))
    if not fwd:
        raise ValueError("forward 결정일이 없다")
    if min(fwd) <= max(d26):
        raise ValueError("forward 결정일이 2026 고정 결정일보다 뒤가 아니다")
    fixed = {d.strftime("%Y-%m-%d"): float(e) for d, e in zip(d26, decisions["exposure"])}
    fm = t7rl.feature_matrix(px, us, [*d26, *fwd])
    cdx, _ = t7rl.extend_monthly(cd, px.index[-1].to_period("M"))
    rc = t7rl.cash_daily(px.index, cdx)

    def policy_for(d: pd.Timestamp):
        key = pd.Timestamp(d).strftime("%Y-%m-%d")
        return _Recorded(t7rl.FINAL_FOLD, fixed[key]) if key in fixed else policy

    out = t7rl.exposure_path(px, fm, policy_for, rc, rate, tax)
    got = out["book_weight"].to_numpy(dtype=float)[:len(d26)]
    want = decisions["book_weight"].to_numpy(dtype=float)
    if np.max(np.abs(got - want)) > 1e-9:
        raise ValueError(f"2026 결정일 장부 비중이 고정 파일과 다르다 (최대 차이 {np.max(np.abs(got - want)):.2e})")
    return out


def rl_exposures(cfg: Mapping[str, Any], risk: RiskLayerParams, buffer0: BufferRuleParams, t: str,
                 reb_dates: Sequence[str], basket_inputs: Mapping[str, weekly.ForwardInputs], einputs: Any,
                 maps: tuple[Any, Any] | None, *, fred: Callable[[], tuple] = fred_inputs,
                 run_dir: Path = RUN_DIR, t7rl_dir: Path = t7rl.RUN_DIR) -> tuple[dict[str, float], dict[str, Any]]:
    """forward 리밸런싱 결정일 reb_dates(≤ t, 오름차순)의 E_RL과 기록.
    basket_inputs = START ~ t 전 신호일 중 신호가 있는 날의 입력 (forward E = 1 바구니), maps = M9 체결 지도 (START ~ t).
    FRED·정책·고정 파일을 읽지 못하면 RlInputUnavailable이다. 그 밖의 오류는 그대로 올린다 (대체하지 않는다)."""
    frozen = _rl_input(f"고정 파일 {run_dir.name}", lambda: load_frozen(run_dir))
    px0, raw0, cd0 = _rl_input(f"고정 파일 {Path(t7rl_dir).name}", lambda: t7rl.frozen_inputs(t7rl_dir))
    calendar = pd.DatetimeIndex(einputs.bm_close.index)
    dates = weekly.signal_dates_between(calendar, START, t)
    fwd_nav = pd.Series(dtype="float64")
    if basket_inputs:
        cooldowns, events = (None, None) if maps is None else maps
        engine = weekly.build_engine(einputs, cfg, cooldowns=cooldowns, event_liquidations=events, record_ledger=True)
        fwd_nav, _ = basket_run(dates, basket_inputs, t, engine, t7rl.t7_buffer(buffer0), risk)
    px = assemble_px(px0, frozen, einputs.closes, fwd_nav, calendar, t)
    us_new, cd_new, fred_rec = _rl_input("FRED", fred)
    raw = {k: pd.concat([raw0[k], us_new[k][us_new[k].index > t7rl.FROZEN_END]]).sort_index() for k in t7rl.US_SERIES}
    lags = {d: us_lag_days(raw, pd.Timestamp(d)) for d in reb_dates}
    stale = {d: n for d, n in lags.items() if n > US_MAX_DAYS}
    if stale:
        raise FredUnavailable(f"결정일에 비해 VIX가 너무 오래됐다: {stale}")
    us = t7rl.us_table(raw)
    cd = pd.concat([cd0, frozen.cd26[frozen.cd26.index > cd0.index.max()],
                    cd_new[cd_new.index > CD91_FROZEN_LAST]]).sort_index()
    if cd.index.has_duplicates:
        raise ValueError("CD 91일물 월이 겹친다")
    policy = _rl_input("T7-80-RL 정책", lambda: t7rl.load_policy(t7rl.FINAL_FOLD, t7rl_dir))
    rate, tax = t7rl.cost_rates(cfg)
    path = rl_path(px, us, cd, frozen.decisions, reb_dates, policy, rate, tax)
    fwd = path.iloc[len(frozen.decisions):]
    out = {d.strftime("%Y-%m-%d"): float(e) for d, e in zip(fwd["date"], fwd["exposure"])}
    rec = {"basket_px_last": str(px.index[-1].date()), "forward_basket_first_fill":
           (str(fwd_nav.index[0].date()) if len(fwd_nav) else None), "us_lag_days": lags, "fred": fred_rec,
           "book_weight": {d.strftime("%Y-%m-%d"): float(w) for d, w in zip(fwd["date"], fwd["book_weight"])},
           "actions": {d.strftime("%Y-%m-%d"): [int(r[f"a{s}"]) for s in t7rl.SEEDS] for d, (_, r) in
                       zip(fwd["date"], fwd.iterrows())}}
    return out, rec


# ---------------------------------------------------------------------------
# run_weekly 4·5단계 (weekly.m4_step·m8_step이 START부터 부른다)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Plan:
    """4단계가 정하고 5단계가 M8 함수로 positions를 만든다."""

    inputs: weekly.ForwardInputs
    held: dict[str, float]  # t 종가 실제 보유 비중
    rebalance: bool
    exposure: float  # 리밸런싱 주 min(E_RL, E_M8), 사이 주는 직전 리밸런싱 주 E
    cap: float | None  # 사이 주 상한 = E_M8(t)
    e_rl: float | None
    e_m8: float


def m4_step(ctx) -> None:
    """4단계 (START부터). 4주 평균 순위·실제 보유·E를 정해 ctx.memory[PLAN_KEY]에 넣는다."""
    cfg, buffer0, risk = weekly._load_params()
    t = ctx.date
    ctx.memory["w_raw"] = pd.Series(dtype="float64")
    ctx.memory.pop(weekly.MEMORY_KEY, None)
    ctx.memory.pop(PLAN_KEY, None)
    stub = weekly._stub_inputs(ctx, (*weekly.SIGNAL_INPUTS, *weekly.ENGINE_INPUTS))
    if stub:
        ctx.log.warning("4단계 B nw_cap: 입력 표가 스텁이라(%s) w_raw도 비운다", ", ".join(stub))
        return
    read_signals = weekly._resolve(t7c53.PAST_SIGNALS_ENTRY, "D 지난 신호")
    if read_signals is None:
        raise RuntimeError("지난 신호를 읽는 D 함수가 연결되지 않았다 (t7c53.PAST_SIGNALS_ENTRY)")
    smoothed = smoothed_by_date(ctx.read_table("signals", date=t), read_signals(t, "signals"), t7c53.first_date(cfg))
    universe, sector, index = (ctx.read_table(n) for n in ("universe", "sector", "index"))

    def inputs_at(d: str) -> weekly.ForwardInputs:
        cd = weekly._call_m9(ctx, weekly.M9_COOLDOWN_ENTRY, "쿨다운", d)
        return weekly.forward_inputs(d, smoothed[d], universe, sector, index, () if cd is None else cd)

    inputs = inputs_at(t)
    calendar = inputs.bm_close.index
    dates = weekly.signal_dates_between(calendar, START, t)
    rebalance = len(dates) % EVERY == 0
    einputs = engine_inputs(*(ctx.read_table(n) for n in weekly.ENGINE_INPUTS))
    rec_dates = weekly.signal_dates_between(calendar, weekly._positions_from(cfg), t)
    recorded = _with_seed(ctx, _recorded(rec_dates, t), rec_dates)
    held = _replayed(ctx, cfg, einputs, recorded, rec_dates, t)
    e_m8 = m8_exposure(inputs.bm_close, t, risk)
    reb = [d for k, d in enumerate([*dates, t]) if k % EVERY == 0]
    r_last = reb[-1]
    e_rl = None
    if not rebalance and r_last in recorded:
        exposure = float(recorded[r_last]["exposure"].iloc[0])  # 직전 리밸런싱 주에 기록한 E
    else:
        basket = {d: inputs_at(d) for d in dates if d in smoothed}
        maps = weekly._call_m9(ctx, weekly.M9_ENGINE_ENTRY, "체결 지도", dates[0], t) if basket else None
        e_rl = _rl_or_fallback(ctx, cfg, risk, buffer0, t, reb, basket, einputs, maps)[r_last]
        exposure = min(e_rl, m8_exposure(inputs.bm_close, r_last, risk))
    cap = None if rebalance else e_m8
    buffer = nw_buffer(buffer0)
    w_raw = (weekly.buffer_w_raw(inputs, set(held), buffer) if rebalance
             else pd.Series({k: v for k, v in held.items() if k in set(inputs.universe)}, dtype="float64"))
    ctx.memory["w_raw"] = w_raw
    ctx.memory[PLAN_KEY] = Plan(inputs, held, rebalance, exposure, cap, e_rl, e_m8)
    ctx.log.info("4단계 B nw_cap: %s %s주 (%s부터 %d번째), 보유 재생 %d종목 → w_raw %d종목, E_RL %s, E_M8 %.4f → E %.4f%s",
                 t, "리밸런싱" if rebalance else "사이", START.date(), len(dates), len(held), len(w_raw),
                 "기록값" if e_rl is None else f"{e_rl:.4f}", e_m8, exposure,
                 "" if cap is None else f", 사이 주 상한 {cap:.4f}")


def m8_step(ctx) -> None:
    """5단계 (START부터). 4단계 Plan에 M8 함수(한도·차단·E)를 적용해 positions/{t}.parquet을 쓴다."""
    cfg, buffer0, risk = weekly._load_params()
    t = ctx.date
    if "w_raw" not in ctx.memory:
        raise RuntimeError("4단계 w_raw가 없다")
    plan = ctx.memory.get(PLAN_KEY)
    if plan is None or plan.inputs.date != t:
        if not ctx.uses_stub:
            raise RuntimeError("4단계 입력이 없는데 스텁 실행도 아니다")
        from src.pipeline.run_weekly import empty_frame  # D의 스텁 형식 (9.3절 열, 0행)

        ctx.write_table("positions", empty_frame("positions"), date=t)
        ctx.log.warning("5단계 B nw_cap: 앞 단계가 스텁이라 0행 positions를 스텁으로 쓴다")
        return
    positions = nw_positions(plan.inputs, plan.held, plan.rebalance, plan.exposure, plan.cap, nw_buffer(buffer0), risk)
    path = ctx.write_table("positions", positions, date=t)
    stocks = positions.loc[positions["ticker"] != "CASH", "target_weight"]
    ctx.log.info("5단계 B nw_cap: %s %d종목, 주식 %.4f, exposure %.4f, regime_mc %d", path, len(stocks), stocks.sum(),
                 positions["exposure"].iloc[0], positions["regime_mc"].iloc[0])


def _recorded(rec_dates: list[str], t: str) -> dict[str, pd.DataFrame]:
    """positions_from ~ t 전 신호일의 공식 기록 (D past_positions, 정식 태그). 지난 신호일이 없으면 읽지 않는다."""
    if not rec_dates:
        return {}
    read = weekly._resolve(weekly.RECORDED_POSITIONS_ENTRY, "D 지난 forward positions")
    if read is None:
        raise RuntimeError("지난 forward positions를 읽는 D 함수가 연결되지 않았다 (weekly.RECORDED_POSITIONS_ENTRY)")
    return read(t)


def _replayed(ctx, cfg: Mapping[str, Any], einputs: Any, recorded: Mapping[str, pd.DataFrame], rec_dates: list[str],
              t: str) -> dict[str, float]:
    """공식 기록을 재생한 t 종가 보유 비중 (weekly._replayed_holdings와 같은 재생, 비중까지)."""
    if not rec_dates:
        return {}
    if not recorded:
        ctx.log.warning("4단계 B nw_cap: 지난 신호일 %s의 정식 forward 기록이 하나도 없어 현금 100%%에서 시작한다",
                        ", ".join(rec_dates))
        return {}
    missing = [d for d in rec_dates if d not in recorded]
    if missing:
        ctx.log.warning("4단계 B nw_cap: 정식 기록이 없는 신호일 %s는 리밸런싱 없이 직전 보유를 유지한 것으로 재생한다",
                        ", ".join(missing))
    maps = weekly._call_m9(ctx, weekly.M9_ENGINE_ENTRY, "체결 지도", rec_dates[0], t)
    cooldowns, events = (None, None) if maps is None else maps
    engine = weekly.build_engine(einputs, cfg, cooldowns=cooldowns, event_liquidations=events)
    return t7c53.replay_weights(engine, recorded, rec_dates, t)


def _rl_or_fallback(ctx, cfg, risk, buffer0, t, reb, basket, einputs, maps) -> dict[str, float]:
    """E_RL. 입력(FRED·정책·고정 파일)을 구하지 못하면(RlInputUnavailable) RECORD_WITHOUT_RL에 따라 E_RL = 1(E = E_M8)로
    보고 deviation으로 남긴다 (DEC-39). 다른 오류는 대체하지 않고 멈춘다: 코드·데이터 문제를 E_M8 기록으로 덮으면
    태그 뒤에는 다시 기록할 수 없다 (A #108 리뷰)."""
    try:
        out, rec = rl_exposures(cfg, risk, buffer0, t, reb, basket, einputs, maps)
    except RlInputUnavailable as exc:  # 공식 기록을 미루지 않는다 (상세는 로컬 로그)
        if not RECORD_WITHOUT_RL:
            raise
        cause = f"←{type(exc.__cause__).__name__}" if exc.__cause__ is not None else ""
        note = (f"{t}: nw_cap E_RL 없이 계산했다 (E = E_M8, {type(exc).__name__}{cause}). "
                "RL 입력(FRED·정책·고정 파일) 문제. DEC-39 대체 규칙, deviation log에 남긴다")
        notes = ctx.memory.setdefault(weekly.DEVIATIONS_KEY, [])
        if note not in notes:
            notes.append(note)
        ctx.log.warning("4단계 B nw_cap: %s\n%s", note, traceback.format_exc())
        return {d: 1.0 for d in reb}
    ctx.log.info("4단계 B nw_cap: E_RL %s, 장부 비중 %s, 미국 값 간격(일) %s, 바구니 가격 끝 %s, forward 바구니 첫 체결 %s",
                 out, {k: round(v, 4) for k, v in rec["book_weight"].items()}, rec["us_lag_days"],
                 rec["basket_px_last"], rec["forward_basket_first_fill"])
    late = {d: n for d, n in rec["us_lag_days"].items() if n > US_WARN_DAYS}
    if late:
        ctx.log.warning("4단계 B nw_cap: 결정일과 마지막 VIX 날짜가 %d일보다 멀다 %s (FRED 갱신 전일 수 있다)",
                        US_WARN_DAYS, late)
    return out


# ---------------------------------------------------------------------------
# 환경 점검 (run_weekly 전에)
# ---------------------------------------------------------------------------

def check(date: str | None = None, fred_dir: Path = FRED_DIR, download: bool = True) -> dict[str, Any]:
    """date(기본: index 마지막 거래일)를 리밸런싱 결정일로 보고 E_RL을 계산해 본다. 파일은 쓰지 않는다 (FRED 받아 두기만).
    11/20·11/27 사후 기록 파일도 확인한다. START 뒤 날짜는 forward 바구니가 필요해 run_weekly 리허설로 확인한다."""
    try:
        seed = load_seed()
    except (OSError, ValueError) as e:
        raise SystemExit(f"nw_cap 사후 기록을 읽지 못했다 ({SEED_DIR.relative_to(io.ROOT).as_posix()}, {e}). "
                         "B가 python -m src.portfolio.t7nw_report로 만들어 PR에 넣는다") from None
    seed_rec = {d: {"stocks": int((p["ticker"] != "CASH").sum()),
                    "stock_weight": float(p.loc[p["ticker"] != "CASH", "target_weight"].sum()),
                    "exposure": float(p["exposure"].iloc[0])} for d, p in seed.items()}
    cfg, buffer0, risk = weekly._load_params()
    tables = {n: io.read_table(n) for n in weekly.ENGINE_INPUTS}
    einputs = engine_inputs(*(tables[n] for n in weekly.ENGINE_INPUTS))
    t = date or einputs.bm_close.index[-1].strftime("%Y-%m-%d")
    if pd.Timestamp(t) > START:
        raise SystemExit(f"{t}는 START({START.date()}) 뒤라 forward 바구니가 필요하다. run_weekly --rehearsal로 확인한다")
    if pd.Timestamp(t) not in einputs.bm_close.index:
        raise SystemExit(f"{t}는 거래일이 아니다 (index 마지막 날 {einputs.bm_close.index[-1].date()})")
    out, rec = rl_exposures(cfg, risk, buffer0, t, [t], {}, einputs, None,
                            fred=lambda: fred_inputs(fred_dir, download=download))
    e_m8 = m8_exposure(einputs.bm_close, t, risk)
    return {"date": t, "e_rl": out[t], "e_m8": e_m8, "e": min(out[t], e_m8), "seed": seed_rec, **rec}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="nw_cap forward 환경 점검 (E_RL 계산, 파일 쓰지 않음)")
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--date", help="결정일로 볼 거래일 (기본: index 마지막 날, START 이하)")
    parser.add_argument("--fred-dir", type=Path, default=FRED_DIR, help="FRED CSV 폴더 (기본 data/raw/fred)")
    parser.add_argument("--no-download", action="store_true", help="내려받지 않고 --fred-dir의 파일만 쓴다")
    args = parser.parse_args(argv)
    res = check(args.date, args.fred_dir.resolve(), download=not args.no_download)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
