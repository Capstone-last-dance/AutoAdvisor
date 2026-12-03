r"""B-09 2026 비교: 2026년 1~11월 결과로 최종 발표 모델 고르기 (재학습 없음).

결정 (11/26, 사용자 전달)
- "홀드아웃 없이 개봉하고 그 결과로 최종 선보일 모델 고르자. 이미 다 합의된 내용이야"
  → 2026 신호일은 한 번만 여는 판정 구간이 아니라, 발표 모델을 고르는 구간이다.
- "11/30까지 받고 개봉을 12/1에" → 개봉 12/1. 공식 기록은 PM이 한다 (decisions.md, 사전등록 splits.holdout_open_date = 2026-12-01).
- "11월까지 넓히자" → 구간은 2026-01-01~11-30 신호일(마지막 신호일 11/27)이고, 성과는 11/30 종가까지다.
  (11/30 변경: 성과는 11/27 종가까지. 아래 '실행 전 고정' 참고)
- 그래서 고른 모델의 2026 수치는 유리하게 치우친다. 발표·보고서에는 '2026 결과로 고른 모델'이라고 적는다.
  고른 뒤에도 처음 보는 자료는 12/1 이후 forward 성과뿐이다.
- 가드: 1~10월 신호일은 사전등록 홀드아웃 구간이다. 그래서 사전등록 개봉일이 오늘 이전일 때만 성과를 계산한다
  (C 가드 assert_outcome_dates_allowed. t7rl.run_holdout과 같다). 11월 신호일은 forward 구간이라 가드 밖이다.
  - 11/30 개봉 (사용자 결정): B PC의 로컬 configs/prereg.yaml 개봉일을 2026-12-01에서 2026-11-30으로 바꿔 11/30에 돌린다.
    PM 파일이라 main 반영·기록은 PM 몫이다 (승인 대기). 결과 JSON inputs에 로컬 값(prereg_open_date)과
    git HEAD 값(prereg_open_date_git_head), prereg 파일 지문(prereg_sha256)을 남긴다.

실행 전 고정 (11/26, 결과를 보기 전)
- 구간: 2026-01-01~11-30 신호일. 현금 100%에서 새로 시작하고, 4주 평균 순위도 이 구간 신호로만 만든다
  (t7rl.run_holdout과 같은 코드 경로). 성과 구간은 첫 체결일 종가 ~ 2026-11-30 종가다.
  마지막 신호일(11/27)의 목표는 체결하지 않는다 (체결일이 끝날이다).
  - 11/30 변경 (사용자 "11/29까지는 나왔으니까 11월 29일까지만 기준으로 모델 성능 비교하자", 결과 보기 전, 고르기 규칙은 그대로):
    성과 끝을 11/27(금) 종가로 당긴다. 11/28·29는 주말이고, 11/30 종가는 12/1 오전에 나와 기다리지 않는다.
    신호일은 그대로 1/2~11/27이고, 11/27 목표는 그대로 체결하지 않는다 (체결일 11/30이 끝날 뒤).
    그 목표를 만들려면 엔진이 11/20→11/27 구간을 11/30까지 돌아야 해서, 목표 비중·positions·성과는 1/2~11/20(47개) 신호일로 만든다
    (11/30 첫 본 실행이 목표 비중 단계에서 이 때문에 멈췄다. 성과 계산 전이라 원장에는 계획 행만 남았다).
    4주 평균·버퍼 규칙·M9 일정은 뒤 신호를 쓰지 않아서 1/2~11/20 목표는 48개로 돌 때와 같다. M9 일정은 원래대로 11/27까지 만든다.
    11/20 목표는 11/23에 체결해 11/27 종가까지 잰다 (원래는 11/30 종가까지). 빠지는 것은 마지막 거래일 하루(11/30)뿐이다.
    끝날 규칙은 executed_and_last_period 하나로 정한다. 2025 리허설에서 두 가지를 본다.
    (1) 원래 규칙의 끝날(마지막 신호일의 체결일)을 주면 옛 호출과 같다. (2) 끝날을 마지막 신호일로 당기면 끝까지 돈 NAV의 앞부분과 같다.
  - 1~10월 부분은 t7rl.run_holdout 결과와 같아야 한다 (기준 판·C53 목표 비중과 E 결정, 실행 때 대조).
  - 11월 CD 91일물은 아직 발표 전이라 10월 값으로 채운다 (cd91_filled_months에 기록).
- 정책·E: 고정 파일 reports/20261120_B_t7rl의 폴드 2026 정책 (학습 2011~2023, 검증 2024~2025).
  RL 후보 3개는 T7-80-RL이 정한 2026 E 경로를 같이 쓴다 (탐색 H·I와 같다).
- 후보 (고를 수 있음):
  y_base  T7-80-RL: A 최종 모델 2026 신호, U_t 상위 10% 급락 표시
  y_p32   T7-80-RL-p32: 급락 점수·표시만 PM pair32 2026 점수 (폴드 2026). 탐색 I 통과 판. 점수가 없으면 뺀다
  y_n120  T7-120-RL: 보유 120 (진입 ≤ 120, 청산 > 180, 최대 120). 탐색 H CAGR 최고 판 (10년 MDD 16.4%로 탈락했던 판)
- 비교 (고르지 않음): y_c53 T7-80-C53 (E 0.466107 고정), y_e1 바구니 E = 1, 코스피 종합 100%·46.6% + 현금.
  - 11/27 추가 (결과 보기 전, 비교만이라 고르기에 영향 없음): k_wbase 코스피 종합 w + 현금.
    w = 1 − 기준 판(y_base) 2026 목표 현금 비중 평균. 평균은 체결한 신호일(마지막 11/27 빼고) 목표로 잰다
    (buffer_wf_report.summary의 mean_cash와 같은 식). 나머지는 CD 91일물, 매일 같은 비중, 비용 없음 (bench_ew.py 주식 40% 판과 같은 식).
    후보별 평균 주식 비중도 JSON(equity_match)에 남긴다.
  - 11/30 추가 (C 요청 #95, 결과 보기 전, 비교만이라 고르기에 영향 없음): y_pre 사전등록 전략 = 버퍼 규칙 + M8 + M9.
    B-07 buffer_wf_report의 buffer_full과 같은 함수·매개변수(run_buffer_rule, mode full)에 A 2026 신호 원본(4주 평균 없음)과
    후보와 같은 M9·엔진을 넣는다. 2025 리허설에서 같은 코드로 2016~2025를 다시 만들어 공식 positions
    (wf_20261118_B_buffer_wf_full)와 같은지 본다.
- 지표: 현금 = CD 91일물 (t7rl_report.cd91_adjust). 기간 수익률, CAGR(연율), MDD, 샤프, 월별 수익률.
  샤프 = 일간 (수익 − CD 91일물) 평균 ÷ 표준편차 × √252. 화면과 표는 CD 91일물만 보인다. 현금 0 값은 JSON에만 둔다.
- 통과: 기준(y_base) 대비 1~11월 CAGR이 높고 1~11월 MDD가 크지 않다.
- 고르기: 통과 판 중 1~11월 CAGR 최고. 0.05%p 안이면 2016~2025 MDD가 작은 판. 통과한 판이 없으면 T7-80-RL.
- 한계: 11개월 한 구간이다. 후보 차이(2016~2025 기준 연 +0.3~0.4%p)는 11개월 우연 폭보다 작을 수 있다.
- 참고: 11월 신호의 20거래일 라벨은 12월에 끝난다. C의 라벨 지표(G1·G2)는 10/30 신호까지만 잴 수 있다.

입력 (12/1 실행 전에 준비)
- 데이터: data/processed가 2026-11-27 종가까지 (A 공유 폴더 11/27판. 11/30 변경 전에는 11/30 종가)
- --signals RUN_ID  A 최종 모델(A-08)의 2026 신호 signals/wf_{RUN_ID}.parquet (1~11월 신호일 전부, U_t 전부, signals 스키마)
- --m9 RUN_ID       PM M9 2026 경보 alerts/wf_{RUN_ID}.parquet (1~11월). 'none'이면 M9 없이 돈다 (후보 모두 같은 조건, 기록에 남김)
- --p32 RUN_ID      (선택) PM pair32 2026 점수 signals/wf_{RUN_ID}.parquet (1~11월). A 2026 신호와 종목·순위가 같고 급락 열만 다르다
- --kospi PATH      (선택) 코스피 종합 (11/27까지). 없으면 files/A_files/A_kospi_plain_*/index_kospi_plain_*.parquet 중 이름이 가장 늦은 것
- FRED 5계열: explore/b09/runs/y2026/fred/*.csv (11/26 API로 받아 둠, 고정 입력과 겹치는 구간 차이 0).
  RL 특성은 결정일보다 앞선 미국 날짜의 값을 쓴다. 마지막 결정일(11/20) 앞 값이 모자라면 다시 받는다.
  이 PC에서는 fred.stlouisfed.org가 응답하지 않아 API 키(저장소 루트 .env의 FRED_API_KEY, git 제외)로 받는다.

실행 (저장소 루트, main 체크아웃, PowerShell. main의 src/portfolio/t7rl.py를 쓴다):
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\t7rl_2026.py --signals <A run_id> --m9 <PM run_id> [--p32 <PM run_id>] --check
  .\.venv\Scripts\python.exe -I -X utf8 explore\b09\t7rl_2026.py --signals <A run_id> --m9 <PM run_id> [--p32 <PM run_id>]
  --check: 입력만 확인한다 (목표 비중·성과를 계산하지 않는다). 12/1 전에도 된다.
  --rehearsal-2025: 같은 코드 경로를 2025년에 돌려 고정 리허설 값과 같은지, 구간을 늘려도 앞부분이 같은지,
                    C에 넘길 positions 형식이 맞는지, 사전등록 전략이 B-07 공식 positions와 같은지만 본다
                    (성과를 새로 보이지 않는다).
결과: explore/b09/runs/y2026/ (y2026_runs.csv, y2026_judgment.json, nav_daily.csv, nav_daily_cash0.csv, positions/,
      ledger_y2026.jsonl)
  - positions/{후보}.parquet: C에 넘길 후보별 목표 비중 (9.3절 positions, 신호일마다 CASH 행 포함·합 1).
    11/30 변경 뒤에는 체결하는 신호일 1/2~11/20(47개)만 들어간다 (11/27 행 없음).
    11/29 추가 (PM 요청, 결과 보기 전, 고르기에 영향 없음): 성과를 재기 전에 파일로 쓰고 다시 읽어, C 재생 함수
    (c11_report.replay_candidate)가 거부하는 조건으로 확인한다. 어기면 그 파일을 지우고 멈춘다.
    파일 SHA-256은 y2026_judgment.json의 positions_files에 남긴다 (C가 입력 지문으로 대조).
  - nav_daily.csv: CD 91일물 보정 일별 NAV (후보 + 코스피 비교). nav_daily_cash0.csv: 후보별 현금 0% 엔진 NAV (보정 전).
    11/30 추가 (C 요청 #95, 결과 보기 전): C가 재생한 현금 0% NAV와 날마다 맞대려고 남긴다. 두 파일 모두 첫 체결일 ~ 성과 끝날(11/30 변경 뒤 11/27)이고
    정규화하지 않은 엔진 값이다 (첫 체결 직전 NAV 1에서 시작). 파일 지문은 y2026_judgment.json의 nav_files,
    FRED 파일 경로·지문은 inputs.fred에 남긴다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from dataclasses import replace
from io import BytesIO  # 표준 라이브러리 io (아래 src.common.io와 다르다)
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import io  # noqa: E402
from src.common.guards import GuardViolation, assert_outcome_dates_allowed  # noqa: E402
from src.portfolio import t7rl  # noqa: E402
from src.portfolio import t7rl_report as rr  # noqa: E402
from src.portfolio.buffer_rule import run_buffer_rule  # noqa: E402
from src.portfolio.buffer_wf_report import period_end, replay  # noqa: E402
from src.portfolio.engine_adapter import build_engine, engine_inputs  # noqa: E402
from src.portfolio.env_check_report import (FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE, TABLES, feature_table,  # noqa: E402
                                            kospi200, members_by_date, signal_dates)
from src.portfolio.params import PREREG_PATH, BufferRuleParams, RiskLayerParams, load_prereg  # noqa: E402
from src.portfolio.risk_layer import CASH  # noqa: E402
from src.portfolio.rl_data import build_snapshots  # noqa: E402
from src.portfolio.rl_fold_report import ENGINE_TABLES, m9_schedule  # noqa: E402

OUT = REPO / "explore" / "b09" / "runs" / "y2026"
LEDGER = OUT / "ledger_y2026.jsonl"
FRED_DIR = OUT / "fred"
CD91_SERIES = "IR3TIB01KRM156N"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRED_API = "https://api.stlouisfed.org/fred/series/observations?series_id={}&api_key={}&file_type=json"
KOSPI_GLOB = "A_kospi_plain_*/index_kospi_plain_*.parquet"
P32_TEST_RUN = "20261119_PM_pair32_B_test"  # 2025 리허설용 (2016~2025 시험 점수)
PRE_OFFICIAL_RUN = "20261118_B_buffer_wf_full"  # B-07 공식 사전등록 전략 positions (2016~2025). 리허설에서 같은 코드로 대조
SIGNAL_END = "2026-11-27"  # 11월 마지막 신호일 (11/26 사용자: 11월까지 넓힘)
PERF_END = pd.Timestamp("2026-11-27")  # 성과 끝 11/27 종가 (11/30 변경, 사용자: 11/29까지 나온 데이터. 원래 11/30 종가)
N120 = 120
TIE = 0.0005
TOL = 1e-12
SUM_TOL = 1e-9  # C c11_report.replay_candidate의 '합 1' 허용 오차 (prereg risk_layer.invariant_tolerance와도 같다)
BASE = "y_base"
# id: (설명, 고를 수 있음, 바꾼 것 수)
VARIANTS = {
    "y_base": ("T7-80-RL (A 최종 모델 급락 표시)", True, 0),
    "y_p32": ("T7-80-RL-p32 (급락 점수·표시만 PM pair32)", True, 1),
    "y_n120": ("T7-120-RL (보유 120, 청산 > 180)", True, 1),
    "y_c53": ("T7-80-C53 (E 0.466107 고정, 비교)", False, 0),
    "y_e1": ("바구니 E = 1 (참고)", False, 0),
    "y_pre": ("사전등록 전략 (버퍼 규칙 + M8 + M9, 비교)", False, 0),
}
KOSPI_MIX = {"k_mix": (t7rl.E_C53, "코스피 종합 46.6% + 현금"), "k_100": (1.0, "코스피 종합 100%")}
# 2016~2025 walk-forward (CD 91일물) 참고값: 탐색 H·I 결과 파일
CONTEXT_10Y = {"y_base": "gate/runs/g_base.json", "y_p32": "gate/runs/g_p32.json",
               "y_n120": "boost/runs/b00_x60_n120.json", "y_c53": "boost/runs/c53.json"}


def ledger_row(row: dict) -> None:
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row}, ensure_ascii=False, default=float) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def today_kst():
    return pd.Timestamp.now(tz="Asia/Seoul").date()


def prereg_open_in_head() -> str | None:
    """git HEAD의 configs/prereg.yaml 개봉일. 로컬 파일을 바꿔 돌렸는지 결과에 남기려고 읽는다 (git이 없으면 None)."""
    import subprocess

    import yaml

    try:
        out = subprocess.run(["git", "show", "HEAD:configs/prereg.yaml"], cwd=REPO, capture_output=True, check=True).stdout
        return str(yaml.safe_load(out.decode("utf-8"))["splits"]["holdout_open_date"])
    except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError):
        return None


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%".replace("+-", "−")


def head(df: pd.DataFrame, last: pd.Timestamp) -> pd.DataFrame:
    """신호일 last까지의 행 (구간을 늘린 실행의 앞부분을 짧은 실행과 맞대기 위한 것)."""
    return df[pd.to_datetime(df["date"]) <= last].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------------

def read_signals(run_id: str, dates: list[str]) -> pd.DataFrame:
    sig = io.read_table("signals", run_id=run_id)
    sig["date"] = pd.to_datetime(sig["date"])
    sig = sig[sig["date"].isin(pd.to_datetime(dates))].reset_index(drop=True)
    got = sorted(sig["date"].dt.strftime("%Y-%m-%d").unique())
    if got != list(dates):
        missing = sorted(set(dates) - set(got))
        raise SystemExit(f"{run_id}: 신호일 {len(missing)}개가 없다 (앞 3개 {missing[:3]})")
    return sig


def same_keys_rank(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """pair32 점수가 A 신호와 종목·순위가 같고 급락 열만 다른지 (탐색 I와 같은 확인)."""
    a = a.sort_values(["date", "ticker"]).reset_index(drop=True)
    b = b.sort_values(["date", "ticker"]).reset_index(drop=True)
    return bool(len(a) == len(b) and a[["date", "ticker", "rank"]].equals(b[["date", "ticker", "rank"]])
                and np.array_equal(a["rank_score"].to_numpy(), b["rank_score"].to_numpy()))


def p32_snaps(snaps: list, p32: pd.DataFrame) -> list:
    """snaps의 crash_prob·crash_flag만 pair32 값으로 바꾼 스냅샷 (순위·쿨다운·업종은 그대로)."""
    by = {d: g.set_index("ticker")[["crash_prob", "crash_flag"]] for d, g in p32.groupby("date")}
    out = []
    for s in snaps:
        g = by[pd.Timestamp(s.date)].reindex(s.tickers)
        if g.isna().any().any():
            raise ValueError(f"{s.date}: pair32에 없는 U_t 종목이 있다")
        out.append(replace(s, crash_prob=g["crash_prob"].to_numpy(dtype=np.float64),
                           crash_flag=g["crash_flag"].to_numpy() == 1))
    return out


def _env_key(name: str) -> str:
    """환경 변수 → 없으면 저장소 루트 .env(git 제외)의 NAME=값. 값은 어디에도 출력·기록하지 않는다."""
    v = os.environ.get(name, "").strip()
    if v:
        return v
    p = REPO / ".env"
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
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fred_files(download: bool, refresh: tuple[str, ...] = ()) -> dict[str, Path]:
    """FRED 5계열 CSV. 없거나 refresh에 든 계열은 내려받는다: FRED_API_KEY(환경 변수 또는 저장소 .env)가 있으면
    FRED API(api.stlouisfed.org), 없으면 fredgraph.csv. API로 받은 값도 fredgraph.csv와 같은 형식(날짜, 값, 빈 값은 '.')으로
    쓴다. 키는 어디에도 남기지 않는다."""
    FRED_DIR.mkdir(parents=True, exist_ok=True)
    key = _env_key("FRED_API_KEY")
    out = {}
    for k in t7rl.US_SERIES + (CD91_SERIES,):
        p = FRED_DIR / f"{k}.csv"
        if not p.exists() or k in refresh:
            url = FRED_URL.format(k)
            how = ("FRED_API_KEY(무료 키)를 저장소 루트 .env(FRED_API_KEY=<키>)나 환경 변수에 넣고 다시 실행하거나, "
                   f"다른 네트워크의 브라우저로 {url} 을 받아 {p} 로 둔다.")
            if not download:
                raise SystemExit(f"FRED 파일이 없거나 오래됐다: {p}\n{how}")
            print(f"  FRED {k} 내려받는 중 ({'API' if key else 'fredgraph.csv'}) ...", flush=True)
            try:
                if key:
                    obs = json.loads(_fetch(FRED_API.format(k, key)))["observations"]
                    data = (f"observation_date,{k}\n" + "".join(f"{o['date']},{o['value']}\n" for o in obs)).encode("utf-8")
                else:
                    data = _fetch(url)
            except Exception as e:  # noqa: BLE001 — 받는 길을 알려 주고 멈춘다 (키가 든 주소는 보이지 않는다)
                raise SystemExit(f"FRED {k} 내려받기 실패 ({type(e).__name__}).\n{how}") from None
            head_ = data[:40].decode("utf-8", "replace").lower()
            if not (head_.startswith("observation_date") or head_.startswith("date")):
                raise SystemExit(f"FRED {k}: CSV가 아니다 (앞부분 {head_!r}).\n{how}")
            p.write_bytes(data)
        out[k] = p
    return out


def load_fred(paths: dict[str, Path]) -> tuple[dict[str, pd.Series], pd.Series, dict]:
    us = {k: t7rl.read_fred_csv(paths[k]) for k in t7rl.US_SERIES}
    cd = t7rl.cd91_from_fred_csv(paths[CD91_SERIES])
    rec = {k: {"path": p.relative_to(REPO).as_posix(), "sha256": sha256(p),
               "last": (str(us[k].index[-1].date()) if k in us else str(cd.index[-1]))}
           for k, p in paths.items()}
    return us, cd, rec


def fred_short(raw: dict[str, pd.Series], last_decision: pd.Timestamp) -> list[str]:
    """마지막 결정일 앞 값이 모자란 미국 계열. us_features는 결정일보다 앞선 마지막 미국 날짜(4계열 합집합 달력)의
    값을 쓰므로, 그 날짜까지 모든 계열에 값이 있어야 하고 그 날짜가 결정일에서 5일 안이어야 한다."""
    union = sorted(set().union(*[set(v.index) for v in raw.values()]))
    before = [d for d in union if d < last_decision]
    need = before[-1]
    short = [k for k, v in raw.items() if v.index[-1] < need]
    if need < last_decision - pd.Timedelta(days=5):
        short = list(raw)
    return short


def kospi_file(arg: str | None) -> Path:
    if arg:
        return Path(arg).resolve()
    found = sorted((REPO / "files" / "A_files").glob(KOSPI_GLOB))
    if not found:
        raise SystemExit("코스피 종합 파일이 없다 (--kospi로 준다)")
    return found[-1]


# ---------------------------------------------------------------------------
# 목표 비중과 성과
# ---------------------------------------------------------------------------

def period_positions(dates, snaps, p32, make_engine, calendar, cfg, px_before, raw, cd, policy, risk, pre_snaps):
    """build_period(T7-80-RL·C53·E = 1) 뒤에 같은 E 경로로 p32·보유 120 목표 비중을 만든다.

    pre_snaps: 4주 평균 전 원본 신호의 스냅샷. 사전등록 전략(y_pre, 비교)을 B-07 buffer_full과 같은 함수로 만든다."""
    run = t7rl.build_period(dates, snaps, make_engine, calendar, cfg, px_before, raw, cd, policy)
    es = t7rl.expand(run.decisions["exposure"].tolist(), len(dates))
    base_buf = BufferRuleParams.from_prereg(cfg)
    buf80 = t7rl.t7_buffer(base_buf)
    buf120 = replace(base_buf, enter_rank_max=N120, exit_rank_greater_than=N120 + t7rl.BAND, max_holdings=N120)
    pos = {"y_base": run.positions["t7rl"]}
    if p32 is not None:
        pos["y_p32"] = t7rl.build_positions(p32_snaps(snaps, p32), make_engine(False), buf80, risk, es)
    pos["y_n120"] = t7rl.build_positions(snaps, make_engine(False), buf120, risk, es)
    pos["y_c53"] = run.positions["t7c53"]
    pos["y_e1"] = run.positions["t7e1"]
    # 사전등록 전략: 버퍼 규칙(사전등록 매개변수) + M8(E_t는 Step 4~5) + M9. buffer_wf_report의 buffer_full과 같은 호출
    pos["y_pre"] = run_buffer_rule(pre_snaps, make_engine(False), base_buf, risk, "full").positions
    return run, pos


def positions_format(p: pd.DataFrame, dates) -> dict:
    """C에 넘길 후보 비중이 9.3절 positions 형식인지 본다. 어기면 ValueError, 맞으면 요약을 돌려준다.

    C 재생 함수(c11_report.replay_candidate, 11/29 PM 전달)가 거부하는 조건을 그대로 쓴다.
    - 9.3절 스키마: 열·자료형·constructor·regime_mc 값 (io.validate)
    - (신호일, 종목) 중복 없음, 비중은 유한한 0 이상
    - 신호일마다 CASH 행이 하나 있고 비중 합이 1 (오차 SUM_TOL 안)
    - 신호일이 dates와 같다. 마지막 신호일 목표도 행으로 둔다 (체결하지 않는 것은 C가 처리한다)
    """
    io.validate("positions", p)
    if p.empty:
        raise ValueError("행이 없다")
    d = pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    tk = p["ticker"].astype(str).to_numpy()
    w = p["target_weight"].to_numpy(dtype=np.float64)
    errs = []
    dup = int(pd.DataFrame({"d": d, "t": tk}).duplicated().sum())
    if dup:
        errs.append(f"(신호일, 종목) 중복 {dup}행")
    if not np.isfinite(w).all() or (w < 0.0).any():
        errs.append("비중에 음수나 유한하지 않은 값이 있다")
    n_cash = pd.Series(tk == CASH).groupby(d).sum()
    if (n_cash != 1).any():
        errs.append(f"CASH 행이 하나가 아닌 신호일 {int((n_cash != 1).sum())}개")
    gap = (pd.Series(w).groupby(d).sum() - 1.0).abs()
    if (gap > SUM_TOL).any():
        errs.append(f"비중 합이 1이 아닌 신호일 {int((gap > SUM_TOL).sum())}개 (최대 차 {gap.max():.3g})")
    got = sorted(set(d))
    want = sorted(pd.to_datetime(list(dates)).strftime("%Y-%m-%d"))
    if got != want:
        errs.append(f"신호일이 다르다 (빠짐 {sorted(set(want) - set(got))[:3]}, 더 있음 {sorted(set(got) - set(want))[:3]})")
    if errs:
        raise ValueError("; ".join(errs))
    cash = w[tk == CASH]
    return {"rows": int(len(p)), "signal_dates": len(got), "max_sum_gap": float(gap.max()),
            "cash_min": float(cash.min()), "cash_max": float(cash.max())}


def write_positions(p: pd.DataFrame, dates, target) -> dict:
    """후보 비중을 parquet로 쓰고 다시 읽어, 읽은 값이 쓴 값과 같고 C에 넘길 형식인지 본다 (positions_format).

    target: 파일 경로(본 실행) 또는 BytesIO(2025 리허설, 파일을 남기지 않는다)."""
    positions_format(p, dates)
    p.to_parquet(target, index=False)
    if isinstance(target, BytesIO):
        target.seek(0)
    back = pd.read_parquet(target)
    if not back.equals(p.reset_index(drop=True)):
        raise ValueError("parquet로 쓰고 다시 읽은 값이 원래 목표 비중과 다르다")
    return positions_format(back, dates)


def _positions_norm(p: pd.DataFrame) -> pd.DataFrame:
    """positions 비교용: 자료형을 맞추고 (신호일, 종목) 순으로 정렬한다."""
    q = pd.DataFrame({"date": pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
                      "ticker": p["ticker"].astype(str).to_numpy(), "constructor": p["constructor"].astype(str).to_numpy(),
                      "regime_mc": p["regime_mc"].to_numpy(dtype=np.int64),
                      "target_weight": p["target_weight"].to_numpy(dtype=np.float64),
                      "exposure": p["exposure"].to_numpy(dtype=np.float64)})
    return q.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def positions_diff(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """두 positions가 같은지: 신호일·종목·constructor·regime_mc는 그대로 같고, 비중·E는 차이 TOL 안."""
    x, y = _positions_norm(a), _positions_norm(b)
    keys = ["date", "ticker", "constructor", "regime_mc"]
    out = {"rows": [int(len(x)), int(len(y))], "signal_dates": [int(x["date"].nunique()), int(y["date"].nunique())],
           "same_keys": bool(len(x) == len(y) and x[keys].equals(y[keys]))}
    if out["same_keys"]:
        out["max_weight_diff"] = float((x["target_weight"] - y["target_weight"]).abs().max())
        out["max_exposure_diff"] = float((x["exposure"] - y["exposure"]).abs().max())
    out["same"] = bool(out["same_keys"] and out["max_weight_diff"] <= TOL and out["max_exposure_diff"] <= TOL)
    return out


def exposure_diff(a: pd.DataFrame, b: pd.DataFrame, dates) -> dict:
    """신호일마다 E_t·regime_mc가 같은지. M8 Step 4~5는 코스피 200으로만 정해져 시작 보유와 상관없다."""
    want = sorted(pd.to_datetime(list(dates)).strftime("%Y-%m-%d"))

    def by_date(p: pd.DataFrame) -> pd.DataFrame:
        q = _positions_norm(p)
        g = q.groupby("date")[["exposure", "regime_mc"]]
        if (g.nunique() > 1).any().any():
            raise ValueError("한 신호일에 E_t나 regime_mc가 여럿이다")
        return g.first().reindex(want)

    x, y = by_date(a), by_date(b)
    if x.isna().any().any() or y.isna().any().any():
        return {"same": False, "dates": len(want), "missing_dates": True}
    de = float((x["exposure"] - y["exposure"]).abs().max())
    same_r = bool((x["regime_mc"] == y["regime_mc"]).all())
    return {"same": bool(de <= TOL and same_r), "dates": len(want), "max_exposure_diff": de, "regime_mc_same": same_r}


def executed_and_last_period(calendar, dates, end) -> tuple[list[str], tuple[str, str]]:
    """성과 끝날 end까지 잴 때 체결하는 신호일과 replay에 넘길 last_period (11/30 추가, 끝날 11/27로 당김).

    신호일 목표는 다음 거래일 종가에 체결한다. 체결일이 end보다 앞선 신호일만 체결하고, 체결일이 end이거나 뒤인
    신호일 목표는 체결하지 않는다 (11/26 고정 '마지막 신호일 목표는 체결하지 않는다'와 같은 규칙).
    마지막으로 체결한 목표는 end 종가까지 잰다. run_period는 next_signal_date 다음 거래일 종가까지 평가하므로
    end 전 거래일을 넘긴다 (buffer_wf_report.period_end와 같은 방식이고, 끝날만 해의 마지막 거래일 대신 end다).
    end가 마지막 신호일의 체결일이면 옛 호출(모든 신호일을 last_period 없이 replay)과 같은 run_period 호출이 된다."""
    days = pd.DatetimeIndex(pd.to_datetime(list(calendar))).sort_values()
    end = pd.Timestamp(end)
    if end not in days:
        raise ValueError(f"끝날 {end.date()}이 거래일이 아니다")
    executed = []
    for d in dates:
        after = days[days > pd.Timestamp(d)]
        if len(after) == 0 or not after[0] < end:
            break
        executed.append(d)
    if not executed:
        raise ValueError(f"끝날 {end.date()} 전에 체결하는 신호일이 없다")
    return executed, (days[days.get_loc(end) - 1].strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))


def prefix_same(a: pd.Series, b: pd.Series) -> bool:
    """a가 b의 앞부분과 같은지 (날짜가 같고 값 차이 TOL 안). 끝날을 당긴 NAV를 끝까지 돈 NAV와 맞댈 때 쓴다."""
    n = len(a)
    return bool(0 < n <= len(b) and a.index.equals(b.index[:n])
                and float(np.max(np.abs(a.to_numpy() - b.to_numpy()[:n]))) <= TOL)


def run_nav(pos: pd.DataFrame, dates: list[str], make_engine, cd: pd.Series, last_period=None):
    """다시 체결한 엔진 NAV(현금 0)와 CD 91일물 보정 NAV. last_period가 없으면 마지막 신호일 목표는 체결하지 않는다."""
    eng = make_engine(True)
    rp = replay(pos, dates, eng, last_period)
    nav = rr.as_ns(rp.nav)
    cash = rr.cash_fraction(eng.ledger)
    cd_ext, filled = t7rl.extend_monthly(cd, nav.index[-1].to_period("M"))
    return nav, rr.cd91_adjust(nav, cash, cd_ext), cash, cd_ext, filled


def stats(nav: pd.Series, start: pd.Timestamp, end: pd.Timestamp, cd: pd.Series) -> dict:
    """start 종가 ~ end 종가: 기간 수익률·CAGR(252/거래일 수)·MDD·샤프·월별 수익률."""
    s = nav[(nav.index >= start) & (nav.index <= end)]
    s = s / s.iloc[0]
    n = len(s) - 1
    r = s.pct_change().to_numpy()[1:]
    ex = r - t7rl.cash_daily(s.index, cd)[1:]
    ml = s.groupby(s.index.to_period("M")).last()
    monthly = ml / ml.shift(1).fillna(1.0) - 1.0
    return {"ret": float(s.iloc[-1] - 1.0), "cagr": float(s.iloc[-1] ** (252 / n) - 1.0),
            "mdd": float((1.0 - s / s.cummax()).max()), "sharpe": float(ex.mean() / ex.std(ddof=1) * math.sqrt(252)),
            "days": int(n), "start": str(s.index[0].date()), "end": str(s.index[-1].date()),
            "monthly": {str(p): float(v) for p, v in monthly.items()}}


def target_cash_mean(pos: pd.DataFrame, dates) -> float:
    """체결한 신호일 목표의 현금 비중 평균 (buffer_wf_report.summary mean_cash와 같은 식). 현금 = 1 − 종목 비중 합."""
    p = pos.assign(_d=pd.to_datetime(pos["date"]).dt.as_unit("ns"))
    want = pd.DatetimeIndex(pd.to_datetime(list(dates))).as_unit("ns")
    stock = p[p["ticker"] != CASH].groupby("_d")["target_weight"].sum().reindex(want, fill_value=0.0)
    seen = set(p["_d"])
    if any(d not in seen for d in want):
        raise ValueError("목표 비중에 없는 신호일이 있다")
    return float((1.0 - stock).mean())


def equity_mixes(w_base: float) -> dict[str, tuple[float, str]]:
    """기준 판 평균 주식 비중에 맞춘 판을 먼저, 그다음 고정 판(46.6%·100%)."""
    if not 0.0 < w_base <= 1.0:
        raise ValueError(f"평균 주식 비중이 0~1 밖이다: {w_base}")
    return {"k_wbase": (w_base, f"코스피 종합 {w_base:.1%} + 현금 (기준 판 평균 주식 비중)"), **KOSPI_MIX}


def kospi_navs(path: Path, days: pd.DatetimeIndex, cd: pd.Series,
               mixes: dict[str, tuple[float, str]] | None = None) -> dict[str, pd.Series]:
    mixes = KOSPI_MIX if mixes is None else mixes
    kf = pd.read_parquet(path)
    k = pd.Series(kf["close"].to_numpy(float), index=pd.DatetimeIndex(pd.to_datetime(kf["date"])).as_unit("ns"))
    kk = k.reindex(days)
    if kk.isna().any():
        raise SystemExit(f"코스피 종합에 빈 거래일이 있다 (파일 끝 {k.index[-1].date()}, 필요 {days[-1].date()}). "
                         f"A에게 {days[-1].date()}까지 파일을 받아 --kospi로 준다")
    rk = kk.pct_change().fillna(0.0).to_numpy()
    rc = t7rl.cash_daily(days, cd)
    return {name: pd.Series(np.cumprod(1.0 + w * rk + (1.0 - w) * rc), index=days) for name, (w, _) in mixes.items()}


def context_10y() -> dict[str, dict]:
    out = {}
    for k, rel in CONTEXT_10Y.items():
        p = REPO / "explore" / "b09" / "runs" / rel
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))["cd91"]["all"]
            out[k] = {"cagr_all": c["cagr"], "mdd_all": c["mdd"], "source": f"explore/b09/runs/{rel}"}
    return out


def choose(res: dict[str, dict], ctx: dict[str, dict]) -> tuple[str, list[str]]:
    base = res[BASE]
    passed = [k for k, r in res.items() if k != BASE and VARIANTS[k][1]
              and r["cagr"] > base["cagr"] and r["mdd"] <= base["mdd"]]
    if not passed:
        return BASE, passed
    best = max(res[k]["cagr"] for k in passed)
    near = [k for k in passed if res[k]["cagr"] >= best - TIE]
    return min(near, key=lambda k: (ctx.get(k, {}).get("mdd_all", 1.0), -res[k]["cagr"])), passed


# ---------------------------------------------------------------------------
# 2025 리허설 (코드 경로 확인. 성과를 새로 보이지 않는다)
# ---------------------------------------------------------------------------

def rehearsal_2025() -> dict:
    t_all = time.time()
    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    ref = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["rehearsal_2025"]
    cfg = load_prereg(PREREG_PATH)
    risk = RiskLayerParams.from_prereg(cfg)
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    all_dates = signal_dates(tables["universe"], bm.index, FIRST_SIGNAL_DATE, LAST_SIGNAL_DATE)
    dates = [d for d in all_dates if int(d[:4]) in rr.YEARS]
    sig = io.read_table("signals", run_id=rr.SIG_RUN)
    sig["date"] = pd.to_datetime(sig["date"])
    sig = sig[sig["date"].isin(pd.to_datetime(dates))].reset_index(drop=True)
    feats = feature_table(tables["prices"], bm, members_by_date(tables["universe"], dates), risk)
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    m9 = m9_schedule(rr.M9_RUN, all_dates[0], all_dates[-1])
    d25 = [d for d in dates if d.startswith("2025")]
    s25 = sig[sig["date"].dt.year == 2025].reset_index(drop=True)
    snaps = build_snapshots(d25, t7rl.smooth_signals(s25), feats, tables["universe"], tables["sector"], inputs.bm_close,
                            m9.cooldown_at, risk)
    pre25 = build_snapshots(d25, s25, feats, tables["universe"], tables["sector"], inputs.bm_close, m9.cooldown_at, risk)
    lp25 = period_end(inputs.bm_close.index, d25[-1], 2025)
    px, raw, cd91 = t7rl.frozen_inputs(run_dir)
    pol25 = t7rl.load_policy(2025, run_dir, verify=False)
    p32 = io.read_table("signals", run_id=P32_TEST_RUN)
    p32["date"] = pd.to_datetime(p32["date"])
    p32 = p32[p32["date"].isin(pd.to_datetime(d25))].reset_index(drop=True)
    checks: dict = {"pair32_same_keys_rank": same_keys_rank(s25, p32)}
    print(f"입력 읽음: 2025 신호일 {len(d25)}개, {time.time() - t_all:.0f}초", flush=True)

    def engine(ledger: bool):
        return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations)

    run, pos = period_positions(d25, snaps, p32, engine, inputs.bm_close.index, cfg, px[px.index.year <= 2024], raw, cd91,
                                pol25, risk, pre25)
    checks["record_same"] = all(run.record[k] == ref["record"][k] for k in ref["record"])
    full = {}
    for name, key in (("y_base", "t7rl"), ("y_c53", "t7c53"), ("y_e1", "t7e1")):
        nav, adj, _, cd_ext, _ = run_nav(pos[name], d25, engine, cd91, lp25)
        full[name] = (nav, adj)
        st = stats(nav, nav.index[0], nav.index[-1], cd_ext)  # 고정 리허설과 같은 식 (현금 0, 끝까지)
        checks[f"{name}_return_diff"] = abs(st["ret"] - ref[key]["return_2025"])
        checks[f"{name}_mdd_diff"] = abs(st["mdd"] - ref[key]["mdd_2025"])
        stats(adj, nav.index[0], nav.index[-1], cd_ext)  # CD 91일물 경로도 돌아가는지만
    # 변형 판: 규칙이 지켜졌는지만 본다 (성과는 계산만 하고 보이지 않는다)
    flag = {(d, t) for d, t in p32.loc[p32["crash_flag"] == 1, ["date", "ticker"]].itertuples(index=False)}
    held = pos["y_p32"][pos["y_p32"]["ticker"] != CASH]
    checks["p32_no_flagged_holdings"] = not any((pd.Timestamp(d), t) in flag for d, t in held[["date", "ticker"]].itertuples(index=False))
    n_held = pos["y_n120"][pos["y_n120"]["ticker"] != CASH].groupby("date").size()
    checks["n120_max_holdings"] = int(n_held.max())
    checks["n120_more_than_80"] = bool(n_held.mean() > pos["y_base"][pos["y_base"]["ticker"] != CASH].groupby("date").size().mean())
    for name in ("y_p32", "y_n120", "y_pre"):
        nav, adj, _, cd_ext, _ = run_nav(pos[name], d25, engine, cd91, lp25)
        stats(adj, nav.index[0], nav.index[-1], cd_ext)
        checks[f"{name}_ran"] = bool(np.isfinite(adj.to_numpy()).all())
    days = pd.DatetimeIndex(inputs.bm_close.index)
    days = days[(days >= pd.Timestamp("2025-01-06")) & (days <= pd.Timestamp(lp25[1]))]
    checks["kospi_ran"] = all(np.isfinite(v.to_numpy()).all() for v in kospi_navs(kospi_file(None), days, cd91).values())
    # 평균 주식 비중 맞춘 판 (2025는 last_period로 모든 신호일을 체결하므로 전부로 잰다). 값은 보이지 않는다
    w25 = 1.0 - target_cash_mean(pos["y_base"], d25)
    mx25 = kospi_navs(kospi_file(None), days, cd91, equity_mixes(w25))
    checks["kospi_wbase_ran"] = bool(0.0 < w25 <= 1.0 and np.isfinite(mx25["k_wbase"].to_numpy()).all()
                                     and mx25["k_mix"].equals(kospi_navs(kospi_file(None), days, cd91)["k_mix"]))
    # 사전등록 전략 (11/30): 같은 함수로 2016~2025를 다시 만들면 B-07 공식 positions와 같아야 한다.
    # 리허설 입력(시험 신호 20261117_A_wfnews, M9 20261112_PM_m9_b07_v1, 9.3절 표)은 그 실행과 지문이 같다.
    official = io.read_table("positions", run_id=PRE_OFFICIAL_RUN)
    pre_all = build_snapshots(dates, sig, feats, tables["universe"], tables["sector"], inputs.bm_close, m9.cooldown_at, risk)
    mine = run_buffer_rule(pre_all, engine(False), BufferRuleParams.from_prereg(cfg), risk, "full").positions
    checks["pre_official"] = positions_diff(mine, official)
    # 2025에 현금 100%로 새로 시작한 판(본 실행과 같은 경로)도 신호일마다 E_t·regime_mc는 공식 판과 같아야 한다
    checks["pre_2025_exposure"] = exposure_diff(pos["y_pre"], official[pd.to_datetime(official["date"]).dt.year == 2025], d25)
    # C에 넘길 positions 형식: 본 실행과 같은 write_positions (파일 대신 메모리에 쓰고 다시 읽는다)
    fmt = {}
    for name, p in pos.items():
        try:
            write_positions(p, d25, BytesIO())
            fmt[name] = "ok"
        except ValueError as e:
            fmt[name] = str(e)
    checks["positions_format"] = fmt
    checks["positions_format_ok"] = bool(len(fmt) == len(VARIANTS) and all(v == "ok" for v in fmt.values()))

    # 성과 끝날 규칙 (11/30 변경: 2026 끝날을 11/27 종가로 당김). 2025로 같은 모양만 본다 (값은 보이지 않는다)
    cal25 = pd.DatetimeIndex(inputs.bm_close.index).as_unit("ns")
    checks["end_rule_matches_period_end"] = executed_and_last_period(cal25, d25, lp25[1]) == (d25, lp25)
    nav_f, adj_f = full["y_base"]
    # (1) 끝날 = 마지막 신호일 (2026 끝날 11/27과 같은 모양): 끝까지 돈 NAV의 앞부분과 같아야 한다
    ex_c, lp_c = executed_and_last_period(cal25, d25, d25[-1])
    nav_c, adj_c, _, _, _ = run_nav(head(pos["y_base"], pd.Timestamp(ex_c[-1])), ex_c, engine, cd91, lp_c)
    checks["end_cut_rule"] = {"last_executed": ex_c[-1], "executed": len(ex_c), "last_period": list(lp_c)}
    checks["end_cut_same"] = bool(nav_c.index[-1] == pd.Timestamp(d25[-1]) and prefix_same(nav_c, nav_f)
                                  and prefix_same(adj_c, adj_f))
    # (2) 끝날 = 마지막 신호일의 체결일 (11/30 변경 전 2026 규칙과 같은 모양): 옛 호출(last_period 없음)과 같아야 한다
    fill_last = cal25[cal25 > pd.Timestamp(d25[-1])][0]
    ex_o, lp_o = executed_and_last_period(cal25, d25, fill_last)
    nav_o, adj_o, _, _, _ = run_nav(head(pos["y_base"], pd.Timestamp(ex_o[-1])), ex_o, engine, cd91, lp_o)
    nav_old, adj_old, _, _, _ = run_nav(pos["y_base"], d25, engine, cd91)
    checks["end_rule_old_same"] = bool(len(nav_o) == len(nav_old) and prefix_same(nav_o, nav_old)
                                       and prefix_same(adj_o, adj_old))

    # 구간을 늘려도 앞부분이 같은지: 2026 실행(1~11월)을 run_holdout(1~10월)과 맞대는 것과 같은 모양을 2025로 본다.
    # M9 일정·스냅샷·엔진을 구간마다 따로 만든다 (2026에서 run_holdout이 하는 것과 같다).
    cut = pd.Timestamp("2025-10-31")
    short_dates = [d for d in d25 if pd.Timestamp(d) <= cut]
    pf = {}
    for tag, dd in (("full", d25), ("short", short_dates)):
        mx = m9_schedule(rr.M9_RUN, dd[0], dd[-1])
        sx = s25[s25["date"].isin(pd.to_datetime(dd))].reset_index(drop=True)
        snx = build_snapshots(dd, t7rl.smooth_signals(sx), feats, tables["universe"], tables["sector"], inputs.bm_close,
                              mx.cooldown_at, risk)

        def ex(ledger: bool, m=mx):
            return build_engine(inputs, cfg, record_ledger=ledger, cooldowns=m.cooldowns, event_liquidations=m.liquidations)

        pf[tag] = t7rl.build_period(dd, snx, ex, inputs.bm_close.index, cfg, px[px.index.year <= 2024], raw, cd91, pol25)
    last = pd.Timestamp(short_dates[-1])
    checks["prefix_positions_same"] = all(head(pf["full"].positions[n], last).equals(pf["short"].positions[n].reset_index(drop=True))
                                          for n in ("t7rl", "t7c53", "t7e1"))
    nd = len(pf["short"].decisions)
    checks["prefix_decisions_same"] = bool(pf["full"].decisions.iloc[:nd].reset_index(drop=True)
                                           .equals(pf["short"].decisions.reset_index(drop=True)))

    ok = (checks["pair32_same_keys_rank"] and checks["record_same"] and checks["p32_no_flagged_holdings"]
          and checks["n120_max_holdings"] <= N120 and checks["n120_more_than_80"] and checks["y_p32_ran"]
          and checks["y_n120_ran"] and checks["kospi_ran"] and checks["kospi_wbase_ran"] and checks["prefix_positions_same"]
          and checks["prefix_decisions_same"] and checks["positions_format_ok"] and checks["y_pre_ran"]
          and checks["pre_official"]["same"] and checks["pre_2025_exposure"]["same"]
          and checks["end_rule_matches_period_end"] and checks["end_cut_same"] and checks["end_rule_old_same"]
          and all(checks[f"{n}_{m}_diff"] <= TOL for n in ("y_base", "y_c53", "y_e1") for m in ("return", "mdd")))
    checks["all_ok"] = bool(ok)
    print("2025 리허설 대조 (성과는 보이지 않음): " + json.dumps(checks, ensure_ascii=False, default=float), flush=True)
    print(f"{'모두 맞다' if ok else '틀린 값이 있다'} ({time.time() - t_all:.0f}초)", flush=True)
    if not ok:
        raise SystemExit(1)
    return checks


# ---------------------------------------------------------------------------
# 2026 (1~11월)
# ---------------------------------------------------------------------------

def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="B-09 2026 비교 (머리말 참고)")
    ap.add_argument("--signals", help="A 최종 모델 2026 신호 run_id")
    ap.add_argument("--m9", help="PM M9 2026 경보 run_id ('none'이면 M9 없이)")
    ap.add_argument("--p32", help="(선택) PM pair32 2026 점수 run_id")
    ap.add_argument("--kospi", help="(선택) 코스피 종합 parquet (11/30까지)")
    ap.add_argument("--check", action="store_true", help="입력만 확인 (목표 비중·성과 계산 안 함)")
    ap.add_argument("--rehearsal-2025", action="store_true", help="2025 리허설로 코드 경로만 확인")
    ap.add_argument("--no-download", action="store_true", help="FRED를 내려받지 않는다")
    a = ap.parse_args(argv)
    if a.rehearsal_2025:
        return rehearsal_2025()
    if not a.signals or not a.m9:
        ap.error("--signals와 --m9가 필요하다 (M9 없이 돌리려면 --m9 none)")
    m9_id = None if a.m9.lower() == "none" else a.m9

    cfg = load_prereg(PREREG_PATH)
    h0, h1 = cfg["splits"]["holdout_signal_range"]
    run_date = today_kst()
    if not a.check:  # 가드가 먼저다 (1~10월은 사전등록 홀드아웃 구간, run_holdout과 같다)
        try:
            assert_outcome_dates_allowed([h0, h1], policy=t7rl.holdout_access_policy(cfg), allow_holdout=True,
                                         run_date=run_date)
        except GuardViolation as e:
            raise SystemExit(f"사전등록 개봉일이 {cfg['splits']['holdout_open_date']}라 2026 성과를 계산하지 않는다 ({e}).\n"
                             "개봉일 뒤에 다시 실행한다 (개봉일은 PM이 configs/prereg.yaml splits.holdout_open_date로 정한다). "
                             "--check는 지금도 된다.") from e

    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    run_dir = t7rl.RUN_DIR
    t7rl.verify_files(sorted(t7rl.manifest(run_dir)["files"]), run_dir)
    risk = RiskLayerParams.from_prereg(cfg)
    tables = {n: io.read_table(n) for n in TABLES}
    bm = kospi200(tables["index"])
    data_end = pd.Timestamp(bm.index.max())
    if data_end < PERF_END:
        msg = (f"데이터가 {data_end.date()}에서 끝난다. 성과 끝 {PERF_END.date()} 종가까지 필요하다 "
               "(A 공유 폴더 11/27판 표를 data/processed에 둔다).")
        if not a.check:
            raise SystemExit(msg)
        print(f"  주의: {msg} 지금 있는 신호일만 확인한다.", flush=True)
    dates = signal_dates(tables["universe"], bm.index, h0, SIGNAL_END)
    sig = read_signals(a.signals, dates)
    sig_path = io.ROOT / io._relative_path("signals", None, a.signals)
    inputs_rec: dict = {"signals": {"run_id": a.signals, "sha256": sha256(sig_path),
                                    "model_version": sorted(map(str, sig["model_version"].unique()))
                                    if "model_version" in sig else None},
                        "m9": m9_id, "p32": None, "signal_dates": [dates[0], dates[-1], len(dates)],
                        "data_end": str(data_end.date()), "perf_end": str(PERF_END.date()),
                        "run_date": run_date.isoformat(), "prereg_open_date": cfg["splits"]["holdout_open_date"]}
    p32 = None
    if a.p32:
        p32 = read_signals(a.p32, dates)
        if not same_keys_rank(sig, p32):
            raise SystemExit("pair32 2026 점수와 A 2026 신호의 종목·순위가 다르다 (같은 A 신호에 급락 열만 바꾼 파일이어야 한다)")
        inputs_rec["p32"] = {"run_id": a.p32, "sha256": sha256(io.ROOT / io._relative_path("signals", None, a.p32)),
                             "changed_flags": int((sig.sort_values(["date", "ticker"])["crash_flag"].to_numpy()
                                                   != p32.sort_values(["date", "ticker"])["crash_flag"].to_numpy()).sum())}
    kpath = kospi_file(a.kospi)
    kf = pd.read_parquet(kpath, columns=["date"])
    inputs_rec["kospi"] = {"path": kpath.relative_to(REPO).as_posix() if kpath.is_relative_to(REPO) else str(kpath),
                           "sha256": sha256(kpath), "last": str(pd.to_datetime(kf["date"]).max().date())}
    if pd.Timestamp(inputs_rec["kospi"]["last"]) < PERF_END:  # 비교 판에 필요하다. 오래 돈 뒤에 멈추지 않게 먼저 본다
        msg = (f"코스피 종합이 {inputs_rec['kospi']['last']}에서 끝난다. {PERF_END.date()} 종가까지 필요하다 "
               "(A에게 받아 files/A_files/A_kospi_plain_YYYYMMDD/에 두거나 --kospi로 준다).")
        if not a.check:
            raise SystemExit(msg)
        print(f"  주의: {msg}", flush=True)
    # 11/30 변경 (끝날 11/27): 목표 비중·성과는 체결일이 끝날보다 앞선 신호일(1/2~11/20)로만 만든다.
    # 11/27 신호는 체결일(11/30)이 끝날 뒤라 성과에 들어가지 않는다. 그 목표를 만들려면 엔진이 11/20→11/27 구간을
    # 다음 체결일(11/30)까지 돌아야 해서 뺀다 (신호 파일 확인에는 48개 모두 넣었다). 4주 평균·버퍼 규칙·M9 일정은
    # 뒤 신호를 쓰지 않으므로 1/2~11/20 목표는 48개로 돌 때와 같다. M9 일정은 원래대로 끝날(11/27)까지 만든다.
    end_day = bm.index[bm.index <= PERF_END][-1]
    run_dates, lp_run = executed_and_last_period(bm.index, dates, end_day)
    inputs_rec["run_signal_dates"] = {"signals": [run_dates[0], run_dates[-1], len(run_dates)], "last_period": list(lp_run),
                                      "m9_schedule_end": str(end_day.date()),
                                      "note": "체결일이 성과 끝날보다 앞선 신호일만 쓴다 (11/27 신호는 체결일 11/30이 끝날 뒤라 뺀다)"}
    sig_run = sig[sig["date"].isin(pd.to_datetime(run_dates))].reset_index(drop=True)
    head_open = prereg_open_in_head()
    inputs_rec["prereg_open_date_git_head"] = head_open
    inputs_rec["prereg_sha256"] = sha256(Path(PREREG_PATH))
    if head_open is not None and head_open != str(cfg["splits"]["holdout_open_date"]):
        print(f"  주의: 로컬 configs/prereg.yaml 개봉일 {cfg['splits']['holdout_open_date']}이 git HEAD 값 {head_open}과 다르다 "
              "(결과 JSON inputs에 둘 다 남긴다).", flush=True)

    px0, raw0, cd0 = t7rl.frozen_inputs(run_dir)
    last_decision = pd.Timestamp(run_dates[0::t7rl.EVERY][-1])

    def fred_inputs(refresh: tuple[str, ...] = ()):
        us_, cd_new_, rec_ = load_fred(fred_files(not a.no_download, refresh))
        raw_ = {k: pd.concat([raw0[k], us_[k][us_[k].index > t7rl.FROZEN_END]]).sort_index() for k in t7rl.US_SERIES}
        return us_, cd_new_, rec_, raw_

    us, cd_new, fred_rec, raw = fred_inputs()
    short = fred_short(raw, last_decision)
    if short:
        print(f"  FRED가 마지막 결정일 {last_decision.date()} 앞까지 모자라 다시 받는다: {short}", flush=True)
        us, cd_new, fred_rec, raw = fred_inputs(tuple(short))
        short = fred_short(raw, last_decision)
        if short:
            raise SystemExit(f"FRED가 마지막 결정일 {last_decision.date()} 앞까지 없다: {short}")
    inputs_rec["fred"] = fred_rec
    cd = pd.concat([cd0, cd_new[cd_new.index > cd0.index.max()]]).sort_index()
    feats = feature_table(tables["prices"], bm, members_by_date(tables["universe"], run_dates), risk)
    inputs = engine_inputs(*(tables[n] for n in ENGINE_TABLES))
    m9 = m9_schedule(m9_id, run_dates[0], str(end_day.date()))
    inputs_rec["m9_record"] = m9.record
    snaps = build_snapshots(run_dates, t7rl.smooth_signals(sig_run), feats, tables["universe"], tables["sector"],
                            inputs.bm_close, m9.cooldown_at, risk)
    pre_snaps = build_snapshots(run_dates, sig_run, feats, tables["universe"], tables["sector"], inputs.bm_close,
                                m9.cooldown_at, risk)
    print(f"입력 읽음: 2026 신호일 {len(dates)}개 ({dates[0]}~{dates[-1]}), 실행 신호일 {len(run_dates)}개 "
          f"(~{run_dates[-1]}), 데이터 끝 {data_end.date()}, 성과 끝 {PERF_END.date()}, A {a.signals}, "
          f"M9 {m9_id}, pair32 {a.p32}, 코스피 종합 끝 {inputs_rec['kospi']['last']}, CD 91일물 마지막 달 {cd_new.index[-1]}, "
          f"{time.time() - t_all:.0f}초", flush=True)
    if a.check:
        print("확인만 했다 (목표 비중·성과 계산 안 함): " + json.dumps(inputs_rec, ensure_ascii=False, default=str))
        return {"inputs": inputs_rec}

    for k, (desc, eligible, _) in VARIANTS.items():
        if k == "y_p32" and p32 is None:
            continue
        ledger_row({"event": "plan", "id": f"y2026|{k}", "track": "2026 비교 1~11월 (발표 모델 고르기)", "change": desc,
                    "eligible": eligible, "why": "11/26 팀 합의(사용자 전달): 홀드아웃 없이 열고 2026 1~11월 결과로 "
                                                 "최종 발표 모델을 고른다 (개봉일·실행일은 결과 JSON inputs)"})

    def make_engine(ledger: bool):
        alerts = {"cooldowns": m9.cooldowns, "event_liquidations": m9.liquidations} if m9.cooldowns is not None else {}
        return build_engine(inputs, cfg, record_ledger=ledger, **alerts)

    t = time.time()
    run, pos = period_positions(run_dates, snaps, p32, make_engine, inputs.bm_close.index, cfg, px0, raw, cd,
                                t7rl.load_policy(t7rl.FINAL_FOLD, run_dir), risk, pre_snaps)
    print(f"목표 비중: {', '.join(pos)} (평균 E {run.record['mean_exposure']:.2f}, {time.time() - t:.0f}초)", flush=True)
    # 1~10월 부분 = t7rl.run_holdout (사전등록 홀드아웃 구간, C가 쓸 수 있는 공식 함수)
    off = t7rl.run_holdout(a.signals, m9_id, us, cd_new, allow_holdout=True, run_date=run_date)
    h_last = pd.Timestamp(off.dates[-1])
    nd = len(off.decisions)
    checks = {"run_holdout_same": bool(
        head(pos["y_base"], h_last).equals(off.positions["t7rl"].reset_index(drop=True))
        and head(pos["y_c53"], h_last).equals(off.positions["t7c53"].reset_index(drop=True))
        and run.decisions.iloc[:nd].reset_index(drop=True).equals(off.decisions.reset_index(drop=True))),
        "run_holdout_last_signal": str(h_last.date())}
    if not checks["run_holdout_same"]:
        raise SystemExit("1~10월 기준 판 목표 비중이 t7rl.run_holdout 결과와 다르다")

    # C에 넘길 후보 비중 (9.3절 positions): 성과를 재기 전에 파일로 쓰고, 다시 읽어 C 재생 함수가 거부하는 조건으로 본다
    (OUT / "positions").mkdir(exist_ok=True)
    pos_files = {}
    for k, p in pos.items():
        path = OUT / "positions" / f"{k}.parquet"
        try:
            fmt = write_positions(p, run_dates, path)
        except ValueError as e:
            path.unlink(missing_ok=True)  # 형식이 틀린 파일을 남기지 않는다 (잘못 넘기지 않게)
            raise SystemExit(f"{k}: C에 넘길 positions 형식이 아니다 ({e})") from e
        pos_files[k] = {"path": path.relative_to(REPO).as_posix(), "sha256": sha256(path), **fmt}
    checks["positions_format"] = "ok (C c11_report.replay_candidate 조건, 파일로 쓰고 다시 읽어 확인)"
    print(f"C 인계 positions {len(pos_files)}개 형식 확인 (신호일마다 CASH 행·합 1): "
          f"{(OUT / 'positions').relative_to(REPO).as_posix()}/", flush=True)

    cal = pd.DatetimeIndex(inputs.bm_close.index).as_unit("ns")
    end = cal[cal <= PERF_END][-1]
    first_fill = cal[cal > pd.Timestamp(dates[0])][0]
    # 11/30 변경: 끝날 11/27 → 체결은 11/20 목표까지(11/23 체결), 그 목표를 11/27 종가까지 잰다. 11/27 신호는 위에서 뺐다
    executed, lp = executed_and_last_period(cal, run_dates, end)
    if executed != run_dates or lp != lp_run:
        raise SystemExit(f"끝날 규칙이 달력마다 다르다 ({run_dates[-1]}·{lp_run} vs {executed[-1]}·{lp})")
    res, navs, navs0, cash0, extra = {}, {}, {}, {}, {}
    for k, p in pos.items():
        nav, adj, cash, cd_ext, filled = run_nav(head(p, pd.Timestamp(executed[-1])), executed, make_engine, cd, lp)
        if nav.index[-1] < end:
            raise SystemExit(f"{k}: NAV가 {end.date()}까지 닿지 않는다 (끝 {nav.index[-1].date()})")
        res[k] = stats(adj, first_fill, end, cd_ext)
        cash0[k] = {m: v for m, v in stats(nav, first_fill, end, cd_ext).items() if m != "monthly"}
        days = adj.index[(adj.index >= first_fill) & (adj.index <= end)]
        held = p[p["ticker"] != CASH].groupby("date").size()
        extra[k] = {"mean_holdings": float(held.mean()), "mean_cash": float(cash.reindex(days).ffill().mean()),
                    "cd91_filled_months": filled}
        navs[k] = adj[(adj.index >= first_fill) & (adj.index <= end)]
        navs0[k] = nav[(nav.index >= first_fill) & (nav.index <= end)]  # 현금 0% 엔진 NAV (C 재생 nav_cash0와 맞대기용)
    days = cal[(cal >= first_fill) & (cal <= end)]
    cd_k = t7rl.extend_monthly(cd, end.to_period("M"))[0]
    filled_dates = executed  # 체결한 신호일 (마지막 신호일 11/27 목표는 체결하지 않는다)
    equity = {k: 1.0 - target_cash_mean(p, filled_dates) for k, p in pos.items()}
    mixes = equity_mixes(equity[BASE])
    bench = {}
    for name, s in kospi_navs(kpath, days, cd_k, mixes).items():
        bench[name] = stats(s, first_fill, end, cd_k)
        navs[name] = s

    ctx = context_10y()
    pick, passed = choose(res, ctx)
    e = run.decisions["exposure"].to_numpy()
    rows = []
    for k, r in res.items():
        desc, eligible, nch = VARIANTS[k]
        rows.append({"id": k, "desc": desc, "eligible": eligible, "ret": r["ret"], "cagr": r["cagr"], "mdd": r["mdd"],
                     "sharpe": r["sharpe"], "mean_holdings": extra[k]["mean_holdings"], "mean_cash": extra[k]["mean_cash"],
                     "cagr_2016_2025": ctx.get(k, {}).get("cagr_all"), "mdd_2016_2025": ctx.get(k, {}).get("mdd_all"),
                     "pass": k in passed, "pick": k == pick})
    for name, r in bench.items():
        rows.append({"id": name, "desc": mixes[name][1], "eligible": False, "ret": r["ret"], "cagr": r["cagr"],
                     "mdd": r["mdd"], "sharpe": r["sharpe"], "mean_cash": 1.0 - mixes[name][0]})
    pd.DataFrame(rows).to_csv(OUT / "y2026_runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({k: v for k, v in navs.items()}).rename_axis("date").to_csv(OUT / "nav_daily.csv", encoding="utf-8")
    pd.DataFrame({k: v for k, v in navs0.items()}).rename_axis("date").to_csv(OUT / "nav_daily_cash0.csv", encoding="utf-8")
    nav_files = {f.stem: {"path": f.relative_to(REPO).as_posix(), "sha256": sha256(f), "what": what}
                 for f, what in ((OUT / "nav_daily.csv", "CD 91일물 보정 NAV (후보 + 코스피 비교)"),
                                 (OUT / "nav_daily_cash0.csv", "현금 0% 엔진 NAV (후보, 보정 전)"))}
    out = {"design": "explore/b09/t7rl_2026.py 머리말 (실행 전 고정 11/26)",
           "cash": "CD 91일물 (표·화면). 현금 0은 official_cash0", "period": [str(first_fill.date()), str(end.date())],
           "inputs": inputs_rec, "checks": checks, "positions_files": pos_files, "nav_files": nav_files,
           "executed": {"signals": [executed[0], executed[-1], len(executed)], "last_period": list(lp),
                        "rule": "체결일이 성과 끝날보다 앞선 신호일만 체결하고, 마지막 체결 목표는 끝날 종가까지 잰다 "
                                "(11/30 변경: 끝날 11/30 → 11/27)"},
           "base": BASE, "pick": pick, "passed": passed,
           "exposure_2026": {"mean": float(e.mean()), "min": float(e.min()), "max": float(e.max()),
                             "changes": int((np.abs(np.diff(e)) > 1e-12).sum()), "decisions": int(len(e))},
           "runs": {k: {**res[k], **extra[k], "desc": VARIANTS[k][0], "eligible": VARIANTS[k][1]} for k in res},
           "official_cash0": cash0, "benchmarks": bench,
           "equity_match": {"w": equity[BASE], "source": f"{BASE} 체결 신호일 목표 현금 비중 평균 (마지막 신호일 뺌)",
                            "signal_dates": len(filled_dates), "candidate_equity": equity},
           "context_2016_2025": ctx, "record": run.record,
           "seconds": round(time.time() - t_all, 1)}
    (OUT / "y2026_judgment.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for k, r in res.items():
        ledger_row({"event": "result", "id": f"y2026|{k}", "cash": "cd91", "period": out["period"], "ret": r["ret"],
                    "cagr": r["cagr"], "mdd": r["mdd"], "sharpe": r["sharpe"], "pass": k in passed, "pick": k == pick})

    print(f"\n2026 비교 (현금 = CD 91일물, {first_fill.date()} ~ {end.date()}, 평균 E {e.mean():.2f})")
    for k, r in res.items():
        c = ctx.get(k)
        ten = f" | 2016~2025 {pct(c['cagr_all'])}·{c['mdd_all']:.1%}" if c else ""
        mark = "기준" if k == BASE else ("통과" if k in passed else ("탈락" if VARIANTS[k][1] else "비교"))
        print(f"  {k:7s} 기간 {pct(r['ret'])} (CAGR {pct(r['cagr'])})·MDD {r['mdd']:.1%}·샤프 {r['sharpe']:.2f}"
              f" | 보유 {extra[k]['mean_holdings']:.0f}·현금 {extra[k]['mean_cash']:.0%}{ten} | {mark}")
    for name, r in bench.items():
        print(f"  {mixes[name][1]}: 기간 {pct(r['ret'])} (CAGR {pct(r['cagr'])})·MDD {r['mdd']:.1%}·샤프 {r['sharpe']:.2f}")
    print(f"고른 판: {pick}" + (" (T7-80-RL 그대로)" if pick == BASE else "") + f", {out['seconds']:.0f}초")
    return out


if __name__ == "__main__":
    main()
