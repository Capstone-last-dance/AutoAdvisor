"""주간 기록 준비 점검 (작업 D-04·D-07). D 소유.

    python -m src.pipeline.forward_ready --date YYYY-MM-DD

신호일 t의 공식 기록(run_weekly → forward_test) 전에, 실행 PC에 필요한 것이 다 있는지 한 번에 본다.
11/13·11/20·11/27 기록을 마감 안에 못 한 원인이 "자료가 PC에 없는 걸 늦게 안 것"이라 만들었다.
API를 부르지 않고, 파일을 쓰지 않는다.

선택 점검이다: 담당자가 결과를 보고 기록을 진행한다 (기록을 막지는 않는다, PM #104 리뷰).
점검 항목 (✅ 준비됨, ⚠️ 주의, ❌ 확인 필요)
1. 마감: 신호일 다음 거래일 09:00 KST까지 남은 시간 (DEC-04). 지났으면 ❌, 12시간 안이면 ⚠️.
2. KRX 원본: data/raw/{스냅샷}/openapi 아래 일별 테이블이 그 주(t−6일~t) 평일마다, 종목 기본정보가 t에 있는지.
3. 최종 모델: ML 신호 주(ml_signals_from 이후)에는 models/final 파일과 SHA-256이 맞는지.
4. 경보 파일: M9 cooldown_at(t)에 필요한 날짜(t 포함)의 alerts/{d}.parquet가 다 있는지.
   t 당일 파일은 t 다음 날 08:00 KST 뒤에 run_daily_alerts로 만든다.
5. 공시 사전점검: PM의 disclosure_preflight가 있으면 돌려 결과를 붙인다 (신호일 15:30 전에 확인한다).
6. OpenDART 키: 일간 경보를 만들 키가 .env에 있는지 (값은 보지 않는다).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.common import io
from src.pipeline import forward_test

KST = "Asia/Seoul"
OK, WARN, FAIL = "✅", "⚠️", "❌"
DAILY_TABLES = ("kospi_dd_trd", "kosdaq_dd_trd", "stk_bydd_trd", "ksq_bydd_trd")
SIGNAL_DAY_TABLES = ("stk_isu_base_info", "ksq_isu_base_info")
SOON = pd.Timedelta(hours=12)


@dataclass
class Check:
    name: str
    status: str
    detail: str


def check_deadline(t: str, now: pd.Timestamp) -> Check:
    deadline = forward_test.commit_deadline(t)
    left = deadline - now
    when = f"마감 {deadline:%m/%d}({'월화수목금토일'[deadline.weekday()]}) {deadline:%H:%M} KST"
    if left <= pd.Timedelta(0):
        return Check("마감", FAIL, f"{when}이 지났다. 정식 기록은 할 수 없다 (마감 후 기록은 PM 승인 필요)")
    hours = left.total_seconds() / 3600
    return Check("마감", WARN if left < SOON else OK, f"{when}까지 {hours:.1f}시간 남음")


def _snapshot() -> str:
    from src.data.build_openapi import COLLECT_SNAPSHOT
    return COLLECT_SNAPSHOT


def check_krx(t: str, snapshot: str | None = None) -> Check:
    day = pd.Timestamp(t)
    raw = io.ROOT / "data" / "raw" / (snapshot or _snapshot()) / "openapi"
    week = [d for d in pd.bdate_range(day - pd.Timedelta(days=6), day) if d not in forward_test.KRX_CLOSED_DAYS]
    missing = [f"{table} {d:%m/%d}" for table in DAILY_TABLES for d in week
               if not (raw / table / f"{d:%Y-%m-%d}.json").is_file()]
    missing += [f"{table} {day:%m/%d}" for table in SIGNAL_DAY_TABLES
                if not (raw / table / f"{day:%Y-%m-%d}.json").is_file()]
    if missing:
        more = f" 외 {len(missing) - 6}개" if len(missing) > 6 else ""
        return Check("KRX 원본", FAIL, f"없는 파일 {len(missing)}개: {', '.join(missing[:6])}{more}. "
                                       "A_raw_incremental/openapi를 data/raw 스냅샷 폴더에 합친다")
    return Check("KRX 원본", OK, f"{week[0]:%m/%d}~{week[-1]:%m/%d} 일별 {len(DAILY_TABLES)}개 테이블, "
                                 f"{day:%m/%d} 기본정보 있음")


def check_model(t: str) -> Check:
    from src.models import signals
    if pd.Timestamp(t) < signals.ml_signals_from():
        return Check("최종 모델", OK, "ML 신호 시작 전이라 필요 없음 (베이스라인)")
    folder = signals.FINAL_MODEL_DIR
    hashes = folder / "final_sha256.json"
    if not hashes.is_file():
        return Check("최종 모델", FAIL, "models/final이 없다. 드라이브 final_model/models의 파일을 models/final에 넣는다")
    expected = json.loads(hashes.read_text(encoding="utf-8"))
    if signals.final_sha256(folder) != expected:
        return Check("최종 모델", FAIL, "models/final 파일의 SHA-256이 final_sha256.json과 다르다")
    return Check("최종 모델", OK, f"파일 {len(expected)}개 SHA-256 일치")


def needed_alert_dates(t: str) -> list[str]:
    """M9 cooldown_at(t)이 읽는 날짜별 경보 파일 (t 포함)."""
    from src.events import alerts
    from src.portfolio.params import load_prereg
    cooldown = int(load_prereg()["events"]["cooldown_trading_days"])
    return alerts._forward_dates(t, t, alerts.load_trading_days(), cooldown)


def check_alerts(t: str, now: pd.Timestamp, needed: Callable[[str], list[str]] = needed_alert_dates) -> Check:
    try:
        dates = needed(t)
    except Exception as exc:   # 거래일 달력(index)이 없으면 범위를 알 수 없다
        return Check("경보 파일", FAIL, f"필요한 날짜를 계산하지 못했다 ({type(exc).__name__}: {exc})")
    have = set(io.list_dates("alerts"))
    missing = [d for d in dates if d not in have]
    if not missing:
        return Check("경보 파일", OK, f"{dates[0]}~{dates[-1]} {len(dates)}일 모두 있음")
    ready_at = (pd.Timestamp(t) + pd.Timedelta(days=1, hours=8)).tz_localize(KST)
    if missing == [t]:
        when = "지금 만들 수 있다" if now >= ready_at else f"{ready_at:%m/%d %H:%M} 뒤에 만들 수 있다"
        return Check("경보 파일", WARN, f"신호일 {t}분만 없다. {when}: python -m src.pipeline.run_daily_alerts --date {t}")
    return Check("경보 파일", FAIL, f"없는 날 {len(missing)}일 ({missing[0]}~{missing[-1]}). "
                                    f"run_daily_alerts --from {missing[0]} --to {missing[-1]} (신호일분은 다음 날 08:00 뒤)")


def check_disclosures(t: str) -> Check:
    try:
        module = importlib.import_module("src.data.disclosure_preflight")
    except ModuleNotFoundError:
        return Check("공시 사전점검", WARN, "src.data.disclosure_preflight가 없다. PM 브랜치에서 가져와 신호일 15:30 전에 돌린다")
    try:
        report = module.check_disclosure_inputs(date.fromisoformat(t))
    except Exception as exc:
        return Check("공시 사전점검", FAIL, f"점검 실패 ({type(exc).__name__}: {exc})")
    total = report.get("required_slots", 0)
    gaps = report.get("gaps", [])
    status = OK if report.get("ready") else FAIL
    return Check("공시 사전점검", status, f"컷오프 전 확인 {total - len(gaps)}/{total}")


def check_opendart_key() -> Check:
    try:
        from dotenv import dotenv_values
        key = (dotenv_values(io.ROOT / ".env").get("OPENDART_API_KEY") or "").strip()
    except Exception:
        key = ""
    import os
    key = key or os.environ.get("OPENDART_API_KEY", "").strip()
    if not key:
        return Check("OpenDART 키", FAIL, ".env에 OPENDART_API_KEY가 없다 (일간 경보에 필요)")
    return Check("OpenDART 키", OK, "있음")


def run_checks(t: str, now: pd.Timestamp | None = None) -> list[Check]:
    io._check_date_arg(t)
    now = now or pd.Timestamp.now(tz=KST)
    checks: list[tuple[str, Callable[[], Check]]] = [
        ("마감", lambda: check_deadline(t, now)), ("KRX 원본", lambda: check_krx(t)),
        ("최종 모델", lambda: check_model(t)), ("경보 파일", lambda: check_alerts(t, now)),
        ("공시 사전점검", lambda: check_disclosures(t)), ("OpenDART 키", check_opendart_key),
    ]
    out = []
    for name, fn in checks:
        try:
            out.append(fn())
        except Exception as exc:   # 한 항목이 깨져도 나머지는 본다
            out.append(Check(name, FAIL, f"점검 중 오류 ({type(exc).__name__}: {exc})"))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="주간 기록 준비 점검 (D-04·D-07)")
    parser.add_argument("--date", required=True, help="신호일 YYYY-MM-DD")
    args = parser.parse_args(argv)
    try:
        checks = run_checks(args.date)
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    now = pd.Timestamp.now(tz=KST)
    print(f"{args.date} 주간 기록 준비 점검 (지금 {now:%m/%d %H:%M} KST)")
    for c in checks:
        print(f"{c.status} {c.name}: {c.detail}")
    fails = sum(c.status == FAIL for c in checks)
    print("준비 끝" if not fails else f"해결할 항목 {fails}개")
    return 0 if not fails else 2


if __name__ == "__main__":
    sys.exit(main())
