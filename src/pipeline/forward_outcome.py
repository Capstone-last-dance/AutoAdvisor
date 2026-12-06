"""forward test 사후 성과 기록 (명세서 6.8절 사후 기록, 작업 D-04). D 소유.

    python -m src.pipeline.forward_outcome --date YYYY-MM-DD [--dry-run] [--kospi PATH]

신호일 t의 라벨 확정일(t+1+20거래일) 장 마감이 지나면, 기록 당시 신호·비중을 바꾸지 않고 C의 사후 성과 함수
(src.backtest.forward_outcomes.evaluate_forward_record)로 사후 열을 계산해 forward_log.csv의 그 행에 채운다.

- 신호·비중은 게시된 정식 태그 ft-*에서 읽는다 (forward_test.past_tables). 마감 후 기록(ft-late-*)은 forward_log에
  없어서 대상이 아니다.
- 라벨은 C build_labels를 그 신호일 하나에 대해 메모리에서 계산한다. 공용 labels.parquet는 고치지 않는다 (C 11/30).
- 접근 정책은 configs/prereg.yaml의 holdout_signal_range·holdout_open_date로 만든다 (c11_report.check_open과 같다).
- 비중이 있는 기록은 같은 C 엔진으로 기록된 비중을 재생하고, PM M9 engine_alerts로 쿨다운·청산을 적용한다.
  bm_return은 코스피 종합 기준이다 (DEC-39, C PR #100). A의 코스피 종합 일별 종가 파일을 benchmark_close로 넘긴다.
  기본은 files/A_files/A_kospi_plain_*/index_kospi_plain_*.parquet 중 이름이 가장 늦은 것이고 --kospi로 바꿀 수 있다.
  비중 없는 기록(11/06 등)은 bm_return이 빈칸이라 이 파일이 필요 없다.
- forward_log에는 스키마의 사후 열(mean_er_top20, mean_er_flagged, portfolio_return, bm_return)만 채운다. 원래 신호·
  커밋 해시는 그대로 둔다. 값이 없으면(결측이 있거나 비중 없는 주) 빈칸으로 두고 0으로 채우지 않는다.
  결측 건수(missing_top20·missing_flagged)는 실행 로그에만 남긴다 (C 11/30).
- 이미 채운 행은 다시 쓰지 않는다. 실행은 data/processed가 라벨 종료일까지 갱신된 뒤(주간 실행 1단계 뒤)에 한다.
- forward_log.csv는 작업 폴더에서만 바꾼다. 커밋·PR은 사람이 한다.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Sequence
from datetime import date
from functools import partial
from pathlib import Path

import pandas as pd

from src.common import io
from src.pipeline import forward_test

KST = "Asia/Seoul"
OUTCOME_COLUMNS = ("mean_er_top20", "mean_er_flagged", "portfolio_return", "bm_return")
KOSPI_CODE = "KOSPI"   # 코스피 종합. KOSPI200 파일을 --kospi로 넘기면 거부한다 (#107 C 2차 리뷰)
KOSPI_GLOB = "A_kospi_plain_*/index_kospi_plain_*.parquet"   # A 코스피 종합 (src/portfolio/t7nw_report.py와 같다)
log = logging.getLogger("forward_outcome")


class ForwardOutcomeError(RuntimeError):
    pass


def access_policy(cfg) -> "DataAccessPolicy":
    from src.common.guards import DataAccessPolicy
    split = cfg["splits"]
    start, end = (date.fromisoformat(x) for x in split["holdout_signal_range"])
    return DataAccessPolicy(date(2025, 12, 31), start, end, date.fromisoformat(split["holdout_open_date"]))


def _day(text: str) -> str:
    return (pd.Timestamp(text) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def kospi_close(path: Path | None = None) -> pd.Series:
    """코스피 종합 일별 종가 {날짜: 종가}. path가 없으면 files/A_files에서 이름이 가장 늦은 A 파일을 쓴다."""
    if path is None:
        found = sorted((io.ROOT / "files" / "A_files").glob(KOSPI_GLOB))
        if not found:
            raise ForwardOutcomeError(f"코스피 종합 파일이 없다 (files/A_files/{KOSPI_GLOB}). --kospi로 지정한다")
        path = found[-1]
    frame = pd.read_parquet(path)
    if {"date", "close"} - set(frame):
        raise ForwardOutcomeError(f"코스피 종합 파일에 date·close 열이 없다: {Path(path).name}")
    if "index_code" not in frame or not (frame["index_code"].astype(str) == KOSPI_CODE).all():
        found = sorted(frame["index_code"].astype(str).unique()) if "index_code" in frame else "열 없음"
        raise ForwardOutcomeError(f"코스피 종합 파일은 index_code가 모두 {KOSPI_CODE}여야 한다 ({found}): {Path(path).name}")
    close = pd.Series(pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float),
                      index=pd.DatetimeIndex(pd.to_datetime(frame["date"])))
    if close.index.has_duplicates:
        raise ForwardOutcomeError("코스피 종합 날짜가 중복됐다")
    log.info("코스피 종합: %s (%s ~ %s)", Path(path).name, f"{close.index.min():%Y-%m-%d}",
             f"{close.index.max():%Y-%m-%d}")
    return close.sort_index()


def evaluate(*, engine, record: dict, signals, labels, forward_log, targets, engine_alerts, now: pd.Timestamp,
             policy, horizon: int, kospi: Path | None = None):
    """C evaluate_forward_record 호출. 비중이 있는 기록만 코스피 종합 종가를 읽어 benchmark_close로 넘긴다."""
    from src.backtest.forward_outcomes import evaluate_forward_record
    benchmark = kospi_close(kospi) if int(record["has_positions"]) else None
    return evaluate_forward_record(
        engine=engine, record=record, signals=signals, labels=labels, forward_log=forward_log,
        recorded_targets=targets, engine_alerts=engine_alerts, run_at=now.to_pydatetime(), policy=policy,
        benchmark_close=benchmark, horizon=horizon,
    )


def recorded_targets(end_date: str) -> dict[str, dict[str, float]]:
    """라벨 종료일까지의 정식 기록 비중 {신호일: {종목: 비중}} (CASH 행은 엔진이 나머지로 둔다)."""
    out = {}
    for day, frame in forward_test.past_tables(_day(end_date), "positions").items():
        rows = frame[frame["ticker"] != "CASH"]
        out[day] = {str(t): float(w) for t, w in zip(rows["ticker"], rows["target_weight"]) if w}
    return out


def compute(t: str, forward_log: pd.DataFrame, now: pd.Timestamp, kospi: Path | None = None):
    """C 함수로 사후 성과를 계산한다. ForwardOutcome을 돌려준다."""
    from src.backtest.labels import LabelRules, build_labels
    from src.portfolio.engine_adapter import build_engine, engine_inputs
    from src.portfolio.params import load_prereg

    row = forward_log.loc[forward_log["signal_date"] == pd.Timestamp(t)].iloc[0]
    cfg = load_prereg()
    policy = access_policy(cfg)
    tables = {name: io.read_table(name) for name in
              ("prices", "index", "universe", "status", "delisted", "delisted_reused")}
    index = tables["index"]
    days = sorted(index.loc[index["index_code"] == "KOSPI200", "date"].dt.strftime("%Y-%m-%d").unique())
    ready = pd.Timestamp(row["label_ready_date"]).strftime("%Y-%m-%d")
    if ready not in days:
        raise ForwardOutcomeError(f"data/processed에 라벨 확정일 {ready}의 가격이 없다. 주간 실행 1단계로 갱신한 뒤 돌린다")
    rules = cfg["labels"]
    labels = build_labels(
        prices=tables["prices"], index=index, universe=tables["universe"], status=tables["status"],
        delisted=tables["delisted"], delisted_reused=tables["delisted_reused"], trading_days=days, signal_dates=[t],
        rules=LabelRules(tuple(rules["horizons_days"]), int(rules["main_horizon_days"]),
                         float(rules["crash_excess_threshold"])),
        policy=policy, allow_holdout=False, run_date=now.date(),
    ).labels
    signals = forward_test.past_tables(_day(t), "signals").get(t)
    if signals is None:
        raise ForwardOutcomeError(f"origin에 게시된 태그 ft-{t.replace('-', '')}에서 신호를 읽지 못했다")
    has_positions = int(row["has_positions"])
    targets = recorded_targets(ready) if has_positions else {}
    engine_alerts = None
    if has_positions:
        from src.events import alerts as m9
        engine_alerts = m9.engine_alerts
    engine = build_engine(engine_inputs(tables["prices"], tables["status"], index, tables["delisted"],
                                        tables["delisted_reused"]), cfg)
    return evaluate(
        engine=engine, record=row.to_dict(), signals=signals, labels=labels, forward_log=forward_log,
        targets=targets, engine_alerts=engine_alerts, now=now, policy=policy,
        horizon=int(rules["main_horizon_days"]), kospi=kospi,
    )


def run(t: str, now: pd.Timestamp | None = None, write: bool = True, compute_fn=None,
        kospi: Path | None = None) -> dict:
    """신호일 t의 사후 열을 계산해 forward_log.csv에 채운다. 채운 값을 돌려준다."""
    io._check_date_arg(t)
    compute_fn = compute_fn or partial(compute, kospi=kospi)
    now = now or pd.Timestamp.now(tz=KST)
    forward_log = io.read_table("forward_log")
    rows = forward_log.loc[forward_log["signal_date"] == pd.Timestamp(t)]
    if len(rows) != 1:
        raise ForwardOutcomeError(f"{t}는 forward_log.csv의 정식 기록이 아니다 (마감 후 기록·미기록은 대상이 아니다)")
    row = rows.iloc[0]
    if any(pd.notna(row[c]) for c in OUTCOME_COLUMNS):
        raise ForwardOutcomeError(f"{t}의 사후 열이 이미 채워져 있다. 다시 쓰지 않는다")
    ready_close = pd.Timestamp(row["label_ready_date"]).tz_localize(KST) + pd.Timedelta(hours=15, minutes=30)
    if now <= ready_close:
        raise ForwardOutcomeError(f"라벨 확정일 {ready_close:%Y-%m-%d %H:%M} KST 장 마감 뒤에 돌린다")

    outcome = compute_fn(t, forward_log, now)
    log.info("%s 사후 성과: 결측 상위20 %d건, 경보 종목 %d건", t, outcome.missing_top20, outcome.missing_flagged)
    values = {c: getattr(outcome, c) for c in OUTCOME_COLUMNS}
    clean = {c: (float(v) if v is not None and math.isfinite(v) else float("nan")) for c, v in values.items()}
    if write:
        i = rows.index[0]
        for c, v in clean.items():
            forward_log.loc[i, c] = v
        io.write_table("forward_log", forward_log)
    return clean


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward test 사후 성과 기록 (6.8절)")
    parser.add_argument("--date", required=True, help="정식 기록 신호일 YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="계산만 하고 forward_log.csv는 바꾸지 않는다")
    parser.add_argument("--kospi", type=Path, help="코스피 종합 일별 종가 parquet (기본: files/A_files의 최신 A 파일)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        values = run(args.date, write=not args.dry_run, kospi=args.kospi)
    except (ForwardOutcomeError, ValueError, FileNotFoundError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    shown = ", ".join(f"{k} {'빈칸' if math.isnan(v) else f'{v:.4f}'}" for k, v in values.items())
    print(f"{args.date} 사후 성과: {shown}" + (" (dry-run, 기록 안 함)" if args.dry_run else " → forward_log.csv에 적었다"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
