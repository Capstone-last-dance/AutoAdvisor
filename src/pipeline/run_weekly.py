"""주간 실행기 (M11, 명세서 5.2절, 6.12절). D 소유.

    python -m src.pipeline.run_weekly --date YYYY-MM-DD
    python -m src.pipeline.run_weekly --date YYYY-MM-DD --rehearsal   # 리허설: 7단계 기록을 건너뛴다
    python -m src.pipeline.run_weekly --date YYYY-MM-DD --source-commit <해시> --late "<사유>"   # 마감 후 기록 (PM 승인)

5.2절 1~7단계를 순서대로 실행한다.
- 각 단계는 해당 모듈의 공개 함수만 호출한다. 연결된 함수가 없는 단계는 9.3절 스키마를 만족하는
  빈 스텁을 _stub/ 아래에 쓴다 (6.12절).
- 한 단계라도 실패하면 이후 단계를 실행하지 않고, 실패 단계와 오류를 logs/{date}.log에 남긴 뒤
  종료 코드 1로 끝낸다.
- 스텁이 하나라도 쓰인 실행은 forward test 커밋을 하지 않는다 (7단계).
- 선택 단계(optional, 예: 5b단계 B 병행 모델)는 실패해도 멈추지 않는다. 경고와 이탈 메모만 남기고
  공식 기록은 그대로 한다 (PM 11/20). 연결된 함수가 없으면 스텁 없이 건너뛴다.
- --rehearsal은 1~6단계만 실제로 돌리고 7단계 forward test 기록(forward_log.csv, 커밋, 태그, push)을 건너뛴다.
  지난 신호일 자료로 리허설하거나 진단용 신호를 만들 때 쓴다. 로그는 logs/{date}_rehearsal.log에 따로 남긴다.

모듈 연결: 각 단계의 `entry`에 담당 모듈의 공개 함수를 "모듈경로:함수이름"으로 적는다.
함수는 `fn(ctx: StepContext) -> None` 형태이며, 입력은 ctx.read_table로 읽고 출력은 ctx.write_table로 쓴다.
담당자와 형태를 합의하기 전에는 entry를 None으로 둔다 (R-08).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import re
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.common import io
from src.pipeline import forward_test, runlog

PROCESSED_TABLES = (
    "prices", "index", "tickers", "status", "universe", "delisted", "delisted_reused", "sector", "disclosures", "news_daily", "news",
)


@dataclass
class StepContext:
    """한 번의 주간 실행에서 단계들이 공유하는 상태."""

    date: str
    stubbed: list[str] = field(default_factory=list)   # 스텁으로 대신한 단계
    stub_tables: set[str] = field(default_factory=set)  # 이번 실행에서 _stub/에 쓴 테이블
    memory: dict = field(default_factory=dict)          # 저장하지 않는 중간값 (4단계 w_raw)
    log: logging.Logger = field(default_factory=lambda: logging.getLogger("run_weekly"))
    source_commit: str | None = None                    # 신호를 만든 코드의 커밋 (DEC-04)
    rehearsal: bool = False                             # True면 7단계 forward test 기록을 건너뛴다
    late: str | None = None                             # 마감 후 기록 사유 (PM 승인, forward_test.record의 late)

    @property
    def uses_stub(self) -> bool:
        return bool(self.stubbed)

    def read_table(self, name: str, **kwargs) -> pd.DataFrame:
        # 이번 실행에서 스텁으로 쓴 테이블은 _stub/에서 읽는다
        return io.read_table(name, stub=name in self.stub_tables, **kwargs)

    def write_table(self, name: str, df: pd.DataFrame, **kwargs) -> Path:
        # 앞 단계에 스텁이 있으면 그 결과로 만든 출력도 _stub/에 쓴다 (실제 폴더에 섞이지 않게)
        stub = self.uses_stub
        path = io.write_table(name, df, stub=stub, **kwargs)
        if stub:
            self.stub_tables.add(name)
        return path

    def read_evidence(self) -> list[dict]:
        return io.read_evidence(self.date, stub="evidence" in self.stub_tables)

    def write_evidence(self, records: list[dict]) -> Path:
        stub = self.uses_stub
        path = io.write_evidence(self.date, records, stub=stub)
        if stub:
            self.stub_tables.add("evidence")
        return path


@dataclass(frozen=True)
class Step:
    no: int | str                       # 선택 단계는 "5b"처럼 앞 단계 번호에 글자를 붙인다
    module: str                         # 5.2절 모듈
    name: str
    entry: str | Callable[[StepContext], None] | None
    stub: Callable[[StepContext], None]
    optional: bool = False              # True면 실패해도 멈추지 않고 공식 기록을 그대로 한다


# ---------------------------------------------------------------------------
# 스텁 (9.3절 스키마를 만족하는 빈 출력)
# ---------------------------------------------------------------------------

def empty_frame(name: str) -> pd.DataFrame:
    """9.3절 스키마의 열과 자료형을 가진 0행 DataFrame."""
    dtypes = {
        "date": "datetime64[ns]", "datetime_kst": pd.DatetimeTZDtype("ns", "Asia/Seoul"),
        "str": "str", "ticker": "str", "ticker_or_cash": "str",
        "float64": "float64", "int64": "int64", "int32": "int32", "int8": "int8",
        "nullable_int8": "Int8", "bool": "bool", "nullable_bool": "boolean",
    }
    return pd.DataFrame({col: pd.Series(dtype=dtypes[rule.kind]) for col, rule in io.SCHEMAS[name].items()})


def _stub_tables(*names: str, dated: bool) -> Callable[[StepContext], None]:
    def stub(ctx: StepContext) -> None:
        for name in names:
            io.write_table(name, empty_frame(name), date=ctx.date if dated else None, stub=True)
            ctx.stub_tables.add(name)
    return stub


def _stub_w_raw(ctx: StepContext) -> None:
    ctx.memory["w_raw"] = pd.Series(dtype="float64")  # 종목 없음 = 현금 100%


def _stub_evidence(ctx: StepContext) -> None:
    io.write_evidence(ctx.date, [], stub=True)
    ctx.stub_tables.add("evidence")


# ---------------------------------------------------------------------------
# 7단계 M7 (D 소유)
# ---------------------------------------------------------------------------

def forward_test_commit(ctx: StepContext) -> None:
    if ctx.rehearsal:
        ctx.log.info("7단계: 리허설이라 forward test 기록(forward_log.csv, 커밋, 태그, push)을 하지 않는다")
        return
    if ctx.uses_stub:
        ctx.log.info("7단계: 스텁이 쓰인 실행이라 forward test 커밋을 하지 않는다 (스텁 단계: %s)",
                     ", ".join(ctx.stubbed))
        return
    if ctx.source_commit is None:
        raise forward_test.ForwardTestError("forward test 커밋에는 --source-commit이 필요하다 (DEC-04)")
    deviations = ctx.memory.get("deviations") or []   # 예: M9가 없어 쿨다운 없이 기록한 주 (M4·M8)
    for note in deviations:  # 상세 사유(예외 문장 포함)는 로컬 로그에만 남긴다
        ctx.log.warning("7단계: 기록 시 이탈 사항 상세: %s", note)
    commit_hash = forward_test.record(ctx.date, source_commit=ctx.source_commit, memo=deviation_memo(ctx.date, deviations),
                                      late=ctx.late, parallel=_parallel_written(ctx))
    if ctx.late is not None:   # 마감 후 기록은 forward_log.csv에 적지 않고 ft-late-* 태그만 남긴다
        ctx.log.info("7단계: 신호 커밋 %s를 마감 후 기록(ft-late-%s 태그)으로 push했다. forward_log.csv에는 적지 않았다",
                     commit_hash, ctx.date.replace("-", ""))
    else:
        ctx.log.info("7단계: 신호 커밋 %s를 forward_log.csv에 기록하고 push했다", commit_hash)


# 커밋 메시지는 push되어 공개된다. 이탈 문장에는 예외 메시지(로컬 경로 등)가 섞일 수 있어
# 정해진 사유로만 바꿔 쓰고, 상세는 logs/{date}.log에 둔다 (PM #38 리뷰)
_DEVIATION_REASONS = (
    (re.compile(r"M9 쿨다운 없이 계산"), "M9 쿨다운 없이 계산 (PM 11/9 결정)"),
    (re.compile(r"M9 체결 지도 없이 계산"), "M9 체결 지도 없이 계산 (PM 11/9 결정)"),
    (re.compile(r"선택 단계 실패"), "B 병행 모델 기록 실패, 공식 기록은 그대로 (PM 11/20 결정)"),
    (re.compile(r"nw_cap E_RL 없이 계산"), "nw_cap E_RL 없이 E = E_M8로 계산 (DEC-39 대체 규칙)"),
)
PARALLEL_FAILED_KEY = "parallel_failed"    # 선택 단계가 실패하면 그 주의 병행 파일을 커밋하지 않는다
PARALLEL_WRITTEN_KEY = "parallel_written"  # 5b(#81)가 이번 실행에서 성공적으로 쓴 병행 비중 파일 경로


def _parallel_written(ctx: StepContext) -> str | None:
    """7단계에 넘길 병행 파일 경로. 5b가 이번 실행에서 쓰고 실패하지 않았을 때만 (PM #77 11/23)."""
    if ctx.memory.get(PARALLEL_FAILED_KEY):
        return None
    written = ctx.memory.get(PARALLEL_WRITTEN_KEY)
    return str(written) if written else None
_OTHER_DEVIATION = "그 밖의 이탈"


def deviation_memo(date: str, deviations: Sequence[str]) -> str | None:
    """이탈 문장 목록을 공개 커밋용 메모로 바꾼다. 이탈이 없으면 None."""
    if not deviations:
        return None
    reasons: list[str] = []
    for note in deviations:
        reason = next((r for pattern, r in _DEVIATION_REASONS if pattern.search(str(note))), _OTHER_DEVIATION)
        if reason not in reasons:
            reasons.append(reason)
    return "\n".join([f"기록 시 이탈 사항 (상세는 실행 로그 logs/{date}.log):", *(f"- {r}" for r in reasons)])


def _no_stub(ctx: StepContext) -> None:
    raise AssertionError("7단계는 스텁으로 대신하지 않는다")


# 5.2절 1~7단계. entry가 None인 단계는 담당자와 함수 형태를 합의하기 전이다.
STEPS: tuple[Step, ...] = (
    Step(1, "M1", "데이터 갱신", "src.data.build_openapi:m1_step", _stub_tables(*PROCESSED_TABLES, dated=False)),
    Step(2, "M2", "피처 계산", "src.features.store:m2_step", _stub_tables("features", dated=True)),
    Step(3, "M3a·M3b", "급락 확률·순위 점수", "src.models.signals:m3_step", _stub_tables("signals", dated=True)),
    Step(4, "M4", "원시 목표 비중 w_raw", "src.portfolio.weekly:m4_step", _stub_w_raw),
    Step(5, "M8", "리스크 레이어", "src.portfolio.weekly:m8_step", _stub_tables("positions", dated=True)),
    Step("5b", "B 병행", "병행 모델 목표 비중 (T7-80-C53, 11/27부터)", "src.portfolio.t7c53:step", _no_stub,
         optional=True),
    Step(6, "M6", "근거 요약", "src.rag.evidence:m6_step", _stub_evidence),
    Step(7, "M7", "forward test 커밋", forward_test_commit, _no_stub),
)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------

def resolve(entry: str | Callable | None) -> Callable[[StepContext], None] | None:
    """entry를 함수로 바꾼다. 모듈이나 함수가 아직 없으면 None (스텁 대상)."""
    if entry is None or callable(entry):
        return entry
    module_name, _, func_name = entry.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and module_name.startswith(exc.name):
            return None  # 모듈이 아직 없다
        raise            # 모듈 안에서 다른 import가 실패한 것은 오류다
    fn = getattr(module, func_name, None)
    return fn if callable(fn) else None


def run(date: str, steps: Sequence[Step] = STEPS, source_commit: str | None = None,
        rehearsal: bool = False, late: str | None = None) -> int:
    """주간 실행. 성공하면 0, 한 단계라도 실패하면 1. rehearsal이면 7단계 기록을 건너뛴다."""
    io._check_date_arg(date)
    log = _setup_logger(date, rehearsal)
    ctx = StepContext(date=date, log=log, source_commit=source_commit, rehearsal=rehearsal, late=late)
    log.info("주간 실행 시작: 신호일 %s%s", date, " (리허설: forward test 기록 안 함)" if rehearsal else "")

    for step in steps:
        label = f"{step.no}단계 {step.module} {step.name}"
        if step.optional:
            _run_optional(step, label, ctx)
            continue
        try:
            fn = resolve(step.entry)
            if fn is None:
                log.warning("%s: 연결된 함수가 없어 스텁으로 대신한다", label)
                step.stub(ctx)
                ctx.stubbed.append(f"{step.no}({step.module})")
            else:
                log.info("%s: 시작", label)
                fn(ctx)
            log.info("%s: 완료", label)
        except Exception as exc:  # 어떤 오류든 이후 단계를 막는다
            log.error("%s: 실패 (%s: %s)\n%s", label, type(exc).__name__, exc, traceback.format_exc())
            log.error("주간 실행 중단: %s 이후 단계는 실행하지 않았다", label)
            runlog.close_log(log)
            return 1

    log.info("주간 실행 완료 (스텁 사용: %s)", "예, " + ", ".join(ctx.stubbed) if ctx.uses_stub else "아니오")
    runlog.close_log(log)
    return 0


def _run_optional(step: Step, label: str, ctx: StepContext) -> None:
    """선택 단계: 실패해도 멈추지 않는다. 실패는 경고·이탈 메모로 남기고 병행 파일은 커밋하지 않는다."""
    try:
        fn = resolve(step.entry)
        if fn is None:
            ctx.log.info("%s: 연결된 함수가 없어 건너뛴다 (선택 단계)", label)
            return
        ctx.log.info("%s: 시작 (선택 단계)", label)
        fn(ctx)
        ctx.log.info("%s: 완료", label)
    except Exception as exc:  # 선택 단계 실패로 공식 기록을 막지 않는다
        ctx.log.warning("%s: 실패, 공식 기록은 계속한다 (%s: %s)\n%s", label, type(exc).__name__, exc,
                        traceback.format_exc())
        ctx.memory.setdefault("deviations", []).append(f"선택 단계 실패: {label} ({type(exc).__name__}: {exc})")
        ctx.memory[PARALLEL_FAILED_KEY] = True


def _setup_logger(date: str, rehearsal: bool = False) -> logging.Logger:
    suffix = "_rehearsal" if rehearsal else ""
    return runlog.open_log(f"run_weekly.{date}{suffix}", io.ROOT / "logs" / f"{date}{suffix}.log")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="주간 실행기 (명세서 5.2절, 6.12절)")
    parser.add_argument("--date", required=True, help="신호일 YYYY-MM-DD")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source-commit", help="신호를 만든 코드의 커밋 해시. forward test 커밋에 필요하다 (DEC-04)")
    mode.add_argument("--rehearsal", action="store_true",
                      help="1~6단계만 돌리고 forward test 기록(커밋, 태그, push)을 건너뛴다")
    parser.add_argument("--late", metavar="사유",
                        help="마감 후 기록 (PM 승인 필요). --source-commit과 함께 쓰고 ft-late-* 태그로 남긴다")
    args = parser.parse_args(argv)
    if args.late is not None and not args.source_commit:
        parser.error("--late는 --source-commit과 함께 쓴다")
    try:
        io._check_date_arg(args.date)
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    return run(args.date, source_commit=args.source_commit, rehearsal=args.rehearsal, late=args.late)


if __name__ == "__main__":
    sys.exit(main())
