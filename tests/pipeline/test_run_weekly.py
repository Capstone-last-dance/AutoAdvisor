"""src/pipeline/run_weekly.py 단위 테스트 (작업 D-03, 6.12절 완료 기준 2).

실행: python -m pytest tests/pipeline
"""

import dataclasses
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.common import io
from src.pipeline import run_weekly as rw

DAY = "2026-11-06"


class TempRootTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._root = io.ROOT
        io.ROOT = self.tmp

    def tearDown(self):
        io.ROOT = self._root
        shutil.rmtree(self.tmp, ignore_errors=True)

    def log_text(self):
        return (self.tmp / "logs" / f"{DAY}.log").read_text(encoding="utf-8")


def with_entries(**entries):
    """STEPS에서 일부 단계의 entry만 바꾼 목록. 키는 s1~s7."""
    return tuple(dataclasses.replace(s, entry=entries.get(f"s{s.no}", s.entry)) for s in rw.STEPS)


class EmptyFrameTest(unittest.TestCase):
    def test_stub_frames_satisfy_schema(self):
        for name in io.SCHEMAS:
            with self.subTest(name=name):
                io.validate(name, rw.empty_frame(name))


class AllStubRunTest(TempRootTest):
    """연결된 모듈이 없으면 모든 단계를 스텁으로 대신하고 정상 종료한다."""

    def test_all_stub_run(self):
        self.assertEqual(rw.run(DAY, with_entries(s1=None, s2=None, s3=None, s4=None, s5=None, s6=None)), 0)
        stub = self.tmp / "_stub"
        for name in rw.PROCESSED_TABLES:
            self.assertTrue((stub / "data" / "processed" / f"{name}.parquet").exists(), name)
        for folder in ("features", "signals", "positions"):
            self.assertTrue((stub / folder / f"{DAY}.parquet").exists(), folder)
        self.assertTrue((stub / "evidence" / f"{DAY}.jsonl").exists())
        # 실제 폴더에는 아무것도 쓰지 않는다
        for folder in ("signals", "positions", "features", "evidence", "data"):
            self.assertFalse((self.tmp / folder).exists(), folder)
        log = self.log_text()
        self.assertIn("스텁으로 대신한다", log)
        self.assertIn("forward test 커밋을 하지 않는다", log)
        self.assertIn("주간 실행 완료", log)


class FailureTest(TempRootTest):
    """6.12절 완료 기준 (2): 한 단계에 오류를 넣으면 이후 단계가 실행되지 않고 종료 코드가 1이다."""

    def test_failure_stops_later_steps(self):
        calls = []

        def ok(no):
            def fn(ctx):
                calls.append(no)
            return fn

        def boom(ctx):
            calls.append(3)
            raise RuntimeError("일부러 넣은 오류")

        steps = with_entries(s1=ok(1), s2=ok(2), s3=boom, s4=ok(4), s5=ok(5), s6=ok(6), s7=ok(7))
        self.assertEqual(rw.run(DAY, steps), 1)
        self.assertEqual(calls, [1, 2, 3])
        log = self.log_text()
        self.assertIn("3단계 M3a·M3b 급락 확률·순위 점수: 실패 (RuntimeError: 일부러 넣은 오류)", log)
        self.assertIn("Traceback", log)
        self.assertIn("이후 단계는 실행하지 않았다", log)
        self.assertNotIn("4단계 M4 원시 목표 비중 w_raw: 시작", log)

    def test_stub_failure_also_stops(self):
        def bad_stub(ctx):
            raise ValueError("스텁 쓰기 실패")
        steps = tuple(dataclasses.replace(s, stub=bad_stub) if s.no == 2 else s for s in rw.STEPS)
        self.assertEqual(rw.run(DAY, steps), 1)
        self.assertFalse((self.tmp / "_stub" / "signals" / f"{DAY}.parquet").exists())

    def test_all_real_steps_need_source_commit(self):
        # 스텁이 없으면 7단계에서 커밋한다. 코드 커밋을 모르면 조용히 HEAD를 쓰지 않고 실패한다
        noop = lambda ctx: None
        steps = with_entries(s1=noop, s2=noop, s3=noop, s4=noop, s5=noop, s6=noop)
        self.assertEqual(rw.run(DAY, steps), 1)
        log = self.log_text()
        self.assertIn("7단계 M7 forward test 커밋: 실패", log)
        self.assertIn("--source-commit", log)


class RehearsalTest(TempRootTest):
    """--rehearsal: 1~6단계는 실제로 돌고 7단계 forward test 기록은 하지 않는다."""

    def setUp(self):
        super().setUp()
        self.calls = []

        def step(no):
            def fn(ctx):
                self.calls.append(no)
            return fn

        self.steps = with_entries(**{f"s{n}": step(n) for n in range(1, 7)})

    def test_runs_steps_and_skips_record(self):
        with mock.patch.object(rw.forward_test, "record") as record:
            self.assertEqual(rw.run(DAY, self.steps, rehearsal=True), 0)
        record.assert_not_called()
        self.assertEqual(self.calls, [1, 2, 3, 4, 5, 6])
        log = (self.tmp / "logs" / f"{DAY}_rehearsal.log").read_text(encoding="utf-8")
        self.assertIn("리허설", log)
        self.assertIn("forward test 기록(forward_log.csv, 커밋, 태그, push)을 하지 않는다", log)
        self.assertIn("주간 실행 완료", log)
        self.assertFalse((self.tmp / "logs" / f"{DAY}.log").exists())  # 공식 실행 로그와 섞이지 않는다
        self.assertFalse((self.tmp / "forward_log.csv").exists())

    def test_failure_still_returns_one(self):
        def boom(ctx):
            raise RuntimeError("x")

        steps = with_entries(**{f"s{n}": (boom if n == 3 else (lambda ctx: None)) for n in range(1, 7)})
        self.assertEqual(rw.run(DAY, steps, rehearsal=True), 1)

    def test_cli_flag(self):
        with mock.patch.object(rw, "run", return_value=0) as run:
            self.assertEqual(rw.main(["--date", DAY, "--rehearsal"]), 0)
        run.assert_called_once_with(DAY, source_commit=None, rehearsal=True, late=None)

    def test_cli_late_passes_reason(self):
        with mock.patch.object(rw, "run", return_value=0) as run:
            self.assertEqual(rw.main(["--date", DAY, "--source-commit", "abc", "--late", "PM 승인"]), 0)
        run.assert_called_once_with(DAY, source_commit="abc", rehearsal=False, late="PM 승인")

    def test_cli_late_needs_source_commit(self):
        with self.assertRaises(SystemExit):
            rw.main(["--date", DAY, "--late", "PM 승인"])

    def test_late_reaches_record(self):
        ctx = rw.StepContext(date=DAY, source_commit="abc", late="PM 승인")
        with mock.patch.object(rw.forward_test, "record", return_value="h") as record, \
                self.assertLogs(ctx.log, level="INFO") as logs:
            rw.forward_test_commit(ctx)
        self.assertEqual(record.call_args.kwargs["late"], "PM 승인")
        text = "\n".join(logs.output)
        self.assertIn("마감 후 기록(ft-late-20261106 태그)", text)
        self.assertNotIn("forward_log.csv에 기록하고", text)               # 마감 후 기록은 forward_log에 적지 않는다

    def test_on_time_log_mentions_forward_log(self):
        ctx = rw.StepContext(date=DAY, source_commit="abc")
        with mock.patch.object(rw.forward_test, "record", return_value="h"), \
                self.assertLogs(ctx.log, level="INFO") as logs:
            rw.forward_test_commit(ctx)
        self.assertIn("forward_log.csv에 기록하고 push했다", "\n".join(logs.output))

    def test_cli_rejects_source_commit_with_rehearsal(self):
        with self.assertRaises(SystemExit):
            rw.main(["--date", DAY, "--rehearsal", "--source-commit", "abc"])


class ForwardCommitMemoTest(unittest.TestCase):
    def ctx(self, **memory):
        return rw.StepContext(date=DAY, source_commit="abc", memory=memory)

    NOTES = [
        f"{DAY}: M9 쿨다운 없이 계산했다 (날짜별 경보 파일이 하나도 없다: C:\\Users\\some one\\My Proj\\alerts). "
        "PM 11/9 결정에 따라 deviation log에 남긴다",
        f"{DAY}: M9 체결 지도 없이 계산했다 (/home/some one/proj/x.py). PM 11/9 결정에 따라 deviation log에 남긴다",
        f"{DAY}: M9 쿨다운 없이 계산했다 (함수가 연결되지 않았다). PM 11/9 결정에 따라 deviation log에 남긴다",
        "알 수 없는 이탈: D:\\secret folder\\a b.txt",
    ]

    def test_commit_memo_has_fixed_reasons_only(self):
        with mock.patch.object(rw.forward_test, "record", return_value="h") as record:
            rw.forward_test_commit(self.ctx(deviations=self.NOTES))
        self.assertEqual(record.call_args.kwargs["memo"],
                         f"기록 시 이탈 사항 (상세는 실행 로그 logs/{DAY}.log):\n"
                         "- M9 쿨다운 없이 계산 (PM 11/9 결정)\n"
                         "- M9 체결 지도 없이 계산 (PM 11/9 결정)\n"
                         "- 그 밖의 이탈")

    def test_nw_cap_fallback_has_fixed_reason(self):
        note = (f"{DAY}: nw_cap E_RL 없이 계산했다 (E = E_M8, RlInputUnavailable: C:\\Users\\some one\\fred). "
                "RL 입력(FRED·정책·고정 파일) 문제. DEC-39 대체 규칙, deviation log에 남긴다")
        with mock.patch.object(rw.forward_test, "record", return_value="h") as record:
            rw.forward_test_commit(self.ctx(deviations=[note]))
        memo = record.call_args.kwargs["memo"]
        self.assertIn("- nw_cap E_RL 없이 E = E_M8로 계산 (DEC-39 대체 규칙)", memo)
        self.assertNotIn("some one", memo)
        self.assertNotIn("그 밖의 이탈", memo)

    def test_details_stay_in_local_log(self):
        ctx = self.ctx(deviations=self.NOTES)
        with mock.patch.object(rw.forward_test, "record", return_value="h"), \
                self.assertLogs(ctx.log, level="WARNING") as logs:
            rw.forward_test_commit(ctx)
        self.assertIn("some one", "\n".join(logs.output))

    def test_no_memo_without_deviations(self):
        for memory in ({}, {"deviations": []}):
            with self.subTest(memory=memory), mock.patch.object(rw.forward_test, "record", return_value="h") as record:
                rw.forward_test_commit(self.ctx(**memory))
                self.assertIsNone(record.call_args.kwargs["memo"])


class StepsTest(unittest.TestCase):
    def test_connected_entries(self):
        entries = {s.no: s.entry for s in rw.STEPS}
        self.assertEqual(entries[1], "src.data.build_openapi:m1_step")
        self.assertEqual(entries[2], "src.features.store:m2_step")
        self.assertEqual(entries[3], "src.models.signals:m3_step")
        self.assertEqual(entries[4], "src.portfolio.weekly:m4_step")
        self.assertEqual(entries[5], "src.portfolio.weekly:m8_step")
        self.assertEqual(entries[6], "src.rag.evidence:m6_step")
        self.assertEqual(entries["5b"], "src.portfolio.t7c53:step")

    def test_parallel_step_is_optional_and_after_m8(self):
        order = [s.no for s in rw.STEPS]
        self.assertEqual(order.index("5b"), order.index(5) + 1)
        self.assertTrue(next(s for s in rw.STEPS if s.no == "5b").optional)
        self.assertFalse(any(s.optional for s in rw.STEPS if s.no != "5b"))


class OptionalStepTest(TempRootTest):
    """5b단계(B 병행): 실패해도 멈추지 않는다. 7단계는 5b가 이번 실행에서 쓴 경로만 넘긴다 (PM #77 11/23)."""

    REL = "positions/wf_20261106_B_t7c53.parquet"

    def run_with(self, parallel):
        noop = lambda ctx: None
        steps = with_entries(s1=noop, s2=noop, s3=noop, s4=noop, s5=noop, s6=noop, s5b=parallel)
        with mock.patch.object(rw.forward_test, "record", return_value="h") as record:
            code = rw.run(DAY, steps, source_commit="abc")
        return code, record

    def writes(self, ctx):
        ctx.memory[rw.PARALLEL_WRITTEN_KEY] = self.REL     # #81의 5b가 성공하면 남기는 값

    def test_success_passes_written_path(self):
        code, record = self.run_with(self.writes)
        self.assertEqual(code, 0)
        self.assertEqual(record.call_args.kwargs["parallel"], self.REL)
        self.assertIsNone(record.call_args.kwargs["memo"])

    def test_failure_keeps_official_record_without_parallel(self):
        def boom(ctx):
            self.writes(ctx)                                 # 경로를 남긴 뒤 실패해도 붙이지 않는다
            raise RuntimeError("C:\\Users\\some one\\secret.parquet")

        code, record = self.run_with(boom)
        self.assertEqual(code, 0)
        record.assert_called_once()
        self.assertIsNone(record.call_args.kwargs["parallel"])
        memo = record.call_args.kwargs["memo"]
        self.assertIn("B 병행 모델 기록 실패", memo)
        self.assertNotIn("some one", memo)                   # 공개 커밋에는 고정 문구만
        log = self.log_text()
        self.assertIn("실패, 공식 기록은 계속한다", log)
        self.assertNotIn("스텁으로 대신한다", log)

    def test_step_that_writes_nothing_passes_none(self):
        code, record = self.run_with(lambda ctx: None)
        self.assertEqual(code, 0)
        self.assertIsNone(record.call_args.kwargs["parallel"])

    def test_unconnected_parallel_is_skipped_without_stub(self):
        code, record = self.run_with(None)
        self.assertEqual(code, 0)
        record.assert_called_once()                            # 스텁 취급이면 기록하지 않았을 것이다
        self.assertIsNone(record.call_args.kwargs["parallel"])
        self.assertIn("연결된 함수가 없어 건너뛴다 (선택 단계)", self.log_text())

    def test_late_is_kept(self):
        with mock.patch.object(rw.forward_test, "record", return_value="h") as record:
            rw.forward_test_commit(rw.StepContext(date=DAY, source_commit="abc", late="PM 승인"))
        self.assertEqual(record.call_args.kwargs["late"], "PM 승인")
        self.assertIsNone(record.call_args.kwargs["parallel"])


class StubPropagationTest(TempRootTest):
    """앞 단계가 스텁이면 뒤 단계의 실제 출력도 _stub/에 쓴다."""

    def test_real_step_after_stub_reads_and_writes_stub(self):
        seen = {}

        def features(ctx):
            seen["prices_rows"] = len(ctx.read_table("prices"))  # 1단계 스텁을 읽는다
            ctx.write_table("features", rw.empty_frame("features"), date=ctx.date)

        self.assertEqual(rw.run(DAY, with_entries(s1=None, s2=features)), 0)
        self.assertEqual(seen["prices_rows"], 0)
        self.assertTrue((self.tmp / "_stub" / "features" / f"{DAY}.parquet").exists())
        self.assertFalse((self.tmp / "features" / f"{DAY}.parquet").exists())


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "d03_broken_mod.py").write_text("import d03_not_installed_pkg\n", encoding="utf-8")
        sys.path.insert(0, str(self.tmp))

    def tearDown(self):
        sys.path.remove(str(self.tmp))
        sys.modules.pop("d03_broken_mod", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_resolve(self):
        self.assertIsNone(rw.resolve(None))
        self.assertIsNone(rw.resolve("src.models.not_yet_written:generate"))   # 모듈 없음
        self.assertIsNone(rw.resolve("src.common.io:no_such_function"))         # 함수 없음
        self.assertIs(rw.resolve("src.common.io:validate"), io.validate)
        with self.assertRaises(ModuleNotFoundError):                            # 모듈 안의 import 실패는 오류
            rw.resolve("d03_broken_mod:run")


class MainTest(TempRootTest):
    def test_invalid_date(self):
        self.assertEqual(rw.main(["--date", "2026-13-01"]), 1)
        self.assertFalse((self.tmp / "logs").exists())

    def test_cli_runs(self):
        # 1·2단계(m1_step·m2_step)는 실제 수집·재구축을 거쳐야 해서 이 테스트의 관심사가 아니다
        # (각자 test_build_openapi.py·test_store.py가 따로 본다). CLI 배선만 보므로 연결을 끊어
        # resolve()가 "아직 없음"으로 보고 원래 스텁으로 대신하게 한다.
        import src.data.build_openapi as build_openapi
        import src.features.store as store
        with mock.patch.object(build_openapi, "m1_step", None), mock.patch.object(store, "m2_step", None):
            self.assertEqual(rw.main(["--date", DAY]), 0)


if __name__ == "__main__":
    unittest.main()
