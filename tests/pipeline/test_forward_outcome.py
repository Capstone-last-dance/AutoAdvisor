"""src/pipeline/forward_outcome.py 테스트 (6.8절 사후 기록)."""

import math
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from src.common import io
from src.pipeline import forward_outcome as fo

T = "2026-11-06"
READY = "2026-12-07"
AFTER = pd.Timestamp(f"{READY} 16:00", tz=fo.KST)


def log_frame(**outcome):
    row = {"signal_date": [pd.Timestamp(T)], "commit_hash": ["080ffd3"], "signal_source": ["baseline"],
           "has_positions": pd.array([0], dtype="int8"), "label_ready_date": [pd.Timestamp(READY)]}
    for c in fo.OUTCOME_COLUMNS:
        row[c] = [outcome.get(c, float("nan"))]
    return pd.DataFrame(row)


def outcome(top=0.012, flagged=-0.03, port=None, bm=None, miss_top=0, miss_flag=2):
    return SimpleNamespace(mean_er_top20=top, mean_er_flagged=flagged, portfolio_return=port, bm_return=bm,
                           missing_top20=miss_top, missing_flagged=miss_flag)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._root, io.ROOT = io.ROOT, self.tmp
        io.write_table("forward_log", log_frame())

    def tearDown(self):
        io.ROOT = self._root
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fills_only_outcome_columns_and_keeps_blanks(self):
        before = io.read_table("forward_log")
        with self.assertLogs("forward_outcome", "INFO") as logs:
            values = fo.run(T, now=AFTER, compute_fn=lambda t, log, now: outcome())
        after = io.read_table("forward_log")
        self.assertAlmostEqual(after.loc[0, "mean_er_top20"], 0.012)
        self.assertAlmostEqual(after.loc[0, "mean_er_flagged"], -0.03)
        self.assertTrue(math.isnan(after.loc[0, "portfolio_return"]))      # 비중 없는 주는 빈칸 (0이 아니다)
        self.assertTrue(math.isnan(after.loc[0, "bm_return"]))
        for c in ("signal_date", "commit_hash", "signal_source", "has_positions", "label_ready_date"):
            self.assertEqual(after.loc[0, c], before.loc[0, c])             # 원래 기록은 그대로
        self.assertTrue(math.isnan(values["bm_return"]))
        self.assertIn("결측 상위20 0건, 경보 종목 2건", "\n".join(logs.output))   # 결측 건수는 로그에만

    def test_missing_mean_stays_blank(self):
        fo.run(T, now=AFTER, compute_fn=lambda t, log, now: outcome(top=None, miss_top=1))
        self.assertTrue(math.isnan(io.read_table("forward_log").loc[0, "mean_er_top20"]))

    def test_does_not_overwrite(self):
        io.write_table("forward_log", log_frame(mean_er_top20=0.5))
        with self.assertRaisesRegex(fo.ForwardOutcomeError, "이미 채워져"):
            fo.run(T, now=AFTER, compute_fn=lambda *a: outcome())

    def test_before_label_close(self):
        with self.assertRaisesRegex(fo.ForwardOutcomeError, "장 마감 뒤"):
            fo.run(T, now=pd.Timestamp(f"{READY} 15:30", tz=fo.KST), compute_fn=lambda *a: outcome())

    def test_unrecorded_date(self):
        with self.assertRaisesRegex(fo.ForwardOutcomeError, "정식 기록이 아니다"):
            fo.run("2026-11-20", now=AFTER, compute_fn=lambda *a: outcome())

    def test_dry_run_does_not_write(self):
        fo.run(T, now=AFTER, write=False, compute_fn=lambda *a: outcome())
        self.assertTrue(math.isnan(io.read_table("forward_log").loc[0, "mean_er_top20"]))

    def test_cli_reports_errors(self):
        self.assertEqual(fo.main(["--date", "2026-13-01"]), 1)


class KospiBenchmarkTest(unittest.TestCase):
    """비중 있는 주의 bm_return은 코스피 종합 수익이다 (C PR #100, #107 C 리뷰)."""

    def setUp(self):
        from tests.test_forward_outcomes import POLICY, fixture
        self.tmp = Path(tempfile.mkdtemp())
        self._root, io.ROOT = io.ROOT, self.tmp
        self.policy = POLICY
        self.d, self.engine, self.signals, self.labels, self.record, self.log = fixture()
        # 엔진의 코스피 200은 100→110 (+10%), 코스피 종합은 200→230 (+15%)
        self.kospi = self.write_kospi("20261130", {self.d[1]: 200.0, self.d[21]: 230.0})

    def tearDown(self):
        io.ROOT = self._root
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_kospi(self, stamp, closes, code="KOSPI"):
        days = pd.to_datetime(self.d)
        close = pd.Series(100.0, index=days)
        for day, value in closes.items():
            close.loc[pd.Timestamp(day)] = value
        path = self.tmp / "files" / "A_files" / f"A_kospi_plain_{stamp}" / f"index_kospi_plain_{stamp}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"date": days, "index_code": code, "close": close.to_numpy()}).to_parquet(path, index=False)
        return path

    def evaluate(self, record=None, kospi=None):
        return fo.evaluate(engine=self.engine, record=record or self.record, signals=self.signals,
                           labels=self.labels, forward_log=self.log, targets={self.d[0]: {"000001": 0.5}},
                           engine_alerts=None, now=pd.Timestamp(f"{self.d[21]} 16:00", tz=fo.KST),
                           policy=self.policy, horizon=20, kospi=kospi)

    def test_positions_week_bm_return_is_composite(self):
        result = self.evaluate()
        self.assertAlmostEqual(result.bm_return, 230.0 / 200.0 - 1)     # 코스피 200(+10%)이 아니다
        self.assertAlmostEqual(result.portfolio_return, 0.0)

    def test_latest_a_file_is_default_and_path_overrides(self):
        self.write_kospi("20261127", {self.d[1]: 100.0, self.d[21]: 100.0})   # 이름이 더 이른 파일
        self.assertAlmostEqual(self.evaluate().bm_return, 0.15)
        other = self.write_kospi("20261201", {self.d[1]: 100.0, self.d[21]: 105.0})
        self.assertAlmostEqual(self.evaluate(kospi=self.kospi).bm_return, 0.15)
        self.assertAlmostEqual(self.evaluate().bm_return, 0.05)          # 기본은 이름이 가장 늦은 파일
        self.assertTrue(other.exists())

    def test_signal_only_week_needs_no_kospi_file(self):
        shutil.rmtree(self.tmp / "files")
        from tests.test_forward_outcomes import fixture
        *_, record, self.log = fixture(has_positions=0)
        result = self.evaluate(record=record)
        self.assertIsNone(result.bm_return)

    def test_missing_or_bad_kospi_file_stops(self):
        shutil.rmtree(self.tmp / "files")
        with self.assertRaisesRegex(fo.ForwardOutcomeError, "코스피 종합 파일이 없다"):
            self.evaluate()
        bad = self.write_kospi("20261130", {})
        frame = pd.read_parquet(bad)
        frame.loc[0, "index_code"] = "KOSPI200"
        frame.to_parquet(bad, index=False)
        with self.assertRaisesRegex(fo.ForwardOutcomeError, "index_code가 모두 KOSPI"):
            self.evaluate()

    def test_single_kospi200_file_is_refused(self):
        """코스피 200만 든 파일을 --kospi로 넘겨도 bm_return에 쓰지 않는다 (#107 C 2차 리뷰)."""
        k200 = self.write_kospi("20261201", {self.d[1]: 100.0, self.d[21]: 110.0}, code="KOSPI200")
        with self.assertRaisesRegex(fo.ForwardOutcomeError, r"KOSPI200"):
            self.evaluate(kospi=k200)
        with self.assertRaisesRegex(fo.ForwardOutcomeError, "index_code가 모두 KOSPI"):
            self.evaluate()                       # 이름이 가장 늦은 기본 파일이어도 같다
        path = self.tmp / "no_code.parquet"
        pd.read_parquet(self.kospi).drop(columns="index_code").to_parquet(path, index=False)
        with self.assertRaisesRegex(fo.ForwardOutcomeError, "열 없음"):
            self.evaluate(kospi=path)


class HelpersTest(unittest.TestCase):
    def test_access_policy_from_prereg(self):
        cfg = {"splits": {"holdout_signal_range": ["2026-01-02", "2026-10-30"], "holdout_open_date": "2026-12-01"}}
        policy = fo.access_policy(cfg)
        self.assertEqual((policy.holdout_start, policy.holdout_end, policy.holdout_open_date),
                         (date(2026, 1, 2), date(2026, 10, 30), date(2026, 12, 1)))

    def test_recorded_targets_drop_cash(self):
        frame = pd.DataFrame({"ticker": ["000010", "000020", "CASH"], "target_weight": [0.2, 0.1, 0.7]})
        with mock.patch.object(fo.forward_test, "past_tables", return_value={"2026-12-04": frame}) as past:
            got = fo.recorded_targets("2027-01-06")
        past.assert_called_once_with("2027-01-07", "positions")              # 종료일까지 포함해 읽는다
        self.assertEqual(got, {"2026-12-04": {"000010": 0.2, "000020": 0.1}})


if __name__ == "__main__":
    unittest.main()
