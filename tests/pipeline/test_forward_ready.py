"""src/pipeline/forward_ready.py 테스트 (주간 기록 준비 점검)."""

import json
import os
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.common import io
from src.models import signals
from src.pipeline import forward_ready as fr
from src.pipeline.run_weekly import empty_frame

T = "2026-12-04"          # 금요일. 마감 12/07(월) 09:00
SNAP = "2026-11-02"


def kst(text):
    return pd.Timestamp(text, tz=fr.KST)


class TempRootTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._root, io.ROOT = io.ROOT, self.tmp

    def tearDown(self):
        io.ROOT = self._root
        shutil.rmtree(self.tmp, ignore_errors=True)


class DeadlineTest(unittest.TestCase):
    def test_states(self):
        self.assertEqual(fr.check_deadline(T, kst("2026-12-05 10:00")).status, fr.OK)
        soon = fr.check_deadline(T, kst("2026-12-06 22:00"))
        self.assertEqual(soon.status, fr.WARN)
        self.assertIn("12/07(월) 09:00", soon.detail)
        late = fr.check_deadline(T, kst("2026-12-07 09:00"))
        self.assertEqual(late.status, fr.FAIL)
        self.assertIn("마감 후 기록은 PM 승인", late.detail)


class KrxTest(TempRootTest):
    def write(self, table, day):
        p = self.tmp / "data" / "raw" / SNAP / "openapi" / table / f"{day}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("[]", encoding="utf-8")

    def fill_week(self):
        for table in fr.DAILY_TABLES:
            for d in pd.bdate_range("2026-11-30", T):
                self.write(table, f"{d:%Y-%m-%d}")
        for table in fr.SIGNAL_DAY_TABLES:
            self.write(table, T)

    def test_complete_week(self):
        self.fill_week()
        c = fr.check_krx(T, SNAP)
        self.assertEqual(c.status, fr.OK, c.detail)
        self.assertIn("11/30~12/04", c.detail)

    def test_missing_day_and_base_info(self):
        self.fill_week()
        (self.tmp / "data" / "raw" / SNAP / "openapi" / "stk_bydd_trd" / "2026-12-02.json").unlink()
        (self.tmp / "data" / "raw" / SNAP / "openapi" / "ksq_isu_base_info" / f"{T}.json").unlink()
        c = fr.check_krx(T, SNAP)
        self.assertEqual(c.status, fr.FAIL)
        self.assertIn("stk_bydd_trd 12/02", c.detail)
        self.assertIn("ksq_isu_base_info 12/04", c.detail)
        self.assertIn("2개", c.detail)


class ModelTest(TempRootTest):
    def test_before_ml_is_not_needed(self):
        self.assertEqual(fr.check_model("2026-11-20").status, fr.OK)

    def test_missing_matching_and_tampered(self):
        folder = self.tmp / "models" / "final"
        with mock.patch.object(signals, "FINAL_MODEL_DIR", folder):
            self.assertEqual(fr.check_model(T).status, fr.FAIL)
            folder.mkdir(parents=True)
            for name in ("final_gate.txt", "final_ranker.txt", "final_aux.joblib"):
                (folder / name).write_text(name, encoding="utf-8")
            (folder / "final_sha256.json").write_text(json.dumps(signals.final_sha256(folder)), encoding="utf-8")
            self.assertEqual(fr.check_model(T).status, fr.OK)
            (folder / "final_gate.txt").write_text("바뀜", encoding="utf-8")
            self.assertEqual(fr.check_model(T).status, fr.FAIL)


class AlertsTest(TempRootTest):
    NEEDED = ["2026-12-01", "2026-12-02", "2026-12-03", T]

    def have(self, *days):
        for d in days:
            io.write_table("alerts", empty_frame("alerts"), date=d)

    def check(self, now):
        return fr.check_alerts(T, now, needed=lambda t: self.NEEDED)

    def test_all_present(self):
        self.have(*self.NEEDED)
        self.assertEqual(self.check(kst("2026-12-05 09:00")).status, fr.OK)

    def test_only_signal_day_missing(self):
        self.have(*self.NEEDED[:-1])
        early = self.check(kst("2026-12-04 20:00"))
        self.assertEqual(early.status, fr.WARN)
        self.assertIn("12/05 08:00 뒤", early.detail)
        self.assertIn("지금 만들 수 있다", self.check(kst("2026-12-05 08:00")).detail)

    def test_older_days_missing(self):
        self.have(T)
        c = self.check(kst("2026-12-05 09:00"))
        self.assertEqual(c.status, fr.FAIL)
        self.assertIn("3일 (2026-12-01~2026-12-03)", c.detail)

    def test_range_error_is_reported(self):
        def boom(t):
            raise FileNotFoundError("index 없음")
        self.assertEqual(fr.check_alerts(T, kst("2026-12-05 09:00"), needed=boom).status, fr.FAIL)


class DisclosureTest(unittest.TestCase):
    def test_module_missing(self):
        with mock.patch.object(fr.importlib, "import_module", side_effect=ModuleNotFoundError("x")):
            self.assertEqual(fr.check_disclosures(T).status, fr.WARN)

    def test_report(self):
        fake = types.SimpleNamespace(check_disclosure_inputs=lambda d: {"ready": False, "required_slots": 38,
                                                                      "gaps": [{}, {}]})
        with mock.patch.object(fr.importlib, "import_module", return_value=fake):
            c = fr.check_disclosures(T)
        self.assertEqual((c.status, c.detail), (fr.FAIL, "컷오프 전 확인 36/38"))


class KeyTest(TempRootTest):
    def test_key_from_env_file_or_missing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(fr.check_opendart_key().status, fr.FAIL)
            (self.tmp / ".env").write_text("OPENDART_API_KEY=abc\n", encoding="utf-8")
            c = fr.check_opendart_key()
        self.assertEqual(c.status, fr.OK)
        self.assertNotIn("abc", c.detail)                                     # 값은 보여 주지 않는다


class RunChecksTest(TempRootTest):
    def test_one_broken_check_does_not_stop_others(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(fr, "check_krx", side_effect=RuntimeError("깨짐")), \
                mock.patch.object(fr, "check_model", return_value=fr.Check("최종 모델", fr.OK, "")), \
                mock.patch.object(fr, "check_alerts", return_value=fr.Check("경보 파일", fr.OK, "")), \
                mock.patch.object(fr, "check_disclosures", return_value=fr.Check("공시 사전점검", fr.OK, "")):
            checks = fr.run_checks(T, kst("2026-12-05 09:00"))
        self.assertEqual(len(checks), 6)
        self.assertEqual([c.status for c in checks].count(fr.FAIL), 2)      # KRX(깨짐) + 키 없음
        broken = next(c for c in checks if "깨짐" in c.detail)
        self.assertEqual((broken.name, broken.status), ("KRX 원본", fr.FAIL))

    def test_invalid_date(self):
        self.assertEqual(fr.main(["--date", "2026-13-01"]), 1)


if __name__ == "__main__":
    unittest.main()
