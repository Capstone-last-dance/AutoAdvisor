"""src/pipeline/rag_score.py 테스트 (작업 D-11, 6.7절 평가)."""

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.common import io
from src.pipeline import rag_score as rs

DAY = "2026-12-04"


def record(ticker, summary, sources, date=DAY, signal_type="rank"):
    return {"date": date, "ticker": ticker, "signal_type": signal_type, "summary": summary,
            "sources": [{"n": n, "type": "disclosure", "id": f"id{n}", "title": f"공시{n}",
                         "url": f"https://dart.fss.or.kr/x?{n}", "timestamp": ts} for n, ts in sources],
            "disclaimer": io.DISCLAIMER}


class TempRootTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._root, io.ROOT = io.ROOT, self.tmp

    def tearDown(self):
        io.ROOT = self._root
        shutil.rmtree(self.tmp, ignore_errors=True)


class SplitTest(unittest.TestCase):
    def test_template_lines(self):
        s = "최근 20거래일 공시: A (2026-11-26) [1]\n최근 20거래일 공시: B (2026-11-09) [2]"
        self.assertEqual(len(rs.split_sentences(s)), 2)

    def test_llm_sentences_on_one_line(self):
        s = "회사가 유상증자를 결정했다 [1]. 최대주주가 바뀌었다 [2] 감사의견은 적정이다 [3]."
        self.assertEqual(rs.split_sentences(s), ["회사가 유상증자를 결정했다 [1].", "최대주주가 바뀌었다 [2]",
                                                 "감사의견은 적정이다 [3]."])


class SheetTest(TempRootTest):
    def setUp(self):
        super().setUp()
        self.recs = [
            record("000010", "공시 A가 있었다 [1]\n공시 B가 있었다 [2]",
                   [(1, f"{DAY}T15:29:59+09:00"), (2, f"{DAY}T15:30:00+09:00")]),   # 2는 15:30 정각 = 이후
            record("000020", "근거 없는 문장\n없는 번호 인용 [9]", [(1, "2026-12-01T23:59:59+09:00")]),
            record("000030", "공시 C [1]", [(1, "2026-12-02T23:59:59+09:00")], signal_type="crash"),
        ]
        io.write_evidence(DAY, self.recs)

    def test_rows_and_auto_flags(self):
        rows = rs.sheet_rows(self.recs, "D")
        self.assertEqual(len(rows), 5)
        a1, a2, b1, b2, _ = rows
        self.assertEqual((a1["auto_after_cutoff"], a2["auto_after_cutoff"]), ("", "Y"))
        self.assertEqual((b1["auto_no_citation"], b2["auto_no_citation"]), ("Y", "Y"))
        self.assertIn("공시1", a1["sources"])
        self.assertEqual({r["scorer"] for r in rows}, {"D"})
        self.assertEqual({r["supported"] for r in rows}, {""})          # 판정 칸은 비워 둔다

    def test_same_seed_same_sample(self):
        a = rs.sample_records([DAY], 2, seed=7)
        b = rs.sample_records([DAY], 2, seed=7)
        self.assertEqual([r["ticker"] for r in a], [r["ticker"] for r in b])
        with self.assertRaises(ValueError):
            rs.sample_records([DAY], 4, seed=7)

    def fill(self, path, supported, after):
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        df["supported"], df["after_cutoff"] = supported, after
        df.to_csv(path, index=False, encoding="utf-8-sig")

    def test_score_and_compare(self):
        a, b = self.tmp / "pm.csv", self.tmp / "d.csv"
        for path, scorer in ((a, "PM"), (b, "D")):
            self.assertEqual(rs.main(["sheet", "--dates", DAY, "--n", "3", "--seed", "1",
                                      "--scorer", scorer, "--out", str(path)]), 0)
        self.fill(a, ["Y", "Y", "N", "Y", "Y"], ["N", "N", "N", "N", "N"])
        self.fill(b, ["Y", "P", "N", "Y", "Y"], ["N", "Y", "N", "N", "N"])
        ra, rb = rs.score(rs.read_sheet(a)), rs.score(rs.read_sheet(b))
        self.assertAlmostEqual(ra["support_ratio"], 0.8)
        self.assertFalse(ra["pass"])                                       # 0.80 < 0.90
        self.assertEqual((rb["partial"], rb["after_cutoff"]), (1, 1))
        diff = rs.compare(rs.read_sheet(a), rs.read_sheet(b))
        self.assertEqual(len(diff), 1)

    def test_unfilled_sheet_is_refused(self):
        path = self.tmp / "d.csv"
        rs.main(["sheet", "--dates", DAY, "--n", "3", "--seed", "1", "--scorer", "D", "--out", str(path)])
        with self.assertRaisesRegex(ValueError, "채우지 않았거나"):
            rs.read_sheet(path)
        self.assertEqual(rs.main(["score", str(path)]), 1)

    def test_pass(self):
        path = self.tmp / "d.csv"
        rs.main(["sheet", "--dates", DAY, "--n", "3", "--seed", "1", "--scorer", "D", "--out", str(path)])
        self.fill(path, "Y", "N")
        self.assertTrue(rs.score(rs.read_sheet(path))["pass"])


if __name__ == "__main__":
    unittest.main()
