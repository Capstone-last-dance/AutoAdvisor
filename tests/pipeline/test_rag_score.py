"""src/pipeline/rag_score.py 테스트 (작업 D-11, 6.7절 평가, PM 기준 11/30)."""

import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.common import io
from src.pipeline import rag_score as rs

DAY = "2026-12-04"
NOTICE = "최근 20거래일 공시: 조회된 근거가 없습니다."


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

    def test_pm_defaults(self):
        self.assertEqual((rs.DEFAULT_N, rs.DEFAULT_SEED), (50, 20261121))


class SheetTest(TempRootTest):
    def setUp(self):
        super().setUp()
        self.recs = [
            record("000010", "공시 A가 있었다 [1]\n공시 B가 있었다 [2]",
                   [(1, f"{DAY}T15:29:59+09:00"), (2, f"{DAY}T15:30:00+09:00")]),   # 2는 15:30 정각 = 그때부터
            record("000020", "근거 없는 문장\n없는 번호 인용 [9]", [(1, "2026-12-01T23:59:59+09:00")]),
            record("000030", NOTICE, []),                                          # 고정 안내문
        ]
        io.write_evidence(DAY, self.recs)

    def make(self, path, scorer="D", n="3", extra=()):
        return rs.main(["sheet", "--dates", DAY, "--n", n, "--scorer", scorer, "--out", str(path), *extra])

    def fill(self, path, supported, after):
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        scored = df["excluded"] != "notice"
        df.loc[scored, "supported"], df.loc[scored, "after_cutoff"] = supported, after
        df.to_csv(path, index=False, encoding="utf-8-sig")

    def test_rows_and_auto_flags(self):
        rows = rs.sheet_rows(self.recs, "D")
        self.assertEqual(len(rows), 5)
        a1, a2, b1, b2, notice = rows
        self.assertEqual((a1["auto_after_cutoff"], a2["auto_after_cutoff"]), ("", "Y"))
        self.assertEqual((b1["auto_no_citation"], b2["auto_no_citation"]), ("Y", "Y"))
        self.assertEqual((notice["excluded"], notice["auto_no_citation"]), ("notice", ""))
        self.assertEqual({r["supported"] for r in rows}, {""})          # 판정 칸은 비워 둔다

    def test_notice_needs_empty_sources(self):
        with_source = record("000040", NOTICE, [(1, "2026-12-01T23:59:59+09:00")])
        self.assertFalse(rs.is_notice(with_source))
        self.assertTrue(rs.is_notice(self.recs[2]))

    def test_same_seed_same_sample_and_short_sample(self):
        a = rs.sample_records([DAY], 2, seed=7)
        self.assertEqual([r["ticker"] for r in a], [r["ticker"] for r in rs.sample_records([DAY], 2, seed=7)])
        self.assertEqual(len(rs.sample_records([DAY], 50, seed=7)), 3)  # 50건 미만이면 모두 쓴다

    def test_short_sample_is_announced(self):
        from contextlib import redirect_stdout
        from io import StringIO
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(self.make(self.tmp / "d.csv", n="50"), 0)
        self.assertIn("표본 미달", out.getvalue())
        self.assertIn("SHA-256", out.getvalue())

    def test_sha256_must_match(self):
        good = rs.evidence_sha256(DAY)
        self.assertEqual(self.make(self.tmp / "d.csv", extra=["--sha256", f"{DAY}={good}"]), 0)
        self.assertEqual(self.make(self.tmp / "x.csv", extra=["--sha256", f"{DAY}={'0' * 64}"]), 1)
        self.assertFalse((self.tmp / "x.csv").exists())

    def test_score_excludes_notice_and_counts_p_in_denominator(self):
        path = self.tmp / "d.csv"
        self.make(path)
        self.fill(path, ["Y", "Y", "N", "P"], ["N", "N", "N", "N"])
        result = rs.score(rs.read_sheet(path))
        self.assertEqual((result["items"], result["notice_items"], result["sentences"]), (3, 1, 4))
        self.assertAlmostEqual(result["support_ratio"], 2 / 4)            # Y / (Y + P + N)
        self.assertFalse(result["pass"])

    def test_pass_and_after_cutoff(self):
        path = self.tmp / "d.csv"
        self.make(path)
        self.fill(path, "Y", "N")
        self.assertTrue(rs.score(rs.read_sheet(path))["pass"])
        self.fill(path, "Y", ["Y", "N", "N", "N"])
        self.assertFalse(rs.score(rs.read_sheet(path))["pass"])           # 15:30부터의 정보 1건

    def test_compare_skips_notice(self):
        a, b = self.tmp / "pm.csv", self.tmp / "d.csv"
        self.make(a, "PM")
        self.make(b, "D")
        self.fill(a, ["Y", "Y", "N", "Y"], "N")
        self.fill(b, ["Y", "P", "N", "Y"], ["N", "Y", "N", "N"])
        diff = rs.compare(rs.read_sheet(a), rs.read_sheet(b))
        self.assertEqual(len(diff), 1)

    def test_unfilled_sheet_is_refused(self):
        path = self.tmp / "d.csv"
        self.make(path)
        with self.assertRaisesRegex(ValueError, "채우지 않았거나"):
            rs.read_sheet(path)
        self.assertEqual(rs.main(["score", str(path)]), 1)


if __name__ == "__main__":
    unittest.main()
