"""src/pipeline/rag_score.py 테스트 (작업 D-11, 6.7절 평가, PM 기준 11/30·12/1)."""

import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd

from src.common import io
from src.pipeline import rag_score as rs

DAY = "2026-12-04"
NO_DISC = "최근 20거래일 공시: 조회된 근거가 없습니다."
NO_NEWS = "최근 20거래일 뉴스: 조회된 기사가 없습니다."


def record(ticker, summary, sources, date=DAY, signal_type="rank"):
    return {"date": date, "ticker": ticker, "signal_type": signal_type, "summary": summary,
            "sources": [{"n": n, "type": "disclosure", "id": f"id{n}", "title": f"공시{n}",
                         "url": f"https://dart.fss.or.kr/x?{n}", "timestamp": ts} for n, ts in sources],
            "disclaimer": io.DISCLAIMER}


class SplitTest(unittest.TestCase):
    def test_template_lines(self):
        s = "최근 20거래일 공시: A (2026-11-26) [1]\n최근 20거래일 공시: B (2026-11-09) [2]"
        self.assertEqual(len(rs.split_sentences(s)), 2)

    def test_llm_sentences_on_one_line(self):
        s = "회사가 유상증자를 결정했다 [1]. 최대주주가 바뀌었다 [2] 감사의견은 적정이다 [3]."
        self.assertEqual(rs.split_sentences(s), ["회사가 유상증자를 결정했다 [1].", "최대주주가 바뀌었다 [2]",
                                                 "감사의견은 적정이다 [3]."])

    def test_bracket_in_title_does_not_split(self):
        lines = ["최근 20거래일 뉴스: [AI그래픽] 2026 KBO 페어플레이상 수상자 정리 (뉴스핌, 2026-12-03) [4]",
                 "최근 20거래일 뉴스: 영풍 MBK 매각 [시그널] (서울경제, 2026-12-03) [2]",
                 "최근 20거래일 공시: 거래소공시 [기재정정]생산중단 (2026-11-24) [1]"]
        self.assertEqual(rs.split_sentences("\n".join(lines)), lines)
        self.assertEqual(rs.split_sentences("A를 결정했다 [12] B가 바뀌었다 [3]"), ["A를 결정했다 [12]", "B가 바뀌었다 [3]"])

    def test_pm_defaults(self):
        self.assertEqual((rs.DEFAULT_N, rs.DEFAULT_SEED), (50, 20261121))

    def test_notice_is_per_sentence(self):
        self.assertTrue(rs.is_notice(NO_DISC))
        self.assertTrue(rs.is_notice(NO_NEWS))
        self.assertTrue(rs.is_notice("최근 20거래일 뉴스: 수집되지 않은 기간입니다."))   # 뉴스 미수집 (PM 12/5)
        self.assertFalse(rs.is_notice("조회된 근거가 없습니다만 유상증자를 결정했다 [1]"))   # 인용이 있으면 주장이다


class SheetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.recs = [
            record("000010", "공시 A가 있었다 [1]\n공시 B가 있었다 [2]",
                   [(1, f"{DAY}T15:29:59+09:00"), (2, f"{DAY}T15:30:00+09:00")]),   # 2는 15:30 정각 = 그때부터
            record("000020", "근거 없는 문장\n없는 번호 인용 [9]", [(1, "2026-12-01T23:59:59+09:00")]),
            record("000030", NO_DISC, []),                                         # 안내문만 있는 건
            record("000040", f"{NO_DISC}\n기사에서 실적 개선이 보도됐다 [1]",           # 공시 안내문 + 뉴스 주장
                   [(1, "2026-12-03T10:00:00+09:00")]),
        ]
        self.jsonl = self.tmp / "llm.jsonl"
        self.jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in self.recs) + "\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, path, scorer="D", n="4", extra=()):
        return rs.main(["sheet", "--jsonl", str(self.jsonl), "--n", n, "--scorer", scorer, "--out", str(path), *extra])

    def fill(self, path, supported, after):
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        scored = df["excluded"] != "notice"
        df.loc[scored, "supported"], df.loc[scored, "after_cutoff"] = supported, after
        df.to_csv(path, index=False, encoding="utf-8-sig")

    def test_rows_auto_flags_and_line_notice(self):
        rows = rs.sheet_rows(self.recs, "D", "abc")
        self.assertEqual(len(rows), 7)
        a1, a2, b1, b2, only, mixed_notice, mixed_claim = rows
        self.assertEqual((a1["auto_after_cutoff"], a2["auto_after_cutoff"]), ("", "Y"))
        self.assertEqual((b1["auto_no_citation"], b2["auto_no_citation"]), ("Y", "Y"))
        self.assertEqual((only["excluded"], mixed_notice["excluded"]), ("notice", "notice"))
        self.assertEqual(mixed_claim["excluded"], "")                    # 같은 건의 실제 주장은 채점한다
        self.assertEqual({r["input_sha256"] for r in rows}, {"abc"})

    def test_explicit_jsonl_and_sha256(self):
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(self.make(self.tmp / "d.csv", extra=["--sha256", rs.file_sha256(self.jsonl)]), 0)
        self.assertIn(rs.file_sha256(self.jsonl), out.getvalue())
        sheet = pd.read_csv(self.tmp / "d.csv", dtype=str, encoding="utf-8-sig")
        self.assertEqual(set(sheet["input_sha256"]), {rs.file_sha256(self.jsonl)})   # 표본과 SHA가 같은 파일
        self.assertEqual(self.make(self.tmp / "x.csv", extra=["--sha256", "0" * 64]), 1)
        self.assertFalse((self.tmp / "x.csv").exists())

    def test_bad_jsonl_is_refused(self):
        bad = self.tmp / "bad.jsonl"
        bad.write_text(json.dumps({"date": DAY, "ticker": "000010"}) + "\n", encoding="utf-8")
        self.assertEqual(rs.main(["sheet", "--jsonl", str(bad), "--scorer", "D", "--out", str(self.tmp / "b.csv")]), 1)

    def test_same_seed_same_sample_and_short_sample(self):
        a = rs.sample_records(self.recs, 2, seed=7)
        self.assertEqual([r["ticker"] for r in a], [r["ticker"] for r in rs.sample_records(self.recs, 2, seed=7)])
        self.assertEqual(len(rs.sample_records(self.recs, 50, seed=7)), 4)
        out = StringIO()
        with redirect_stdout(out):
            self.make(self.tmp / "d.csv", n="50")
        self.assertIn("표본 미달", out.getvalue())

    def test_score_excludes_notice_lines_and_counts_p(self):
        path = self.tmp / "d.csv"
        self.make(path)
        self.fill(path, ["Y", "Y", "N", "P", "Y"], "N")
        r = rs.score(rs.read_sheet(path))
        self.assertEqual((r["items"], r["notice_sentences"], r["notice_only_items"], r["sentences"]), (4, 2, 1, 5))
        self.assertAlmostEqual(r["support_ratio"], 3 / 5)                # Y / (Y + P + N)
        self.assertFalse(r["pass"])

    def test_pass_and_after_cutoff(self):
        path = self.tmp / "d.csv"
        self.make(path)
        self.fill(path, "Y", "N")
        self.assertTrue(rs.score(rs.read_sheet(path))["pass"])
        self.fill(path, "Y", ["Y", "N", "N", "N", "N"])
        self.assertFalse(rs.score(rs.read_sheet(path))["pass"])

    def two_sheets(self):
        a, b = self.tmp / "pm.csv", self.tmp / "d.csv"
        self.make(a, "PM")
        self.make(b, "D")
        self.fill(a, ["Y", "Y", "N", "Y", "Y"], "N")
        self.fill(b, ["Y", "P", "N", "Y", "Y"], ["N", "Y", "N", "N", "N"])
        return a, b

    def test_compare_lists_disagreements(self):
        a, b = self.two_sheets()
        self.assertEqual(len(rs.compare(rs.read_sheet(a), rs.read_sheet(b))), 1)

    def test_compare_refuses_different_sentence(self):
        # 같은 위치에 다른 문장이 있으면 판정이 같아도 비교하지 않는다 (PM #102 리뷰)
        a, b = self.two_sheets()
        df = pd.read_csv(b, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        df.loc[0, "sentence"] = "다른 문장 [1]"
        df.to_csv(b, index=False, encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "sentence"):
            rs.compare(rs.read_sheet(a), rs.read_sheet(b))

    def test_compare_refuses_different_input(self):
        a, b = self.two_sheets()
        df = pd.read_csv(b, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        df["input_sha256"] = "f" * 64
        df.to_csv(b, index=False, encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "입력 SHA-256"):
            rs.compare(rs.read_sheet(a), rs.read_sheet(b))

    def test_unfilled_sheet_is_refused(self):
        path = self.tmp / "d.csv"
        self.make(path)
        with self.assertRaisesRegex(ValueError, "채우지 않았거나"):
            rs.read_sheet(path)
        self.assertEqual(rs.main(["score", str(path)]), 1)


if __name__ == "__main__":
    unittest.main()
