"""app/ 대시보드 테스트 (작업 D-05, 6.11절 완료 기준 1~4).

실행: python -m pytest tests/app
"""

import ast
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.common import io
from src.events import alerts as m9
from src.pipeline.make_dashboard_sample import SIGNAL_DATES, TICKERS, write_sample
from src.pipeline.make_dashboard_sample import main as sample_main
from src.pipeline.run_weekly import empty_frame
from tests.common.test_io import sample

REPO_DIR = Path(__file__).resolve().parents[2]
APP = REPO_DIR / "app"
PAGES = [APP / "Home.py", *sorted((APP / "pages").glob("*.py"))]
sys.path.insert(0, str(APP))

import dashboard as ui  # noqa: E402


def io_read(root, name, **kwargs):
    saved, io.ROOT = io.ROOT, root
    try:
        return io.read_table(name, **kwargs)
    finally:
        io.ROOT = saved


class RootTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._env = os.environ.get("DASHBOARD_DATA_ROOT")
        os.environ["DASHBOARD_DATA_ROOT"] = str(self.tmp)

    def tearDown(self):
        if self._env is None:
            del os.environ["DASHBOARD_DATA_ROOT"]
        else:
            os.environ["DASHBOARD_DATA_ROOT"] = self._env
        io.ROOT = ui.REPO_ROOT
        shutil.rmtree(self.tmp, ignore_errors=True)

    def open(self, page):
        at = AppTest.from_file(str(page), default_timeout=60).run()
        self.assertFalse(at.exception, f"{page.name}: {at.exception}")
        return at

    def captions(self, at):
        return " ".join(c.value for c in at.caption)


class SamplePagesTest(RootTest):
    def setUp(self):
        super().setUp()
        write_sample(self.tmp)

    def test_all_pages_open_with_header_and_disclaimer(self):
        for page in PAGES:
            with self.subTest(page=page.name):
                text = self.captions(self.open(page))
                self.assertIn(f"최신 신호일: {SIGNAL_DATES[-1]}", text)
                self.assertIn("파일 생성 시각", text)
                self.assertIn(io.DISCLAIMER, text)

    def test_weekly_signals_tables(self):
        at = self.open(APP / "pages" / "1_weekly_signals.py")
        flagged, candidates, portfolio = [d.value for d in at.dataframe]
        self.assertEqual(len(flagged), 4)
        self.assertEqual(len(candidates), 20)
        self.assertEqual(list(candidates["rank"]), sorted(candidates["rank"]))
        for table in (flagged, candidates, portfolio):
            self.assertTrue(table["종목"].str.fullmatch(r"샘플종목\d{2} \(\d{6}\)").all())   # 종목명 (종목코드)
        self.assertEqual(len(portfolio), 5)

    def test_alert_names_use_prereg(self):
        at = self.open(APP / "pages" / "2_alerts.py")
        table = at.dataframe[0].value
        names = ui.trigger_names()
        self.assertEqual(set(table["경보 유형"]), {names["T1"], names["T5"]})

    def test_evidence_shows_summary(self):
        at = self.open(APP / "pages" / "3_evidence.py")
        self.assertTrue(any("샘플 요약" in m.value for m in at.markdown))
        cards = " ".join(m.value for m in at.markdown)
        self.assertIn("공시 1 · 뉴스 0", cards)          # 출처 종류별 건수 (OpenDART만이 아니다)
        self.assertNotIn("모두 OpenDART", cards)

    def test_news_source_has_no_receipt_number(self):
        saved, io.ROOT = io.ROOT, self.tmp
        date = SIGNAL_DATES[-1]
        recs = io.read_evidence(date)
        recs[0]["sources"].append({"n": 2, "type": "news", "id": "bigkinds:0410", "title": "샘플 기사",
                                   "url": "https://example.com/news", "timestamp": f"{date}T08:00:00+09:00"})
        io.write_evidence(date, recs)
        io.ROOT = saved
        text = " ".join(m.value for m in self.open(APP / "pages" / "3_evidence.py").markdown)
        self.assertIn(f"뉴스 · 공개일 {date}", text)
        self.assertNotIn("bigkinds:0410", text)          # 접수번호는 공시에만
        self.assertIn("접수번호 sample", text)
        self.assertIn("공시 1 · 뉴스 1", text)

    def test_no_source_notice_names_news(self):
        saved, io.ROOT = io.ROOT, self.tmp
        date = SIGNAL_DATES[-1]
        recs = io.read_evidence(date)
        recs.append({**recs[0], "ticker": "000020", "sources": [], "summary": "출처 없는 샘플"})
        io.write_evidence(date, recs)
        io.ROOT = saved
        text = " ".join(m.value for m in self.open(APP / "pages" / "3_evidence.py").markdown)
        self.assertIn("인용할 공시·뉴스가 없습니다", text)

    def test_new_signal_file_shows_after_rerun(self):
        at = self.open(APP / "Home.py")
        saved, io.ROOT = io.ROOT, self.tmp
        new = "2026-11-20"
        df = sample("signals"); df["date"] = pd.Timestamp(new)
        io.write_table("signals", df, date=new)
        io.ROOT = saved
        at.run()
        self.assertFalse(at.exception)
        self.assertIn(f"최신 신호일: {new}", self.captions(at))

    def test_portfolio_builder_follows_signal_date(self):
        page = APP / "pages" / "1_weekly_signals.py"
        html = lambda at: " ".join(m.value for m in at.markdown)
        self.assertIn("버퍼 규칙과 리스크 레이어", html(self.open(page)))   # 샘플 11/13: 버퍼 규칙
        saved, io.ROOT = io.ROOT, self.tmp
        new = "2026-12-04"
        df = sample("signals"); df["date"] = pd.Timestamp(new)
        io.write_table("signals", df, date=new)
        io.ROOT = saved
        self.assertIn("nw_cap 규칙과 리스크 레이어", html(self.open(page)))

    def test_nw_cap_start_matches_b_module(self):
        import re
        text = (APP / "pages" / "1_weekly_signals.py").read_text(encoding="utf-8")
        page = re.search(r'NW_CAP_START = "([\d-]+)"', text).group(1)
        b = re.search(r'^START = pd\.Timestamp\("([\d-]+)"\)',
                      (ui.REPO_ROOT / "src" / "portfolio" / "t7nw.py").read_text(encoding="utf-8"), re.M).group(1)
        self.assertEqual(page, b)


    def test_forward_outcome_counts_er_only_rows(self):
        # 11/06 기준선 기록처럼 포트폴리오 수익률 없이 ER 평균만 있는 주도 성과 기록으로 센다
        path = self.tmp / "forward_log.csv"
        log = pd.read_csv(path)
        for col in ("mean_er_top20", "mean_er_flagged", "portfolio_return", "bm_return"):
            log[col] = float("nan")
        log.loc[0, ["mean_er_top20", "mean_er_flagged"]] = [0.08, 0.13]
        log.to_csv(path, index=False)
        at = self.open(APP / "pages" / "5_forward_test.py")
        card = next(m.value for m in at.markdown if "성과 기록" in m.value)
        self.assertRegex(card, r'성과 기록</div><div class="v">1<small>')

class EmptyPagesTest(RootTest):
    def test_all_pages_open_without_data(self):
        for page in PAGES:
            with self.subTest(page=page.name):
                text = self.captions(self.open(page))
                self.assertIn("최신 신호일: 없음", text)
                self.assertIn(io.DISCLAIMER, text)

    def test_performance_without_reports(self):
        at = self.open(APP / "pages" / "4_performance.py")
        self.assertEqual(at.info[0].value, "확정된 결과 없음")


class PerformancePageTest(RootTest):
    """D-09: reports/final/이 있을 때와 일부만 있을 때, 형식이 틀렸을 때."""

    PAGE = APP / "pages" / "4_performance.py"

    def test_sample_reports_show_tables_and_chart(self):
        write_sample(self.tmp)
        at = self.open(self.PAGE)
        self.assertEqual(len(at.info), 0)
        kpi, periods = at.dataframe[0].value, at.dataframe[1].value
        self.assertEqual(list(kpi["게이트"]), [f"G{i}" for i in range(8)])
        self.assertEqual(list(periods["구간"]), ["P1", "P2"])
        text = self.captions(at)
        self.assertIn("기간: 2026-08-03 ~ 2026-11-13", text)   # NAV 그림 아래 캡션
        self.assertIn(io.DISCLAIMER, text)

    def test_partial_reports(self):
        final = self.tmp / "reports" / "final"
        final.mkdir(parents=True)
        (final / "summary.pdf").write_bytes(b"x")
        at = self.open(self.PAGE)
        texts = " ".join(m.value for m in at.markdown)
        self.assertIn("KPI 판정 표가 아직 없습니다.", texts)
        self.assertIn("NAV 자료가 아직 없습니다.", texts)
        self.assertIn("summary.pdf", texts)

    def test_bad_format_shows_error_without_path(self):
        final = self.tmp / "reports" / "final"
        final.mkdir(parents=True)
        (final / "kpi.csv").write_text("gate,value\nG0,1\n", encoding="utf-8")
        at = self.open(self.PAGE)
        self.assertEqual(len(at.error), 1)
        self.assertIn("kpi.csv를 읽지 못해", at.error[0].value)
        self.assertNotIn(str(self.tmp), at.error[0].value)


class AlertTimingTest(RootTest):
    SIGNAL = SIGNAL_DATES[-1]

    def setUp(self):
        super().setUp()
        write_sample(self.tmp)
        self.alert_empty("2026-11-11")
        self.top = io_read(self.tmp, "signals", date=self.SIGNAL).sort_values("rank")["ticker"].iloc[0]

    def alert(self, day, available, ticker=None):
        ticker = ticker or self.top
        saved, io.ROOT = io.ROOT, self.tmp
        try:
            io.write_table("alerts", pd.DataFrame({
                "date": [pd.Timestamp(day)],
                "ticker": [ticker],
                "trigger_type": ["T1"],
                "rcept_no": [f"{day.replace('-', '')}000001"],
                "report_nm": ["샘플 공시"],
                "rcept_dt": pd.to_datetime([pd.NaT]).tz_localize(ui.KST),
                "available_at": pd.to_datetime([available]).tz_localize(ui.KST),
                "generated_at": pd.to_datetime([available]).tz_localize(ui.KST),
            }), date=day)
        finally:
            io.ROOT = saved

    def alert_empty(self, day):
        saved, io.ROOT = io.ROOT, self.tmp
        try:
            io.write_table("alerts", empty_frame("alerts"), date=day)
        finally:
            io.ROOT = saved

    def candidates(self):
        table = self.open(APP / "pages" / "1_weekly_signals.py").dataframe[1].value
        table["종목코드"] = table["종목"].str.extract(r"(\d{6})\)?$")[0]   # "종목명 (종목코드)" 또는 코드만
        return table

    def test_old_alert_outside_window_is_ignored(self):
        self.alert("2026-09-01", "2026-09-01 10:00:00")
        self.assertIn(self.top, set(self.candidates()["종목코드"]))
        at = self.open(APP / "pages" / "2_alerts.py")
        self.assertEqual(len(at.dataframe), 0)
        self.assertEqual(len(at.warning), 0)
        self.assertEqual(at.info[0].value, "최근 20거래일 확정 경보 0건입니다.")
        self.assertEqual(self.open(APP / "Home.py").metric[1].value, "0건")

    def test_missing_day_is_not_zero(self):
        # 범위 안 달력일에 파일이 없으면 0건이 아니라 미수집이다 (PM #50 리뷰)
        (self.tmp / "alerts" / "2026-11-08.parquet").unlink()                # 일요일
        at = self.open(APP / "pages" / "2_alerts.py")
        self.assertEqual(len(at.info), 0)
        self.assertIn("미수집", at.warning[0].value)
        self.assertIn("2026-11-08", at.warning[0].value)
        self.assertEqual(self.open(APP / "Home.py").metric[1].value, "미수집")

    def test_unreadable_file_is_not_zero(self):
        self.garbage("alerts/2026-11-09.parquet")
        at = self.open(APP / "pages" / "2_alerts.py")
        self.assertEqual(len(at.info), 0)
        self.assertIn("읽지 못한 경보 파일", at.warning[0].value)

    def test_missing_day_still_shows_found_alerts(self):
        (self.tmp / "alerts" / "2026-11-08.parquet").unlink()
        self.alert("2026-11-10", "2026-11-10 10:00:00")
        at = self.open(APP / "pages" / "2_alerts.py")
        self.assertIn("미수집", at.warning[0].value)
        self.assertEqual(len(at.dataframe[0].value), 1)

    def test_alert_inside_window_applies(self):
        self.alert("2026-10-19", "2026-10-19 10:00:00")              # 11/13부터 세어 20번째 거래일
        self.assertNotIn(self.top, set(self.candidates()["종목코드"]))
        self.assertEqual(len(self.open(APP / "pages" / "2_alerts.py").dataframe[0].value), 1)

    def test_window_uses_actual_trading_days(self):
        saved, io.ROOT = io.ROOT, self.tmp
        try:
            for day in ("2026-11-09", "2026-11-10", "2026-11-13"):
                self.alert(day, f"{day} 10:00:00")
            io.ROOT = self.tmp
            index = io.read_table("index")
            io.write_table("index", index[index["date"] != pd.Timestamp("2026-11-12")])
            window = ui.alert_window(3, until=self.SIGNAL)
            self.assertEqual(window.files, ["2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13"])  # 11/12는 거래일이 아니어도 달력일로 든다
            self.assertEqual(window.missing, ())
        finally:
            io.ROOT = saved

    def test_weekend_alert_inside_window_applies(self):
        self.alert("2026-11-07", "2026-11-07 10:00:00")              # 토요일
        self.assertNotIn(self.top, set(self.candidates()["종목코드"]))
        table = self.open(APP / "pages" / "2_alerts.py").dataframe[0].value
        self.assertEqual(list(table["날짜"]), ["2026-11-07"])

    def test_weekend_alert_after_cutoff_does_not_change_signal(self):
        self.alert("2026-11-14", "2026-11-14 10:00:00")
        self.assertIn(self.top, set(self.candidates()["종목코드"]))

    def cut_index(self, last):
        index = io_read(self.tmp, "index")
        saved, io.ROOT = io.ROOT, self.tmp
        try:
            io.write_table("index", index[index["date"] <= pd.Timestamp(last)])
        finally:
            io.ROOT = saved

    def garbage(self, relative):
        path = self.tmp / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a complete file")

    def test_alert_after_confirmed_calendar_is_not_counted(self):
        self.alert("2026-11-16", "2026-11-16 18:00:00")
        at = self.open(APP / "pages" / "2_alerts.py")
        self.assertEqual(len(at.dataframe), 0)
        self.assertIn("경보 기준일: 2026-11-13", self.captions(at))
        self.assertIn("2026-11-13까지만", at.warning[0].value)

    def test_lagging_calendar_keeps_real_twenty_days(self):
        first = pd.bdate_range(end="2026-10-08", periods=20)[0].strftime("%Y-%m-%d")
        self.alert(first, f"{first} 10:00:00")
        self.alert("2026-10-09", "2026-10-09 10:00:00")              # 지수 끝 뒤의 휴장일
        self.cut_index("2026-10-08")
        at = self.open(APP / "pages" / "2_alerts.py")
        self.assertEqual(list(at.dataframe[0].value["날짜"]), [first])

    def test_signal_after_calendar_holds_candidates(self):
        self.cut_index("2026-11-06")
        at = self.open(APP / "pages" / "1_weekly_signals.py")
        self.assertIn("보류", at.warning[0].value)
        self.assertIn("2026-11-06", at.warning[0].value)
        self.assertEqual(len(at.dataframe), 2)

    def test_no_alert_files_holds_candidates(self):
        for p in (self.tmp / "alerts").glob("*.parquet"):
            p.unlink()
        at = self.open(APP / "pages" / "1_weekly_signals.py")
        self.assertIn("경보 파일이 아직 하나도 없습니다", at.error[0].value)
        self.assertEqual(len(at.dataframe), 2)

    def test_missing_needed_day_holds_candidates(self):
        (self.tmp / "alerts" / "2026-11-08.parquet").unlink()
        at = self.open(APP / "pages" / "1_weekly_signals.py")
        self.assertIn("미수집", at.error[0].value)
        self.assertNotIn(str(self.tmp), at.error[0].value)
        self.assertEqual(len(at.dataframe), 2)

    def test_candidates_match_m9_cooldown(self):
        self.alert("2026-10-19", "2026-10-19 10:00:00")
        self.alert("2026-11-12", "2026-11-12 10:00:00", ticker=TICKERS[10])
        saved, io.ROOT = io.ROOT, self.tmp
        try:
            expected = m9.cooldown_at(self.SIGNAL)
        finally:
            io.ROOT = saved
        self.assertEqual(expected, {self.top, TICKERS[10]})
        self.assertFalse(expected & set(self.candidates()["종목코드"]))

    def test_unreadable_alert_holds_candidates(self):
        self.garbage("alerts/2026-11-11.parquet")
        at = self.open(APP / "pages" / "1_weekly_signals.py")
        self.assertTrue(at.error)
        self.assertIn("M9 쿨다운을 계산하지 못해", at.warning[0].value)
        for error in at.error:                                             # 로컬 경로를 화면에 쓰지 않는다
            self.assertNotIn(str(self.tmp), error.value)
        self.assertEqual(len(at.dataframe), 2)
        self.assertIn(io.DISCLAIMER, self.captions(at))

    def test_corrupt_files_keep_page_and_disclaimer(self):
        cases = [("signals/2026-11-13.parquet", APP / "pages" / "1_weekly_signals.py"),
                 ("evidence/2026-11-13.jsonl", APP / "pages" / "3_evidence.py"),
                 ("forward_log.csv", APP / "pages" / "5_forward_test.py")]
        for relative, page in cases:
            with self.subTest(relative=relative):
                original = (self.tmp / relative).read_bytes()
                (self.tmp / relative).write_bytes(b'\xff{"partial": ')
                at = self.open(page)
                self.assertTrue(at.error)
                self.assertIn(io.DISCLAIMER, self.captions(at))
                (self.tmp / relative).write_bytes(original)

    def test_numeric_source_url_shows_error(self):
        path = self.tmp / "evidence" / f"{self.SIGNAL}.jsonl"
        record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        record["sources"][0]["url"] = 123
        path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
        at = self.open(APP / "pages" / "3_evidence.py")
        self.assertIn("링크 형식", at.error[0].value)
        self.assertIn(io.DISCLAIMER, self.captions(at))

    def test_cutoff_is_strict(self):
        for when, excluded in [("15:29:59", True), ("15:30:00", False), ("16:00:00", False)]:
            with self.subTest(when=when):
                self.alert(self.SIGNAL, f"{self.SIGNAL} {when}")
                self.assertEqual(self.top not in set(self.candidates()["종목코드"]), excluded)

    def test_no_calendar_shows_no_candidates(self):
        (self.tmp / "data" / "processed" / "index.parquet").unlink()
        at = self.open(APP / "pages" / "1_weekly_signals.py")
        self.assertIn("거래일 자료", at.warning[0].value)
        self.assertEqual(len(at.dataframe), 2)                       # 경보 표와 포트폴리오 표만


class StubRootTest(RootTest):
    def test_stub_root_is_refused(self):
        for root in (self.tmp / "_stub", self.tmp / "_stub" / "inner"):
            with self.subTest(root=root.name):
                write_sample(root)
                os.environ["DASHBOARD_DATA_ROOT"] = str(root)
                at = self.open(APP / "Home.py")
                self.assertIn("스텁", at.error[0].value)
                self.assertNotIn("최신 신호일", self.captions(at))
                self.assertIn(io.DISCLAIMER, self.captions(at))

    def test_normal_root_is_allowed(self):
        write_sample(self.tmp / "normal")
        os.environ["DASHBOARD_DATA_ROOT"] = str(self.tmp / "normal")
        at = self.open(APP / "Home.py")
        self.assertFalse(at.error)
        self.assertIn(f"최신 신호일: {SIGNAL_DATES[-1]}", self.captions(at))


class SampleOutputTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_refuses_repo_root(self):
        before = (REPO_DIR / "forward_log.csv").read_bytes()
        with self.assertRaises(ValueError):
            write_sample(REPO_DIR)
        self.assertEqual((REPO_DIR / "forward_log.csv").read_bytes(), before)

    def test_refuses_folder_with_existing_outputs_and_keeps_them(self):
        (self.tmp / "signals").mkdir()
        signal = self.tmp / "signals" / f"{SIGNAL_DATES[-1]}.parquet"
        log = self.tmp / "forward_log.csv"
        signal.write_bytes(b"real signal")
        log.write_bytes(b"real log")
        self.assertEqual(sample_main(["--out", str(self.tmp)]), 1)
        self.assertEqual(signal.read_bytes(), b"real signal")
        self.assertEqual(log.read_bytes(), b"real log")
        self.assertFalse((self.tmp / "data").exists())

    def test_rewrites_own_sample_folder(self):
        out = self.tmp / "sample"
        write_sample(out)
        write_sample(out)
        self.assertTrue((out / "forward_log.csv").exists())


class EntryCandidatesTest(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "ticker": ["A00001", "A00002", "A00003"], "rank": [3, 1, 2], "crash_flag": [0, 1, 0],
        })

    def test_excludes_flag_and_cooldown(self):
        self.assertEqual(list(ui.entry_candidates(self.frame(), set())["ticker"]), ["A00003", "A00001"])
        self.assertEqual(list(ui.entry_candidates(self.frame(), {"A00003"})["ticker"]), ["A00001"])

    def test_tied_rank_sorted_by_ticker(self):
        signals = pd.DataFrame({
            "ticker": [f"A{i:05d}" for i in range(25, 0, -1)], "rank": [1] * 25, "crash_flag": [0] * 25,
        })
        expected = [f"A{i:05d}" for i in range(1, ui.CANDIDATE_COUNT + 1)]
        self.assertEqual(list(ui.entry_candidates(signals, set())["ticker"]), expected)


class StaticRulesTest(unittest.TestCase):
    """6.11절 금지 사항과 R-12."""

    FILES = sorted(APP.rglob("*.py"))

    def test_no_network_libraries(self):
        banned = {"requests", "urllib", "urllib3", "httpx", "aiohttp", "socket", "http"}
        for path in self.FILES:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    self.assertNotIn(name.split(".")[0], banned, f"{path.name}: {name}")

    def test_no_forbidden_words_or_stub(self):
        for path in self.FILES:
            text = path.read_text(encoding="utf-8")
            for word in ("매수", "매도", "추천", "_stub"):
                self.assertNotIn(word, text, f"{path.name}: {word}")


class IoHelpersTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self._root = io.ROOT
        io.ROOT = self.tmp

    def tearDown(self):
        io.ROOT = self._root
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_list_dates_skips_wf_files(self):
        self.assertEqual(io.list_dates("signals"), [])
        io.write_table("signals", sample("signals"), date="2026-11-06")
        io.write_table("signals", sample("signals"), run_id="20261106_D_x")
        self.assertEqual(io.list_dates("signals"), ["2026-11-06"])

    def test_file_mtime(self):
        self.assertIsNone(io.file_mtime("signals", "2026-11-06"))
        io.write_table("signals", sample("signals"), date="2026-11-06")
        self.assertIsNotNone(io.file_mtime("signals", "2026-11-06"))

    def test_list_final_reports_ignores_gitkeep(self):
        final = self.tmp / "reports" / "final"
        self.assertEqual(io.list_final_reports(), [])
        final.mkdir(parents=True)
        (final / ".gitkeep").write_text("")
        self.assertEqual(io.list_final_reports(), [])
        (final / "kpi.csv").write_text("a")
        self.assertEqual(io.list_final_reports(), ["kpi.csv"])


if __name__ == "__main__":
    unittest.main()
