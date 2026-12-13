"""M6 뉴스 근거의 런 시점·수집 범위·창·선정 규칙과 M6 출력 (6.7절, PM-11). 제목은 모두 가짜다.

신호일 T(2026-02-20, 금)의 컷오프는 T 15:30 KST다. 합성 달력(2/13 휴장)에서 T−19 거래일은 1/23(금)이다.
"""
import json

import pandas as pd
import pytest

from src.common import io
from src.events import alerts as m9
from src.pipeline.run_weekly import StepContext
from src.rag import evidence
from src.rag import news
from tests.conftest import item
from tests.rag.test_evidence import (  # noqa: F401  (inputs는 fixture)
    AFTER_CUTOFF, ARCHIVE_READY, DAY, DAYS, T, archive_filings, inputs, ticker,
)

CUTOFF = pd.Timestamp(f"{T} 15:30", tz=m9.KST)
WINDOW_START = DAYS[DAYS.get_loc(DAY) - 19]


def link(n, day, title, tick=None, *, press="가짜일보", category="경제>산업_기업", excluded="", source_only=False,
         url=None):
    return {"news_id": f"bigkinds:{n:08d}", "date": pd.Timestamp(day), "ticker": tick or ticker(1), "title": title,
            "press": press, "url": url, "category": category, "bk_excluded": excluded, "kw_as_source": source_only}


def write_run(root, run_id, downloaded_at, links, coverage):
    """data/raw/{날짜}/{run_id}_PM_news_m6/에 뉴스 런을 쓴다."""
    folder = root / "data" / "raw" / downloaded_at[:10] / f"{run_id}_PM_news_m6"
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(links, columns=news.LINK_COLUMNS)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame.to_parquet(folder / "links.parquet", index=False)
    spans = pd.DataFrame(coverage, columns=news.COVERAGE_COLUMNS)
    for col in ("start", "end"):
        spans[col] = pd.to_datetime(spans[col]).dt.date
    spans.to_parquet(folder / "coverage.parquet", index=False)
    (folder / "manifest.json").write_text(json.dumps({"run_id": run_id, "downloaded_at": downloaded_at,
                                                      "source": "bigkinds"}), encoding="utf-8")
    return folder


def full_coverage(tick=None):
    return [(tick or ticker(1), "2026-01-01", "2026-02-28")]


# ---------------------------------------------------------------------------
# 순수 규칙
# ---------------------------------------------------------------------------

def test_window_start_is_nineteen_trading_days_back():
    assert WINDOW_START == pd.Timestamp("2026-01-23")


@pytest.mark.parametrize("spans, expected", [
    ([("2026-01-01", "2026-02-28")], True),
    ([("2026-01-23", "2026-02-19")], True),                         # 창과 정확히 같다
    ([("2026-01-24", "2026-02-19")], False),                        # 첫날이 빠진다
    ([("2026-01-23", "2026-02-18")], False),                        # 마지막 날(t 전날)이 빠진다
    ([("2026-01-01", "2026-01-31"), ("2026-02-01", "2026-02-28")], True),   # 이어 붙인 두 런
    ([("2026-01-01", "2026-01-31"), ("2026-02-02", "2026-02-28")], False),  # 2/1 하루 빈칸
    ([("2026-02-01", "2026-02-28"), ("2026-01-01", "2026-02-10")], True),   # 순서 무관, 겹침
    ([], False),
])
def test_coverage_union_must_cover_every_calendar_day(spans, expected):
    frame = pd.DataFrame([(ticker(1), pd.Timestamp(s), pd.Timestamp(e)) for s, e in spans],
                         columns=news.COVERAGE_COLUMNS)
    assert news.covered(frame, WINDOW_START, DAY - pd.Timedelta(days=1)) is expected


def test_select_filters_pool_dedupes_titles_and_keeps_latest_two():
    rows = pd.DataFrame([
        link(1, "2026-02-19", "분석 제외 기사", excluded="중복"),
        link(2, "2026-02-19", "구단 경기 기사", category="스포츠>야구"),
        link(3, "2026-02-19", "다른 회사 리포트 - 가짜증권", source_only=True),
        link(4, "2026-02-19", "가짜전자 목표가 상향"),
        link(5, "2026-02-19", "가짜전자 매수 추천"),
        link(6, "2026-02-18", "가짜전자, 신규 공장 착공"),
        link(7, "2026-02-17", "가짜전자 신규 공장 착공!"),       # 정규화하면 6과 같은 제목 → 최신(6)만
        link(9, "2026-02-16", "가짜전자 해외 법인 설립"),
        link(8, "2026-02-16", "가짜전자 인사 발표"),
    ])
    rows["date"] = pd.to_datetime(rows["date"])
    picked = news.select(rows)
    assert picked["news_id"].tolist() == ["bigkinds:00000006", "bigkinds:00000008"]   # 같은 날은 news_id 순
    assert len(news.select(rows, limit=10)) == 3


def test_load_runs_uses_only_downloads_strictly_before_cutoff(tmp_path):
    write_run(tmp_path, "early", "2026-02-20T15:29:59+09:00", [link(1, "2026-02-19", "이른 런")], full_coverage())
    write_run(tmp_path, "exact", "2026-02-20T15:30:00+09:00", [link(2, "2026-02-19", "정각 런")], full_coverage())
    runs = news.load_runs(CUTOFF, root=tmp_path)
    assert runs.run_ids == ["early"]
    assert runs.links["title"].tolist() == ["이른 런"]


def test_manifest_without_timezone_is_rejected(tmp_path):
    write_run(tmp_path, "naive", "2026-02-20T08:00:00", [], full_coverage())
    with pytest.raises(ValueError, match="시간대"):
        news.load_runs(CUTOFF, root=tmp_path)


def test_december_11_accepts_only_the_approved_late_news_run(tmp_path):
    start = pd.Timestamp("2026-11-16")
    day = pd.Timestamp("2026-12-11")
    cutoff = pd.Timestamp("2026-12-11T15:30:00+09:00")
    tick = ticker(1)
    write_run(tmp_path, "early", "2026-12-05T20:47:00+09:00",
              [link(1, "2026-12-04", "가짜전자 인사 발표")],
              [(tick, "2026-11-16", "2026-12-04")])
    write_run(tmp_path, "20261211_PM_news_m6_increment1210", "2026-12-11T18:00:00+09:00",
              [link(2, "2026-12-09", "가짜전자 공장 착공"), link(3, day, "신호일 기사")],
              [(tick, "2026-12-05", "2026-12-10")])
    write_run(tmp_path, "unapproved", "2026-12-11T17:00:00+09:00",
              [link(4, "2026-12-10", "승인되지 않은 런 기사")],
              [(tick, "2026-12-05", "2026-12-10")])

    result = news.signal_day_news(day, start, cutoff, [tick], root=tmp_path)[tick]
    assert result.status == news.COLLECTED
    assert result.articles["title"].tolist() == ["가짜전자 공장 착공", "가짜전자 인사 발표"]
    assert result.articles["available_at"].lt(cutoff).all()
    assert news.load_runs(cutoff, root=tmp_path).run_ids == ["early"]
    previous = news.signal_day_news(day - pd.Timedelta(days=1), start, cutoff - pd.Timedelta(days=1),
                                    [tick], root=tmp_path)[tick]
    assert previous.status == news.NOT_COLLECTED


def test_window_boundaries_and_weekend_articles(tmp_path):
    before = WINDOW_START - pd.Timedelta(days=1)
    write_run(tmp_path, "run", ARCHIVE_READY, [
        link(1, before, "창 전날 기사"),
        link(2, WINDOW_START, "창 첫날 기사"),
        link(3, "2026-02-14", "토요일 기사"),
        link(4, "2026-02-19", "전일 기사"),
        link(5, T, "신호일 기사"),                                # 23:59:59 KST라 컷오프를 넘는다
    ], full_coverage())
    out = news.signal_day_news(DAY, WINDOW_START, CUTOFF, [ticker(1)], root=tmp_path)
    assert out[ticker(1)].status == news.COLLECTED
    assert out[ticker(1)].articles["title"].tolist() == ["전일 기사", "토요일 기사"]
    assert out[ticker(1)].articles["available_at"].iloc[0].isoformat() == "2026-02-19T23:59:59+09:00"

    # 두 건 제한을 빼고 보면 창 첫날은 들고 창 전날·신호일은 빠진다
    write_run(tmp_path / "wide", "run", ARCHIVE_READY, [link(1, before, "창 전날 기사"),
                                                       link(2, WINDOW_START, "창 첫날 기사"),
                                                       link(5, T, "신호일 기사")], full_coverage())
    wide = news.signal_day_news(DAY, WINDOW_START, CUTOFF, [ticker(1)], root=tmp_path / "wide")
    assert wide[ticker(1)].articles["title"].tolist() == ["창 첫날 기사"]


def test_two_runs_cover_window_together_and_dedupe(tmp_path):
    base = [(ticker(1), "2025-10-01", "2026-01-31")]
    increment = [(ticker(1), "2026-02-01", "2026-02-19")]
    write_run(tmp_path, "base", "2026-02-01T10:00:00+09:00", [link(1, "2026-01-30", "기준판 기사")], base)
    write_run(tmp_path, "inc", ARCHIVE_READY, [link(1, "2026-01-30", "기준판 기사"), link(2, "2026-02-10", "증분 기사")],
              increment)
    out = news.signal_day_news(DAY, WINDOW_START, CUTOFF, [ticker(1)], root=tmp_path)
    assert out[ticker(1)].articles["title"].tolist() == ["증분 기사", "기준판 기사"]

    # 증분을 컷오프 뒤에 받았으면 2월이 비어 미수집이다 (기록 마감 전이어도)
    late = tmp_path / "late"
    write_run(late, "base", "2026-02-01T10:00:00+09:00", [link(1, "2026-01-30", "기준판 기사")], base)
    write_run(late, "inc", AFTER_CUTOFF, [link(2, "2026-02-10", "증분 기사")], increment)
    assert news.signal_day_news(DAY, WINDOW_START, CUTOFF, [ticker(1)], root=late)[ticker(1)].status == \
        news.NOT_COLLECTED
    # 리허설은 다운로드 마감을 명시해서만 바꾼다
    rehearsal = news.signal_day_news(DAY, WINDOW_START, CUTOFF, [ticker(1)], root=late,
                                     download_cutoff=pd.Timestamp("2026-03-01T00:00:00+09:00"))
    assert rehearsal[ticker(1)].articles["title"].tolist() == ["증분 기사", "기준판 기사"]


def test_uncovered_ticker_is_not_collected_and_covered_without_articles_is_empty(tmp_path):
    write_run(tmp_path, "run", ARCHIVE_READY, [], full_coverage(ticker(1)))
    out = news.signal_day_news(DAY, WINDOW_START, CUTOFF, [ticker(1), ticker(2)], root=tmp_path)
    assert out[ticker(1)].status == news.COLLECTED and out[ticker(1)].articles.empty
    assert out[ticker(2)].status == news.NOT_COLLECTED


# ---------------------------------------------------------------------------
# M6 출력
# ---------------------------------------------------------------------------

def test_m6_appends_news_sources_after_disclosures(inputs, client_factory):
    tables, _ = inputs
    tables["tickers"] = pd.DataFrame({
        "ticker": [ticker(1), ticker(2), ticker(3)], "listing_date": pd.to_datetime(["2020-01-01"] * 3),
        "delisting_date": pd.to_datetime([None] * 3),
    })
    tables["signals"] = pd.DataFrame({"ticker": [ticker(1), ticker(2), ticker(3)], "rank": [1, 2, 3],
                                      "crash_flag": [1, 0, 0]})
    archive_filings(client_factory, [item(1, day="20260219", stock_code=ticker(1), report_nm="자기주식취득결정")])
    write_run(io.ROOT, "run", ARCHIVE_READY, [
        link(1, "2026-02-19", "가짜전자, 신규 공장 착공", url="https://example.com/a"),
        link(2, "2026-02-14", "가짜전자 해외 법인 설립", press=""),
        link(3, "2026-02-13", "가짜전자 인사 발표"),
    ], [*full_coverage(ticker(1)), *full_coverage(ticker(2))])

    evidence.m6_step(StepContext(T))

    by = {r["ticker"]: r for r in io.read_evidence(T)}
    first = by[ticker(1)]
    assert first["summary"].splitlines() == [
        "최근 20거래일 공시: 주요사항보고 자기주식취득결정 (2026-02-19) [1]",
        "최근 20거래일 뉴스: 가짜전자, 신규 공장 착공 (가짜일보, 2026-02-19) [2]",
        "최근 20거래일 뉴스: 가짜전자 해외 법인 설립 (2026-02-14) [3]",
    ]
    assert [(s["n"], s["type"]) for s in first["sources"]] == [(1, "disclosure"), (2, "news"), (3, "news")]
    assert first["sources"][1] == {"n": 2, "type": "news", "id": "bigkinds:00000001",
                                   "title": "가짜전자, 신규 공장 착공", "url": "https://example.com/a",
                                   "timestamp": "2026-02-19T23:59:59+09:00"}
    assert first["sources"][2]["url"] is None
    assert by[ticker(2)]["summary"].splitlines() == ["최근 20거래일 공시: 조회된 근거가 없습니다.",
                                                     "최근 20거래일 뉴스: 조회된 기사가 없습니다."]
    assert by[ticker(3)]["summary"].splitlines()[-1] == "최근 20거래일 뉴스: 수집되지 않은 기간입니다."


def test_m6_ignores_news_run_downloaded_after_cutoff(inputs, client_factory):
    archive_filings(client_factory)
    write_run(io.ROOT, "late", AFTER_CUTOFF, [link(1, "2026-02-19", "컷오프 뒤에 받은 기사")], full_coverage())

    evidence.m6_step(StepContext(T))

    record, = io.read_evidence(T)
    assert record["sources"] == []
    assert record["summary"].splitlines()[-1] == "최근 20거래일 뉴스: 수집되지 않은 기간입니다."


@pytest.mark.parametrize("title, expected", [
    ("가짜전자, 신규 공장 착공", False),
    ("가짜전자 3분기 영업익 30% 증가", False),
    ("가짜전자 목표가 상향", True),
    ("가짜전자, 수주 잭팟 한달 새 주가 43% 뜀박질", True),
    ("[특징주] 가짜전자 강세", True),
    ("가짜전자 상한가 직행", True),
    ("[여의도 투자본부 2부] 가짜전자 vs 가짜화학, 공략법은?", True),
    ("[고래사냥] 가짜전자! 내일장 고래 종목은?!", True),
    ("가짜증권 \"가짜전자, 국내 유일 수혜주\"", True),
    ("[오늘의 IR] 가짜전자 가짜화학 등", True),
    ("가짜전자 AI 반도체 수혜 본격화", False),            # '수혜'만으로는 빼지 않는다 (요약 검사가 금지 표현을 따로 본다)
    ("\"가짜전자, 사상 최대 수주 4분기 실적 반등\"-유안타", True),
    ("가짜전자, 수주잔고 3000억 눈앞 성장 기대-메리츠", True),
    ("유안타證 “가짜전자, 투자 부담 정점 통과”", True),
    ("[종목상담 주식민원처리반] 가짜전자", True),
    ("초고수, 가짜전자 샀다 [주식 초고수는 지금]", True),
    ("[오늘 IR 일정] 가짜전자 가짜화학 등", True),
    ("[전일 주요공시] 가짜전자ㆍ가짜화학 등", True),
    ("가짜전자, 가짜증권과 업무협약 체결", False),
    ("가짜전자-가짜화학 합병 결정", False),
])
def test_opinion_and_market_titles(title, expected):
    assert news.is_opinion(title) is expected


def test_listing_articles_attached_to_three_or_more_tickers_are_skipped(tmp_path):
    write_run(tmp_path, "run", ARCHIVE_READY, [
        link(1, "2026-02-19", "코스피200 정기변경 가짜전자 가짜화학 가짜건설 편입", ticker(1)),
        link(1, "2026-02-19", "코스피200 정기변경 가짜전자 가짜화학 가짜건설 편입", ticker(2)),
        link(1, "2026-02-19", "코스피200 정기변경 가짜전자 가짜화학 가짜건설 편입", ticker(3)),
        link(2, "2026-02-18", "가짜전자 가짜화학 기술 협력", ticker(1)),
        link(2, "2026-02-18", "가짜전자 가짜화학 기술 협력", ticker(2)),
        link(3, "2026-02-17", "가짜전자 인사 발표", ticker(1)),
    ], full_coverage(ticker(1)))
    out = news.signal_day_news(DAY, WINDOW_START, CUTOFF, [ticker(1)], root=tmp_path)
    assert out[ticker(1)].articles["title"].tolist() == ["가짜전자 가짜화학 기술 협력", "가짜전자 인사 발표"]
