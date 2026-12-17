"""M6 뉴스 근거 입력과 선정 (명세 6.7절, PM-11). PM 소유.

입력은 PM이 빅카인즈 엑셀을 (기사, 종목) 표로 바꿔 둔 **뉴스 런**이다. 공시 원본처럼 `data/raw/{날짜}/{run_id}_PM_news_m6/`에
두고, D 실행 PC에도 같은 경로로 옮긴다. 기사 제목은 재단 이용 조건 때문에 공개 저장소에 넣지 않는다(data/raw는 Git 제외).

    manifest.json     {"run_id", "downloaded_at": KST ISO(마지막 엑셀을 받은 시각), "source": "bigkinds", ...}
    links.parquet     news_id, date, ticker, title, press, url, category, bk_excluded, kw_as_source
    coverage.parquet  ticker, start, end   (그 런이 이 종목의 기사를 빠짐없이 받은 달력일 구간)

규칙
- 시점: 빅카인즈 엑셀은 날짜만 준다. 이용 가능 시각은 기사 날짜 23:59:59 KST다(DEC-09). 그래서 신호일 t의 기사는
  t 15:30 KST 컷오프를 넘어 빠지고, 창 안의 주말·휴장일 기사는 들어간다. 창은 달력일 [t−19 거래일, t)이다.
- 런: 다운로드가 t 15:30 KST 전에 끝난 런을 쓴다. PM이 승인한 12/11 뉴스 증분은 해당 신호일의 근거에 추가한다.
- 수집 범위: 쓸 수 있는 런들의 coverage가 창의 모든 달력일을 덮어야 그 종목의 뉴스를 "수집됨"으로 본다. 아니면
  "미수집"이다. 기사 0건과 미수집을 구분하고, 미수집이어도 M6를 멈추지 않는다(뉴스는 보조 근거).
- 기사 풀: 빅카인즈 분석 제외 기사(`bk_excluded`), 통합 분류1이 스포츠인 기사(PM-09 v4 규칙), 리포트 출처로만 붙은
  연결(`kw_as_source`), 제목에 투자 의견 표현이 있는 기사(R-12: 매수·매도·추천·가격/주가 전망·목표가·투자의견·리포트)는
  뺀다. 회사 소식이 아닌 시황·종목 추천 기사도 뺀다: 제목에 주가·특징주·급등락·상하한가·관련주·수혜주·테마주·주목 같은
  시세 표현이나 증권 방송 꼭지(투자본부·고래·공략법·종목은?·A vs B·베스트&워스트·오늘 이 종목·오늘의 IR)가 있거나,
  증권사 이름 뒤 따옴표로 시작하는 애널리스트 코멘트이거나, 같은 기사가 수집 종목 3개 이상에 붙은 나열형 기사(11/27
  리허설 표본에서 확인).
- 선정: 종목마다 정규화한 제목이 같은 기사는 최신 하나만 남기고, 날짜 내림차순(같은 날은 news_id 오름차순)으로 최대
  `NEWS_LIMIT`건을 고른다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.common import io

KST = "Asia/Seoul"
NEWS_LIMIT = 2
DATE_ONLY_AVAILABLE = pd.Timedelta(hours=23, minutes=59, seconds=59)   # DEC-09 (1)
RUN_GLOB = "*/*_PM_news_m6*/manifest.json"
LINK_COLUMNS = ["news_id", "date", "ticker", "title", "press", "url", "category", "bk_excluded", "kw_as_source"]
COVERAGE_COLUMNS = ["ticker", "start", "end"]
COLLECTED, NOT_COLLECTED = "collected", "not_collected"
LIST_TICKERS = 3                                  # 수집 종목 이 수 이상에 붙은 기사는 나열형으로 본다
_APPROVED_LATE_RUNS = {
    "2026-12-11": ("20261211_PM_news_m6_increment1210",),
}
_OPINION = re.compile(r"매수|매도|추천|(?:가격|주가)\s*전망|목표\s*주?가|투자\s*의견|리포트")
_BROKERS = ("유안타|메리츠|키움|대신|신한|NH|KB|하나|미래에셋|삼성|한화|DB|교보|하이|IBK|현대차|LS|유진|SK|다올|BNK|iM|"
            "부국|상상인|신영|흥국|케이프|DS|한국투자|한투|이베스트|리딩|한양|IM|코리아에셋|DAOL")
_MARKET = re.compile(
    r"주가|특징주|급등|급락|상한가|하한가|관련주|수혜주|테마주|주목|뜀박질|곤두박질|"
    r"투자본부|고래|공략법|종목은\s*\?|\s[vV][sS]\.?\s|베스트\s*&\s*워스트|오늘\s*이\s*종목|오늘의?\s*IR|"
    r"종목\s*상담|주식\s*민원|초고수|주요\s*공시\s*\]|"
    r"(?:證|증권)\s*[\"“'‘]|"                                  # 증권사 이름 뒤 따옴표 코멘트 (유안타證 “…”)
    r"[\"”’']\s*[-–]\s*\S{1,8}\s*$|"                          # 따옴표 코멘트 끝의 '-출처' ("…반등"-유안타)
    rf"[-–]\s*(?:{_BROKERS})\S{{0,4}}\s*$"                    # 제목 끝 증권사 출처 (…성장 기대-메리츠)
)


@dataclass
class TickerNews:
    """한 종목의 뉴스 근거: 상태와 고른 기사(최대 NEWS_LIMIT행, 열 LINK_COLUMNS + available_at)."""

    status: str
    articles: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=[*LINK_COLUMNS, "available_at"]))


@dataclass
class NewsRuns:
    links: pd.DataFrame
    coverage: pd.DataFrame
    run_ids: list[str]


def load_runs(download_cutoff: pd.Timestamp, root: Path | None = None, *,
              approved_late_runs: tuple[str, ...] = ()) -> NewsRuns:
    """다운로드 마감 전 런과 해당 신호일에 별도 승인된 런을 합친다."""
    raw = (root or io.ROOT) / "data" / "raw"
    links, coverage, run_ids = [], [], []
    for manifest_path in sorted(raw.glob(RUN_GLOB)):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        downloaded = pd.Timestamp(manifest["downloaded_at"])
        if downloaded.tzinfo is None:
            raise ValueError(f"{manifest_path}: downloaded_at에 시간대가 없다")
        run_id = str(manifest["run_id"])
        if downloaded >= download_cutoff and run_id not in approved_late_runs:
            continue
        folder = manifest_path.parent
        links.append(pd.read_parquet(folder / "links.parquet", columns=LINK_COLUMNS))
        coverage.append(pd.read_parquet(folder / "coverage.parquet", columns=COVERAGE_COLUMNS))
        run_ids.append(run_id)
    if not links:
        return NewsRuns(pd.DataFrame(columns=LINK_COLUMNS), pd.DataFrame(columns=COVERAGE_COLUMNS), [])
    frame = pd.concat(links, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["ticker"] = frame["ticker"].astype(str)
    # 같은 (기사, 종목)이 두 런에 있으면 한 번만 쓴다
    frame = frame.drop_duplicates(["news_id", "ticker"], keep="first")
    spans = pd.concat(coverage, ignore_index=True)
    spans["ticker"] = spans["ticker"].astype(str)
    spans["start"] = pd.to_datetime(spans["start"]).dt.normalize()
    spans["end"] = pd.to_datetime(spans["end"]).dt.normalize()
    return NewsRuns(frame, spans, run_ids)


def covered(spans: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """한 종목의 구간들(start, end 열)의 합집합이 달력일 [start, end]를 빠짐없이 덮는가."""
    if end < start:
        return True
    reach = start - pd.Timedelta(days=1)
    for row in spans.sort_values("start").itertuples(index=False):
        if row.start > reach + pd.Timedelta(days=1):
            break
        reach = max(reach, row.end)
        if reach >= end:
            return True
    return reach >= end


def is_opinion(title: str) -> bool:
    """투자 의견(R-12)이나 시황·종목 추천 기사 제목인가."""
    return bool(_OPINION.search(title or "") or _MARKET.search(title or ""))


def _normalized_title(title: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣]", "", title or "").lower()


def select(links: pd.DataFrame, limit: int = NEWS_LIMIT) -> pd.DataFrame:
    """한 종목의 창 안 기사에서 근거 기사를 고른다 (분석 대상·의견·시황·나열형 제외·제목 중복 제거·최신순).

    links에 `n_tickers`(그 기사가 붙은 수집 종목 수) 열이 있으면 LIST_TICKERS 이상인 기사를 뺀다.
    """
    excluded = links["bk_excluded"].fillna("").astype(str).str.strip() != ""
    sport = links["category"].fillna("").astype(str).str.startswith("스포츠")
    source_only = links["kw_as_source"].fillna(False).astype(bool)
    opinion = links["title"].map(is_opinion)
    listing = links["n_tickers"].ge(LIST_TICKERS) if "n_tickers" in links else False
    pool = links.loc[~(excluded | sport | source_only | opinion | listing)]
    pool = pool.sort_values(["date", "news_id"], ascending=[False, True], kind="stable")
    pool = pool.loc[~pool["title"].map(_normalized_title).duplicated(keep="first")]
    return pool.head(limit)


def signal_day_news(day: pd.Timestamp, window_start: pd.Timestamp, cutoff: pd.Timestamp, tickers,
                    download_cutoff: pd.Timestamp | None = None, root: Path | None = None) -> dict[str, TickerNews]:
    """신호일 t의 종목별 뉴스 근거.

    day: 신호일 t(자정). window_start: t−19 거래일. cutoff: t 15:30 KST.
    download_cutoff: 리허설에서 다운로드 마감을 따로 설정할 때 사용한다. 승인된 증분은 해당 신호일에 추가한다.
    """
    approved_late_runs = _APPROVED_LATE_RUNS.get(day.date().isoformat(), ())
    runs = load_runs(cutoff if download_cutoff is None else download_cutoff, root,
                     approved_late_runs=approved_late_runs)
    window_end = day - pd.Timedelta(days=1)          # 날짜만 아는 자료라 t일 기사는 컷오프를 넘는다
    links = runs.links
    if not links.empty:
        available = links["date"].dt.tz_localize(KST) + DATE_ONLY_AVAILABLE
        n_tickers = links.groupby("news_id")["ticker"].transform("nunique")
        links = links.assign(available_at=available, n_tickers=n_tickers)
        links = links.loc[links["date"].ge(window_start) & links["available_at"].lt(cutoff)]
    by_ticker = {t: g for t, g in links.groupby("ticker")} if not links.empty else {}
    spans_by = {t: g for t, g in runs.coverage.groupby("ticker")} if not runs.coverage.empty else {}
    out = {}
    for ticker in tickers:
        spans = spans_by.get(ticker)
        if spans is None or not covered(spans, window_start, window_end):
            out[ticker] = TickerNews(NOT_COLLECTED)
            continue
        group = by_ticker.get(ticker)
        if group is None:
            out[ticker] = TickerNews(COLLECTED)
            continue
        out[ticker] = TickerNews(COLLECTED, select(group).reset_index(drop=True))
    return out
