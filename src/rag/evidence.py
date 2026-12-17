"""M6 템플릿 근거 요약 (명세 6.7절)."""
from __future__ import annotations

import re

import pandas as pd

from src.common import io
from src.data.calendar import signal_dates
from src.data.disclosures import DATE_ONLY_AVAILABLE_TIME, build_disclosures
from src.events import alerts as m9
from src.rag import news as m6_news

_CLOSE = pd.Timedelta(hours=15, minutes=30)
_INPUTS = {"signals", "index", "tickers", "alerts"}
_DART_URL = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo="
_DISCLOSURE_TYPES = {"B": "주요사항보고", "I": "거래소공시"}
_NO_EVIDENCE = "최근 20거래일 공시: 조회된 근거가 없습니다."
_NO_NEWS = "최근 20거래일 뉴스: 조회된 기사가 없습니다."
_NEWS_NOT_COLLECTED = "최근 20거래일 뉴스: 수집되지 않은 기간입니다."
_RESTRICTED_WORDS = re.compile(r"매수|매도|추천|(?:가격|주가)\s*전망|목표\s*주가")


def m6_step(ctx) -> None:
    """신호일의 공시 근거를 6단계 출력으로 저장한다.

    직전 신호일은 공용 거래일 달력에서 t 이전 주의 마지막 거래일이다.
    M9 경보는 [직전 신호일 15:30, t 15:30) KST에 이용 가능해지고 기록 마감 전에 생성된 것을 쓴다.
    진입 후보 20개는 급락·쿨다운을 먼저 제외한 순위순으로 정한다(동률은 종목코드순).
    중복 종목은 crash > alert > rank 순으로 한 줄만 남긴다.
    공시는 t−19~t 거래일 접수분 중 t 15:30 전에 이용 가능한 최근 세 건을 인용한다.
    공시 버전(제목·종목코드)과 B·I 수집 완료 여부는 t 15:30 KST 신호 컷오프 전에 끝난 수집과 그 전에 받은 관측으로
    고정한다(6.7절 't 15:30 이후 정보 0건', C #71 리뷰). 컷오프 뒤에 바뀐 제목이나 종목 연결은 기록 마감 전에 받았어도
    근거에 넣지 않는다. `ev_*`(`signal_day_disclosures`)와 같은 규칙이라 근거와 피처는 같은 공시 버전을 쓴다.
    그래서 신호일 t 08:00~15:30 KST에 t−1까지의 B·I 수집이 끝나 있어야 하고, 아니면 `AlertsNotCollected`로 멈춘다.
    경보 대상은 DEC-32대로 기록 마감 전에 생성된 경보 파일을 쓴다(경보 파일은 d 다음 날 08:00 이후에 생긴다).
    뉴스는 `src.rag.news` 규칙으로 달력일 [t−19 거래일, t)의 기사 중 최대 두 건을 공시 뒤 번호로 붙인다. 다운로드가
    t 15:30 KST 전에 끝난 뉴스 런과 해당 신호일에 승인된 뉴스 증분을 쓴다. 창을 덮는 런이 없으면
    멈추지 않고 '수집되지 않은 기간'으로 적는다.
    LLM 요약은 `src.rag.summarize`가 따로 한다.
    """
    date = ctx.date
    stubbed = _INPUTS & ctx.stub_tables
    if stubbed:
        io.write_evidence(date, [], stub=True)
        ctx.stub_tables.add("evidence")
        ctx.log.warning("6단계 PM: 입력 표가 스텁이라(%s) 0행 evidence를 스텁으로 쓴다", ", ".join(sorted(stubbed)))
        return

    day = pd.Timestamp(date)
    trading_days = m9.load_trading_days()
    position = trading_days.get_indexer([day])[0]
    if position < 0:
        raise ValueError(f"{date}: 거래일 달력에 신호일이 없다")
    weekly = signal_dates(trading_days[:position + 1])
    if len(weekly) < 2:
        raise ValueError(f"{date}: 거래일 달력에 직전 신호일이 없다")
    previous = weekly[-2]
    cutoff = day.tz_localize(m9.KST) + _CLOSE
    next_day = trading_days[m9._next_day_index(trading_days, day)]
    record_deadline = next_day.tz_localize(m9.KST) + m9.RECORD_DEADLINE
    receipt_days = trading_days[max(0, position - 19):position + 1]

    signals = ctx.read_table("signals", date=date)
    cooldown = m9.cooldown_at(date)
    recent_alerts = _recent_alert_tickers(previous, day, cutoff, record_deadline)
    eligible = signals.loc[signals["crash_flag"].eq(0) & ~signals["ticker"].isin(cooldown)]
    ranked = eligible.sort_values(["rank", "ticker"]).head(20)["ticker"]
    targets = dict.fromkeys(ranked, "rank")
    targets.update(dict.fromkeys(recent_alerts, "alert"))
    targets.update(dict.fromkeys(signals.loc[signals["crash_flag"].eq(1), "ticker"], "crash"))

    tickers = ctx.read_table("tickers")
    documents = _disclosures(day, receipt_days, cutoff, tickers)
    selected = documents[documents["ticker"].isin(targets)]
    ordered = selected.sort_values(["available_at", "rcept_no"], ascending=False)
    by_ticker = {ticker: group.head(3) for ticker, group in ordered.groupby("ticker")}
    news = m6_news.signal_day_news(day, receipt_days[0], cutoff, sorted(targets))
    records = [
        _evidence_record(date, ticker, signal_type, by_ticker.get(ticker), news[ticker])
        for ticker, signal_type in sorted(targets.items())
    ]
    io.write_evidence(date, records)
    statuses = [item.status for item in news.values()]
    ctx.log.info("6단계 PM: 뉴스 수집됨 %d·미수집 %d종목, 뉴스 출처 %d건",
                 statuses.count(m6_news.COLLECTED), statuses.count(m6_news.NOT_COLLECTED),
                 sum(len(item.articles) for item in news.values()))


def _recent_alert_tickers(previous: pd.Timestamp, day: pd.Timestamp, cutoff: pd.Timestamp,
                          record_deadline: pd.Timestamp) -> set[str]:
    dates = pd.date_range(previous, day, freq="D").strftime("%Y-%m-%d").tolist()
    # M9의 일자별 읽기 계약을 재사용한다. 미수집을 경보 0건으로 처리하지 않는다.
    alerts = m9._read_dates(dates)
    start = previous.tz_localize(m9.KST) + _CLOSE
    in_window = alerts["available_at"].ge(start) & alerts["available_at"].lt(cutoff)
    before_deadline = alerts["generated_at"].lt(record_deadline)
    return set(alerts.loc[in_window & before_deadline, "ticker"])


def signal_day_disclosures(date: str, tickers: pd.DataFrame) -> pd.DataFrame:
    """신호일 t의 공시: t−19~t 거래일 접수분 중 t 15:30 KST 전에 이용 가능한 것 (종목 연결 포함).

    PM `ev_*`의 forward 계산(DEC-36)이 쓴다. 피처는 신호 시점에 알 수 있던 것만 써야 하므로, M6 근거와 같이
    B·I 수집 완료 여부와 공시 버전(제목·종목코드)을 t 15:30 KST 전에 끝난 수집과 그 전에 받은 관측으로만 정한다.
    컷오프 뒤에 바뀐 제목이나 종목 연결은 기록 마감 전에 받았어도 쓰지 않는다. 컷오프 전에 끝난 수집이 없어 신호 시점의
    버전을 확인할 수 없으면 0으로 채우지 않고 `AlertsNotCollected`를 낸다.
    """
    day = pd.Timestamp(date)
    trading_days = m9.load_trading_days()
    position = trading_days.get_indexer([day])[0]
    if position < 0:
        raise ValueError(f"{date}: 거래일 달력에 신호일이 없다")
    cutoff = day.tz_localize(m9.KST) + _CLOSE
    receipt_days = trading_days[max(0, position - 19):position + 1]
    return _disclosures(day, receipt_days, cutoff, tickers)


def _disclosures(day: pd.Timestamp, receipt_days: pd.DatetimeIndex, cutoff: pd.Timestamp,
                 tickers: pd.DataFrame) -> pd.DataFrame:
    """`cutoff`(t 15:30 KST) 전에 이용 가능한 공시. 수집 완료와 버전도 `cutoff` 전 수집·관측으로만 정한다.

    M6 근거와 `ev_*`(`signal_day_disclosures`)가 같이 쓴다. 기록 마감 전이라도 컷오프 뒤의 수집·관측은 쓰지 않는다.
    """
    raw = io.ROOT / "data" / "raw"
    runs = sorted(path.parent for path in raw.glob("*/*_PM_disclosures_*/opendart_list/manifest.json"))
    built = build_disclosures(runs, today=day.date(), tickers=tickers)
    windows = _windows_completed_before(built.windows, cutoff)
    # DEC-09의 날짜 전용 원본에서 t일 공시는 이용 가능 시각을 만족할 수 없다.
    required = receipt_days[receipt_days < day].strftime("%Y-%m-%d").tolist()
    m9._require_windows_complete(windows, required)
    if built.observations.empty:
        return built.df.iloc[:0]

    observations = built.observations
    window_key = ["run_id", "window_id"]
    completed = pd.MultiIndex.from_frame(windows[window_key])
    observations = observations[pd.MultiIndex.from_frame(observations[window_key]).isin(completed)]
    fetched = pd.to_datetime(observations["fetched_at"], format="ISO8601", utc=True)
    observations = observations.assign(fetched_at=fetched).loc[fetched.lt(cutoff)]

    # build_disclosures의 df는 전체 관측 중 최신 버전이다. 컷오프 전 관측에서
    # 제목과 종목코드가 같은 버전을 가리키도록 접수번호별로 다시 선택한다.
    latest = _latest_versions(observations, receipt_days)
    frame = latest.loc[latest["rcept_date"].isin(receipt_days) & latest["available_at"].lt(cutoff)]
    codes = frame[["rcept_no", "stock_code", "fetched_at"]]
    frame = m9.link_tickers(m9.attach_stock_codes(frame.drop(columns="stock_code"), codes), tickers)
    kinds = observations["pblntf_ty"].map(_DISCLOSURE_TYPES).dropna()
    labels = kinds.groupby(observations["rcept_no"]).agg(lambda values: "/".join(sorted(set(values))))
    frame["disclosure_type"] = frame["rcept_no"].map(labels).fillna("공시")
    return frame


def _windows_completed_before(windows: pd.DataFrame, deadline: pd.Timestamp) -> pd.DataFrame:
    if windows.empty:
        return windows
    complete = windows.loc[windows["state"].eq("complete")]
    keep = []
    for window in complete.itertuples(index=False):
        accepted = set(window.accepted_attempts)
        finished = {
            attempt["n"] for attempt in window.attempts
            if attempt["finished_at"] and pd.Timestamp(attempt["finished_at"]) < deadline
        }
        keep.append(bool(accepted) and accepted <= finished)
    return complete.loc[keep]


def _latest_versions(observations: pd.DataFrame, receipt_days: pd.DatetimeIndex) -> pd.DataFrame:
    # 창에 한 번이라도 접수된 번호는 창 밖으로 바뀐 버전까지 비교한다.
    candidates = observations.loc[observations["rcept_dt"].isin(receipt_days.strftime("%Y%m%d")), "rcept_no"]
    rows = observations.loc[observations["rcept_no"].isin(candidates)]
    receipt = pd.to_datetime(rows["rcept_dt"], format="%Y%m%d", errors="coerce")
    number_date = pd.to_datetime(rows["rcept_no"].str[:8], format="%Y%m%d", errors="coerce")
    valid = (
        rows["rcept_no"].str.fullmatch(r"\d{14}") & rows["rcept_dt"].str.fullmatch(r"\d{8}")
        & receipt.notna() & number_date.notna()
    )
    available_day = receipt.where(receipt >= number_date, number_date)
    available = available_day.dt.tz_localize(m9.KST) + pd.Timedelta(DATE_ONLY_AVAILABLE_TIME.isoformat())
    versions = rows.assign(rcept_date=receipt, available_at=available).loc[valid]
    return versions.sort_values(["fetched_at", "run_id", "window_id"], kind="stable").drop_duplicates(
        "rcept_no", keep="last"
    )


def _evidence_record(date: str, ticker: str, signal_type: str, documents: pd.DataFrame | None,
                     news: m6_news.TickerNews | None = None) -> dict:
    lines = []
    sources = []
    if documents is not None:
        for n, row in enumerate(documents.itertuples(index=False), 1):
            title = _RESTRICTED_WORDS.sub("…", " ".join(row.report_nm.split()))
            lines.append(f"최근 20거래일 공시: {row.disclosure_type} {title} ({row.rcept_date:%Y-%m-%d}) [{n}]")
            sources.append({
                "n": n,
                "type": "disclosure",
                "id": row.rcept_no,
                "title": row.report_nm,
                "url": _DART_URL + row.rcept_no,
                "timestamp": row.available_at.tz_convert(m9.KST).isoformat(),
            })
    lines = lines or [_NO_EVIDENCE]
    if news is not None:
        lines += _news_lines(news, sources)
    return {
        "date": date,
        "ticker": ticker,
        "signal_type": signal_type,
        "summary": "\n".join(lines),
        "sources": sources,
        "disclaimer": io.DISCLAIMER,
    }


def _news_lines(news: m6_news.TickerNews, sources: list[dict]) -> list[str]:
    """뉴스 근거 줄을 만들고 출처를 `sources` 뒤에 번호를 이어 붙인다."""
    if news.status == m6_news.NOT_COLLECTED:
        return [_NEWS_NOT_COLLECTED]
    if news.articles.empty:
        return [_NO_NEWS]
    lines = []
    for row in news.articles.itertuples(index=False):
        n = len(sources) + 1
        title = _RESTRICTED_WORDS.sub("…", " ".join(str(row.title).split()))
        press = f"{row.press}, " if isinstance(row.press, str) and row.press.strip() else ""
        lines.append(f"최근 20거래일 뉴스: {title} ({press}{row.date:%Y-%m-%d}) [{n}]")
        url = row.url if isinstance(row.url, str) and row.url.startswith(("http://", "https://")) else None
        sources.append({
            "n": n,
            "type": "news",
            "id": row.news_id,
            "title": row.title,
            "url": url,
            "timestamp": row.available_at.isoformat(),
        })
    return lines
