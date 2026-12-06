"""근거 페이지: 종목을 고르면 evidence의 요약과 출처 링크를 보여준다 (6.11절)."""

import streamlit as st

import dashboard as ui
from src.common import io

SIGNAL_LABELS = {"crash": "진입 금지 경보", "rank": "진입 후보", "alert": "주중 경보"}
SIGNAL_COLORS = {"crash": "red", "rank": "green", "alert": "amber"}
ORDER = {"crash": 0, "alert": 1, "rank": 2}

ui.start_page("근거", "경보마다 신호일 15:30 이전에 공개된 공시·뉴스만 인용하고, 원문 링크를 함께 보여줍니다.")

dates = io.list_dates("evidence")
records = ui.read_evidence(dates[-1]) if dates else []
if not records:
    st.info("표시할 근거 요약이 없습니다.")
else:
    st.caption(f"근거 기준일: {dates[-1]}")
    sources = sum(len(rec["sources"]) for rec in records)
    by_type = {t: sum(src.get("type") == t for rec in records for src in rec["sources"]) for t in ("disclosure", "news")}
    linked = len({rec["ticker"] for rec in records if rec["sources"]})
    ui.cards([
        ("근거 종목", len({rec["ticker"] for rec in records}), "종목", f"근거 기준일 {dates[-1]}", "blue"),
        ("출처가 연결된 종목", linked, "종목", "최근 20거래일 공시·뉴스", "green"),
        ("인용 출처", sources, "건", f"공시 {by_type['disclosure']} · 뉴스 {by_type['news']}", "violet"),
    ])

    kinds = ["전체"] + [SIGNAL_LABELS[k] for k in sorted({rec["signal_type"] for rec in records}, key=ORDER.get)]
    kind = st.radio("신호 종류", kinds, horizontal=True)
    shown = [rec for rec in records if kind == "전체" or SIGNAL_LABELS[rec["signal_type"]] == kind]
    first_type = {}
    for rec in sorted(shown, key=lambda r: ORDER[r["signal_type"]]):
        first_type.setdefault(rec["ticker"], rec["signal_type"])
    tickers = sorted(first_type, key=lambda t: (ORDER[first_type[t]], t))
    wanted = st.query_params.get("ticker")
    names = ui.ticker_names()
    ticker = st.selectbox("종목", tickers, index=tickers.index(wanted) if wanted in tickers else 0,
                          format_func=lambda t: f"{ui.ticker_label(t, names)} · {SIGNAL_LABELS[first_type[t]]}")

    picked = [rec for rec in shown if rec["ticker"] == ticker]
    tags = "".join(ui.badge(SIGNAL_LABELS[rec["signal_type"]], SIGNAL_COLORS[rec["signal_type"]]) for rec in picked)
    ui.html(f'<div class="aa-tick"><span class="code">{ui.esc(ui.ticker_label(ticker, names))}</span>{tags}</div>')
    for rec in picked:
        color = SIGNAL_COLORS[rec["signal_type"]]
        ui.html(f'<div class="aa-quote" style="--accent:var(--aa-{color})">'
                f'<span class="lab">{ui.esc(SIGNAL_LABELS[rec["signal_type"]])} · 근거 요약</span>'
                f'{ui.esc(rec["summary"])}</div>')
        for src in rec["sources"]:
            url = src.get("url")
            when = str(src.get("timestamp") or "")[:10]
            kind = src.get("type")
            label = {"disclosure": "OpenDART 공시", "news": "뉴스"}.get(kind, str(kind or ""))
            receipt = f"접수번호 {src.get('id', '')}" if kind == "disclosure" else ""   # 접수번호는 공시에만 있다
            meta = " · ".join(x for x in (label, f"공개일 {when}" if when else "", receipt) if x)
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                link = f'<a href="{ui.esc(url)}" target="_blank" rel="noopener">원문 보기 ↗</a>'
            else:
                link = ""
            ui.html(f'<div class="aa-src"><span class="no">{ui.esc(src["n"])}</span>'
                    f'<div><div class="t">{ui.esc(" ".join(str(src["title"]).split()))}</div>'
                    f'<div class="m">{ui.esc(meta)}</div></div>{link}</div>')
            if not link and url not in (None, ""):
                st.error("이 출처의 링크 형식이 올바르지 않아 링크를 표시하지 않습니다.")
        if not rec["sources"]:
            ui.html('<div class="aa-note">최근 20거래일 안에 인용할 공시·뉴스가 없습니다.</div>')

ui.end_page()
