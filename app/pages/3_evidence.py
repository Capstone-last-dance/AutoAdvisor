"""근거 페이지: 종목을 고르면 evidence의 요약과 출처 링크를 보여준다 (6.11절).

출처는 공시와 뉴스를 나눠서 보여준다. 요약문과 출처 목록 자체는 M6가 만든 그대로 쓴다.
"""

import streamlit as st

import dashboard as ui
from src.common import io

SIGNAL_LABELS = {"crash": "진입 금지 경보", "rank": "진입 후보", "alert": "주중 경보"}
SIGNAL_COLORS = {"crash": "red", "rank": "green", "alert": "amber"}
ORDER = {"crash": 0, "alert": 1, "rank": 2}
GROUPS = [("공시", "disclosure", "blue", "OpenDART 접수 원문"), ("뉴스", "news", "amber", "빅카인즈 수집 기사")]


def outlet(url) -> str:
    """뉴스 출처에 매체명이 없어 URL 도메인을 대신 보여준다 (M6 산출물은 바꾸지 않는다).

    대시보드는 파일만 읽으므로 네트워크 라이브러리를 쓰지 않고 문자열로 자른다.
    """
    if not isinstance(url, str) or "//" not in url:
        return ""
    host = url.split("//", 1)[1].split("/", 1)[0].split("?", 1)[0].lower()
    return host[4:] if host.startswith("www.") else host


def show_source(src) -> None:
    url = src.get("url")
    when = str(src.get("timestamp") or "")[:10]
    kind = src.get("type")
    label = {"disclosure": "OpenDART 공시", "news": "뉴스"}.get(kind, str(kind or ""))
    receipt = f"접수번호 {src.get('id', '')}" if kind == "disclosure" else ""   # 접수번호는 공시에만 있다
    where = outlet(url) if kind == "news" else ""
    meta = " · ".join(x for x in (label, f"공개일 {when}" if when else "", where, receipt) if x)
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        link = f'<a href="{ui.esc(url)}" target="_blank" rel="noopener">원문 보기 ↗</a>'
    else:
        link = ""
    ui.html(f'<div class="aa-src"><span class="no">{ui.esc(src["n"])}</span>'
            f'<div><div class="t">{ui.esc(" ".join(str(src["title"]).split()))}</div>'
            f'<div class="m">{ui.esc(meta)}</div></div>{link}</div>')
    if not link and url not in (None, ""):
        st.error("이 출처의 링크 형식이 올바르지 않아 링크를 표시하지 않습니다.")


ui.start_page("근거", "경보마다 신호일 15:30 이전에 공개된 공시·뉴스만 인용하고, 원문 링크를 함께 보여줍니다.")

dates = io.list_dates("evidence")
records = ui.read_evidence(dates[-1]) if dates else []
if not records:
    st.info("표시할 근거 요약이 없습니다.")
else:
    sources = sum(len(rec["sources"]) for rec in records)
    by_type = {t: sum(src.get("type") == t for rec in records for src in rec["sources"]) for t in ("disclosure", "news")}
    linked = len({rec["ticker"] for rec in records if rec["sources"]})
    ui.cards([
        ("근거 종목", len({rec["ticker"] for rec in records}), "종목", f"근거 기준일 {dates[-1]}", "blue"),
        ("출처가 연결된 종목", linked, "종목", "최근 20거래일 공시·뉴스", "green"),
        ("인용 출처", sources, "건", f"공시 {by_type['disclosure']} · 뉴스 {by_type['news']}", "violet"),
    ])

    kinds = ["전체"] + [SIGNAL_LABELS.get(k, k) for k in sorted({rec["signal_type"] for rec in records},
                                                              key=lambda k: ORDER.get(k, 99))]
    kind = st.radio("신호 종류", kinds, horizontal=True)
    shown = [rec for rec in records if kind == "전체" or SIGNAL_LABELS.get(rec["signal_type"], rec["signal_type"]) == kind]
    wanted = st.query_params.get("ticker")
    if wanted and not any(rec["ticker"] == wanted for rec in shown):
        if any(rec["ticker"] == wanted for rec in records):
            shown = records
        else:
            st.info(f"요청한 종목({wanted})의 근거 요약이 {dates[-1]} 자료에 없습니다.")
    first_type = {}
    for rec in sorted(shown, key=lambda r: ORDER.get(r["signal_type"], 99)):
        first_type.setdefault(rec["ticker"], rec["signal_type"])
    tickers = sorted(first_type, key=lambda t: (ORDER.get(first_type[t], 99), t))
    names = ui.ticker_names()
    ticker = st.selectbox("종목", tickers, index=tickers.index(wanted) if wanted in tickers else 0,
                          format_func=lambda t: f"{ui.ticker_label(t, names)} · {SIGNAL_LABELS.get(first_type[t], first_type[t])}")

    picked = [rec for rec in shown if rec["ticker"] == ticker]
    tags = "".join(ui.badge(SIGNAL_LABELS.get(rec["signal_type"], rec["signal_type"]),
                            SIGNAL_COLORS.get(rec["signal_type"], "blue")) for rec in picked)
    ui.html(f'<div class="aa-tick"><span class="code">{ui.esc(ui.ticker_label(ticker, names))}</span>{tags}</div>')

    # 같은 신호일의 신호·비중에서 이 종목의 위치를 한 줄로 보여준다 (신호일 기준 값)
    signals = ui.read("signals", dates[-1])
    positions = ui.read("positions", dates[-1])
    facts = []
    if signals is not None and not signals.empty:
        row = signals[signals["ticker"] == ticker]
        if not row.empty:
            facts.append(f"급락 확률 <b>{ui.pct(row['crash_prob'].iloc[0])}</b>")
            facts.append(f"순위 <b>{int(row['rank'].iloc[0]):,}위</b> / {len(signals):,}종목")
        else:
            facts.append("이번 신호일 분석 대상(U_t) 외 종목")
    if positions is not None and not positions.empty:
        held = positions[(positions["ticker"] == ticker) & (positions["target_weight"] > 0)]
        facts.append("모델 포트폴리오 <b>보유</b>" if not held.empty else "모델 포트폴리오 미보유")
    if not facts:
        facts = ["이번 신호일 분석 대상(U_t)에 없는 종목입니다"]
    ui.html(f'<div class="aa-meta">{" · ".join(facts)}</div>')

    for rec in picked:
        color = SIGNAL_COLORS.get(rec["signal_type"], "blue")
        ui.html(f'<div class="aa-quote" style="--accent:var(--aa-{color})">'
                f'<span class="lab">{ui.esc(SIGNAL_LABELS.get(rec["signal_type"], rec["signal_type"]))} · 근거 요약</span>'
                f'{ui.esc(rec["summary"])}</div>')
        if not rec["sources"]:
            ui.html('<div class="aa-note">최근 20거래일 안에 인용할 공시·뉴스가 없습니다.</div>')
            continue
        for name, group_type, tone, note in GROUPS:
            group = [src for src in rec["sources"] if src.get("type") == group_type]
            ui.section(f"{name} 근거", note, ui.badge(f"{len(group)}건", tone if group else "blue"))
            if group:
                for src in group:
                    show_source(src)
            else:
                ui.html(f'<div class="aa-note">최근 20거래일 안에 인용할 {name}가 없습니다.</div>')
        rest = [src for src in rec["sources"] if str(src.get("type")) not in ("disclosure", "news")]
        if rest:
            ui.section("그 밖의 출처", "", ui.badge(f"{len(rest)}건", "blue"))
            for src in rest:
                show_source(src)

ui.end_page()
