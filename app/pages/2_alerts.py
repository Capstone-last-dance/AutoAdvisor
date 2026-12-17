"""주중 경보 페이지: 최근 20거래일 alerts (6.11절)."""

import pandas as pd
import streamlit as st

import dashboard as ui

ui.start_page("주중 경보", "상장폐지 심사·횡령·배임·회생·부도 같은 위험 공시를 매일 확인합니다.")

window = ui.alert_window(20)
ready = window is not None and window.complete
alerts, read_all = ui.load_alerts(window.files) if ready else (None, True)
gap = ui.alert_gap_warning(window, read_all) if ready else None
if ready:
    ui.cards([
        ("최근 20거래일 경보", "미수집" if gap else (0 if alerts is None else len(alerts)), "" if gap else "건",
         "확정된 거래일 기준", "amber"),
        ("경보 종목", "-" if alerts is None else alerts["ticker"].nunique(), "종목", "20거래일 신규 진입 금지(쿨다운)", "blue"),
        ("확인 유형", len(ui.trigger_names()), "종", "사전등록된 위험 공시 유형", "blue"),
    ])
if window is not None:
    st.caption(f"경보 기준일: {window.base} (확정된 거래일 기준)")
    if window.later:
        st.warning(f"거래일 자료가 {window.base}까지만 있어 이후 경보 파일 {window.later}개는 아직 표시하지 않습니다.")
if not ready:
    st.warning("확정된 거래일 자료(index)가 부족해 경보를 표시하지 않습니다.")
elif gap:
    st.warning(gap)
if ready and alerts is None and not gap:
    st.info("최근 20거래일 확정 경보 0건입니다.")
elif ready and alerts is not None:
    triggers = ui.trigger_names()
    alerts = alerts.sort_values(["date", "available_at"], ascending=False)
    counts = alerts["trigger_type"].map(lambda t: triggers.get(t, t)).value_counts()
    ui.section("유형별 경보 건수", f"최근 20거래일 · 총 {len(alerts)}건")
    ui.count_chart(counts.index, counts.to_numpy())
    ui.section("경보 목록", "최신순", ui.badge("주중 경보", "amber"))
    st.dataframe(pd.DataFrame({
        "날짜": alerts["date"].dt.strftime("%Y-%m-%d"),
        "종목": ui.ticker_labels(alerts["ticker"], ui.ticker_names()),
        "경보 유형": alerts["trigger_type"].map(lambda t: triggers.get(t, t)),
        "공시명": alerts["report_nm"],
        "접수번호": alerts["rcept_no"],
        "이용 가능 시각": alerts["available_at"].dt.strftime("%Y-%m-%d %H:%M"),
        "생성 시각": alerts["generated_at"].dt.strftime("%Y-%m-%d %H:%M"),
    }), hide_index=True, height=ui.table_height(len(alerts), 560))

ui.end_page()
