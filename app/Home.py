"""대시보드 첫 화면: 개요와 데이터 기준 시각 (6.11절)."""

import streamlit as st

import dashboard as ui

latest = ui.start_page("개인 투자자 종목 진입 판단 보조 시스템",
                       "진입 전에 급락 위험과 관련 공시를 한 화면에서 확인합니다. 위 메뉴에서 세부 화면으로 갈 수 있습니다.")

signals = ui.read("signals", latest) if latest else None
window = ui.alert_window(20)
ready = window is not None and window.complete
alerts, read_all = ui.load_alerts(window.files) if ready else (None, True)
gap = ui.alert_gap_warning(window, read_all) if ready else None
forward_log = ui.read("forward_log")

flagged = None if signals is None else signals[signals["crash_flag"] == 1]
# 카드 모양은 dashboard._CSS가 st.metric에 입힌다. 순서는 테스트가 읽는 기존 순서(경보, 주중 경보, forward)를 지킨다.
col1, col2, col3, col4 = st.columns(4)
col1.metric("이번 신호일 진입 금지 경보", "-" if flagged is None else f"{len(flagged)}종목",
            help="예측 급락 확률 상위 10%")
col2.metric("최근 20거래일 주중 경보", "-" if not ready else "미수집" if gap else f"{0 if alerts is None else len(alerts)}건",
            help="상장폐지 심사·횡령·배임·회생·부도 공시")
col3.metric("forward test 기록", "0건" if forward_log is None else f"{len(forward_log)}건",
            help="신호를 미리 커밋해 생성 시점을 증명")
col4.metric("분석 종목", "-" if signals is None else f"{len(signals)}종목", help="시가총액 상위 500 · 유동성 필터")

if latest is None:
    st.info("아직 신호 파일이 없습니다.")
else:
    positions = ui.read("positions", latest)
    names = ui.ticker_names()
    stocks = None if positions is None or positions.empty else positions[positions["ticker"] != "CASH"]
    equity = None if stocks is None else float(stocks["target_weight"].sum())

    verdict = (f"{len(signals):,}종목을 분석해 급락 위험 상위 10%인 "
               f"{0 if flagged is None else len(flagged)}종목을 진입 금지로 걸렀습니다.") if signals is not None else ""
    if equity is not None:
        verdict += f" 모델 포트폴리오는 주식 {ui.pct(equity)} · 현금 {ui.pct(1 - equity)}입니다."
    if verdict:
        with st.container(border=True):
            ui.card_title("이번 주 판단", f"신호일 {latest}")
            st.write(verdict)

    left, right = st.columns([1.05, 1], gap="medium")
    with left:
        if flagged is not None and not flagged.empty:
            with st.container(border=True):
                ui.card_title("급락 위험 상위 종목", "20거래일 내 지수 대비 −15%p 급락 확률 (%)",
                              ui.badge("진입 금지 경보", "red"))
                top = flagged.sort_values(["crash_prob", "ticker"], ascending=[False, True]).head(5)
                ui.risk_chart(ui.ticker_labels(top["ticker"], names), top["crash_prob"] * 100)
                st.caption("종목별 근거는 '이번 주 신호' 화면의 표에서 종목을 클릭하면 바로 열립니다.")
        if stocks is not None:
            with st.container(border=True):
                ui.card_title("모델 포트폴리오", f"보유 {len(stocks)}종목 · 노출 상한 "
                              f"{ui.pct(positions['exposure'].iloc[0])}", ui.badge("정보 제공용", "blue"))
                ui.split_bar([("주식", equity, ui.series1()), ("현금", max(0.0, 1 - equity), ui.rest_color())])

    with right:
        if signals is not None and not signals.empty:
            with st.container(border=True):
                cut = float(flagged["crash_prob"].min()) * 100 if flagged is not None and not flagged.empty else None
                ui.card_title("급락 확률 분포", f"분석 종목 {len(signals):,}개(세로축 종목 수) · 상위 10%를 경보")
                ui.prob_distribution(signals["crash_prob"], cut)
        index = ui.read("index")
        if index is not None and not index.empty:
            bm_dates = index.loc[(index["index_code"] == "KOSPI200") & (index["date"] <= latest), "date"]
            bm_end = bm_dates.max().strftime("%Y-%m-%d") if not bm_dates.empty else latest
            with st.container(border=True):
                ui.card_title("코스피 200", f"최근 6개월 · {bm_end} 종가까지")
                ui.index_chart(index, latest)

    with st.container(border=True):
        ui.card_title("이 화면의 숫자가 지키는 규칙", "명세 4.2·4.3·6.7·6.8절")
        ui.rules([
            ("정보 시점", "신호는 신호일(금) 종가까지의 정보로만 만들고, 체결은 다음 거래일 종가로 가정합니다."),
            ("근거 인용", "공시·뉴스 근거는 신호일 <code>15:30</code> 이전에 공개된 것만 인용합니다."),
            ("기록 고정", f"결과가 나오기 전에 Git 커밋·태그로 고정합니다 "
                       f"(공식 기록 <code>{0 if forward_log is None else len(forward_log)}</code>건)."),
            ("성과 수치", "성과는 평가 함수(M5) 하나로만 계산하고, 확정된 결과만 '성과' 화면에 올립니다."),
        ])

ui.end_page()
