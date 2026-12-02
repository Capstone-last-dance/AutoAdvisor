"""대시보드 첫 화면: 개요와 데이터 기준 시각 (6.11절)."""

import streamlit as st

import dashboard as ui

latest = ui.start_page("개인 투자자 종목 진입 판단 보조 시스템",
                       "진입 전에 급락 위험과 관련 공시를 한 화면에서 확인합니다. 왼쪽 메뉴에서 페이지를 고르세요.")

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
    ui.section("이용 흐름", "경보에서 원문 공시까지 세 단계")
    ui.html('<div class="aa-flow">'
            '<div class="aa-step"><div class="n">STEP 1</div><b>이번 주 신호</b>'
            '<span>진입 금지 경보와 진입 후보를 확인</span></div><div class="aa-arrow">›</div>'
            '<div class="aa-step"><div class="n">STEP 2</div><b>근거 확인</b>'
            '<span>경보 종목의 공시 요약과 DART 원문</span></div><div class="aa-arrow">›</div>'
            '<div class="aa-step"><div class="n">STEP 3</div><b>기록 검증</b>'
            '<span>forward test로 신호가 미리 고정됐는지 확인</span></div></div>')

    if flagged is not None and not flagged.empty:
        top = flagged.sort_values("crash_prob", ascending=False).head(8)
        ui.section("급락 위험 상위 종목", f"신호일 {latest} · 20거래일 내 지수 대비 −15%p 급락 확률",
                   ui.badge("진입 금지 경보", "red"))
        names = ui.ticker_names()
        rows = "".join(
            f'<div class="row"><span class="i">{i}</span><span class="c">{ui.esc(ui.ticker_label(r.ticker, names))}</span>'
            f'<span class="bar"><i style="width:{max(2.0, float(r.crash_prob) * 100):.1f}%"></i></span>'
            f'<span class="p">{float(r.crash_prob):.0%}</span></div>'
            for i, r in enumerate(top.itertuples(), start=1))
        ui.html(f'<div class="aa-risk">{rows}</div>')

ui.end_page()
