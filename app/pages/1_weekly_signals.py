"""이번 주 신호 페이지 (6.11절)."""

import pandas as pd
import streamlit as st

import dashboard as ui

latest = ui.start_page("이번 주 신호", "급락 위험이 큰 종목은 먼저 거르고, 나머지 종목에서 진입 후보를 고릅니다.")

PROB = st.column_config.ProgressColumn("급락 확률", min_value=0.0, max_value=1.0, format="percent", color="red")
SCORE = st.column_config.ProgressColumn("순위 점수", min_value=0.0, max_value=1.0, format="%.3f", color="green")
WEIGHT = st.column_config.ProgressColumn("목표 비중", min_value=0.0, max_value=0.2, format="percent", color="blue")
CODE = st.column_config.TextColumn("종목")   # "종목명 (종목코드)"
NW_CAP_START = "2026-12-04"   # 공식 비중을 nw_cap으로 만드는 첫 신호일 (src/portfolio/t7nw.py START와 같다)

if latest is None:
    st.info("아직 신호 파일이 없습니다.")
else:
    signals = ui.read("signals", latest)
    names = ui.ticker_names()
    positions = ui.read("positions", latest)

    if signals is not None:
        flagged = signals[signals["crash_flag"] == 1].sort_values("crash_prob", ascending=False)
        stocks = None if positions is None or positions.empty else positions[positions["ticker"] != "CASH"]
        days = ui.cooldown_days()
        window = ui.alert_window(days, until=latest)
        cooldown = ui.m9_cooldown(latest) if window is not None and window.complete else None
        candidates = ui.entry_candidates(signals, cooldown) if cooldown is not None else None
        ui.cards([
            ("분석 종목", len(signals), "종목", f"신호일 {latest}", "blue"),
            ("진입 금지 경보", len(flagged), "종목", "예측 급락 확률 상위 10%", "red"),
            ("진입 후보", "보류" if candidates is None else len(candidates), "" if candidates is None else "종목",
             "경보·쿨다운 제외 후 순위 상위", "green"),
            ("모델 포트폴리오 현금", "-" if stocks is None else f"{1 - stocks['target_weight'].sum():.0%}", "",
             "-" if stocks is None else f"보유 {len(stocks)}종목 · 노출 상한 {positions['exposure'].iloc[0]:.0%}", "violet"),
        ])

        ui.section("진입 금지 경보", "20거래일 내 지수 대비 −15%p 이상 급락할 확률이 높은 종목",
                   ui.badge(f"{len(flagged)}종목", "red"))
        if flagged.empty:
            st.write("이번 신호일에는 진입 금지 경보가 없습니다.")
        else:
            st.dataframe(pd.DataFrame({
                "종목": ui.ticker_labels(flagged["ticker"], names),
                "crash_prob": flagged["crash_prob"],
            }), hide_index=True, column_config={"종목": CODE, "crash_prob": PROB})

        ui.section("진입 후보", f"경보 종목과 M9 쿨다운 종목을 뺀 상위 {ui.CANDIDATE_COUNT}종목",
                   ui.badge("순위 상위", "green"))
        if window is None:
            st.warning("거래일 자료(index)가 없어 진입 후보 계산을 보류합니다.")
        elif not window.complete:
            st.warning(f"확정된 거래일 자료(기준일 {window.base})로는 {latest}까지 {days}거래일을 "
                       "계산할 수 없어 진입 후보 계산을 보류합니다.")
        elif cooldown is None:
            st.warning("M9 쿨다운을 계산하지 못해 진입 후보 계산을 보류합니다.")
        else:
            st.caption(f"진입 금지 경보 종목과, 다음 거래일에 M9 쿨다운으로 신규 진입이 금지된 종목을 "
                       f"뺀 상위 {ui.CANDIDATE_COUNT}종목입니다.")
            st.dataframe(pd.DataFrame({
                "rank": candidates["rank"],
                "종목": ui.ticker_labels(candidates["ticker"], names),
                "rank_score": candidates["rank_score"],
            }), hide_index=True,
                column_config={"rank": st.column_config.NumberColumn("순위"), "종목": CODE, "rank_score": SCORE})

    builder = "nw_cap 규칙" if latest >= NW_CAP_START else "버퍼 규칙"
    ui.section("모델 포트폴리오", f"{builder}과 리스크 레이어를 거친 목표 비중", ui.badge("정보 제공용", "blue"))
    if positions is None or positions.empty:
        st.info("이번 신호일의 모델 포트폴리오는 아직 없습니다.")
    else:
        stocks = positions[positions["ticker"] != "CASH"].sort_values("target_weight", ascending=False)
        col1, col2, col3 = st.columns(3)
        col1.metric("현금 비중", f"{1 - stocks['target_weight'].sum():.1%}")
        col2.metric("시장 노출 상한(주식 최대 비중)", f"{positions['exposure'].iloc[0]:.0%}",   # E_t
                    help="E_t. 이번 주 주식에 둘 수 있는 최대 비중")
        col3.metric("모멘텀 붕괴 국면", "예" if int(positions["regime_mc"].iloc[0]) else "아니오",   # regime_mc
                    help="regime_mc 값이 1이면 예, 0이면 아니오")
        st.dataframe(pd.DataFrame({
            "종목": ui.ticker_labels(stocks["ticker"], names),
            "목표 비중": stocks["target_weight"],
        }), hide_index=True, column_config={"종목": CODE, "목표 비중": WEIGHT})

ui.end_page()
