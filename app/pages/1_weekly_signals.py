"""이번 주 신호 페이지 (6.11절)."""

import pandas as pd
import streamlit as st

import dashboard as ui

latest = ui.start_page("이번 주 신호", "급락 위험이 큰 종목은 먼저 거르고, 나머지 종목에서 진입 후보를 고릅니다.")

# 확률·비중은 화면마다 같은 자리수로 보인다 (ui.pct와 같은 소수점 1자리)
PROB = st.column_config.ProgressColumn("급락 확률", min_value=0.0, max_value=100.0, format="%.1f%%", color="#b8454f")
CODE = st.column_config.TextColumn("종목")   # "종목명 (종목코드)"
NW_CAP_START = "2026-12-04"   # 공식 비중을 nw_cap으로 만드는 첫 신호일 (src/portfolio/t7nw.py START와 같다)

if latest is None:
    st.info("아직 신호 파일이 없습니다.")
else:
    signals = ui.read("signals", latest)
    names = ui.ticker_names()
    positions = ui.read("positions", latest)

    if signals is not None:
        flagged = signals[signals["crash_flag"] == 1].sort_values(["crash_prob", "ticker"], ascending=[False, True])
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
            ("모델 포트폴리오 현금", "-" if stocks is None else ui.pct(1 - stocks["target_weight"].sum()), "",
             "-" if stocks is None else f"보유 {len(stocks)}종목 · 노출 상한 {ui.pct(positions['exposure'].iloc[0], 0)}",
             "violet"),
        ])

        sig_left, sig_right = st.columns(2, gap="medium")
        with sig_left:
            with st.container(border=True):
                ui.card_title("진입 금지 경보", "20거래일 내 지수 대비 −15%p 이상 급락할 확률이 높은 종목",
                              ui.badge(f"{len(flagged)}종목", "red"))
                if flagged.empty:
                    st.write("이번 신호일에는 진입 금지 경보가 없습니다.")
                else:
                    picked = st.dataframe(pd.DataFrame({
                        "종목": ui.ticker_labels(flagged["ticker"], names),
                        "crash_prob": flagged["crash_prob"] * 100,
                    }), hide_index=True, height=ui.table_height(len(flagged)), key="flagged_rows",
                        on_select="rerun", selection_mode="single-row",
                        column_config={"종목": CODE, "crash_prob": PROB})
                    ui.evidence_link(flagged["ticker"], picked, names)

        with sig_right:
            with st.container(border=True):
                ui.card_title("진입 후보", f"경보·쿨다운 종목을 뺀 상위 {ui.CANDIDATE_COUNT}종목",
                              ui.badge("순위 상위", "green"))
                if window is None:
                    st.warning("거래일 자료(index)가 없어 진입 후보 계산을 보류합니다.")
                elif not window.complete:
                    st.warning(f"확정된 거래일 자료(기준일 {window.base})로는 {latest}까지 {days}거래일을 "
                               "계산할 수 없어 진입 후보 계산을 보류합니다.")
                elif cooldown is None:
                    st.warning("M9 쿨다운을 계산하지 못해 진입 후보 계산을 보류합니다.")
                else:
                    score_min = min(0.0, float(candidates["rank_score"].min())) if not candidates.empty else 0.0
                    score_max = max(1.0, float(candidates["rank_score"].max())) if not candidates.empty else 1.0
                    chosen = st.dataframe(pd.DataFrame({
                        "rank": candidates["rank"],
                        "종목": ui.ticker_labels(candidates["ticker"], names),
                        "rank_score": candidates["rank_score"],
                    }), hide_index=True, height=330, key="candidate_rows",
                        on_select="rerun", selection_mode="single-row",
                        column_config={"rank": st.column_config.NumberColumn("순위", width="small"),
                                       "종목": CODE,
                                       "rank_score": st.column_config.ProgressColumn(
                                           "순위 점수", min_value=score_min, max_value=score_max,
                                           format="%.3f", color="#3f7a66")})
                    ui.evidence_link(candidates["ticker"], chosen, names)

    builder = "nw_cap 규칙" if latest >= NW_CAP_START else "버퍼 규칙"
    with st.container(border=True):
        ui.card_title("모델 포트폴리오", f"{builder}과 리스크 레이어를 거친 목표 비중",
                      ui.badge("정보 제공용", "blue"))
        if positions is None or positions.empty:
            st.info("이번 신호일의 모델 포트폴리오는 아직 없습니다.")
        else:
            stocks = positions[positions["ticker"] != "CASH"].sort_values("target_weight", ascending=False)
            equity = float(stocks["target_weight"].sum())
            pf_left, pf_right = st.columns([1, 1], gap="medium")
            with pf_left:
                ui.split_bar([("주식", equity, ui.series1()), ("현금", max(0.0, 1 - equity), ui.rest_color())])
                col1, col2 = st.columns(2)
                col1.metric("시장 노출 상한", ui.pct(positions["exposure"].iloc[0]),   # E_t
                            help="E_t. 이번 주 주식에 둘 수 있는 최대 비중")
                col2.metric("모멘텀 붕괴 국면", "예" if int(positions["regime_mc"].iloc[0]) else "아니오",
                            help="regime_mc 값이 1이면 예, 0이면 아니오")
            with pf_right:
                max_w = max(20.0, float(stocks["target_weight"].max() * 100) * 1.1) if not stocks.empty else 20.0
                st.dataframe(pd.DataFrame({
                    "종목": ui.ticker_labels(stocks["ticker"], names),
                    "목표 비중": stocks["target_weight"] * 100,
                }), hide_index=True, height=ui.table_height(len(stocks), 250), column_config={
                    "종목": CODE,
                    "목표 비중": st.column_config.ProgressColumn(
                        "목표 비중", min_value=0.0, max_value=max_w, format="%.1f%%", color="#4a6fa5")})

ui.end_page()
