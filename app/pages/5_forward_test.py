"""forward test 페이지: forward_log.csv 표 (6.11절)."""

import pandas as pd
import streamlit as st

import dashboard as ui

ui.start_page("forward test", "매주 신호를 장 마감 뒤 바로 커밋해, 결과를 보기 전에 신호가 고정됐음을 증명합니다.")

log = ui.read("forward_log")
if log is None or log.empty:
    st.info("아직 forward test 기록이 없습니다.")
else:
    ui.cards([
        ("공식 기록", len(log), "건", "forward_log.csv", "green"),
        ("최근 신호일", log["signal_date"].max().strftime("%Y-%m-%d"), "", "커밋 해시로 생성 시점 고정", "blue"),
        ("성과 기록", int(log["portfolio_return"].notna().sum()), "건", "신호 20거래일 뒤 라벨 확정 후 기록", "violet"),
    ])
    st.dataframe(pd.DataFrame({
        "신호일": log["signal_date"].dt.strftime("%Y-%m-%d"),
        "커밋 해시": log["commit_hash"],
        "신호 종류": log["signal_source"],
        "비중 기록": log["has_positions"].map({0: "없음", 1: "있음"}),
        "라벨 확정일": log["label_ready_date"].dt.strftime("%Y-%m-%d"),
        "상위 20 평균 ER": log["mean_er_top20"],
        "경보 종목 평균 ER": log["mean_er_flagged"],
        "포트폴리오 수익률": log["portfolio_return"],
        "BM 수익률": log["bm_return"],
    }), hide_index=True)
    st.caption("표본이 적어 성과 판정에는 쓰지 않고, 미래 정보 누수가 없다는 증거로만 씁니다.")

ui.end_page()
