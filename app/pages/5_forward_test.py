"""forward test 페이지: forward_log.csv 표 (6.11절)."""

import pandas as pd
import streamlit as st

import dashboard as ui

# 공개 저장소. 커밋 작성 시각이 신호 고정 시점의 증거다 (6.8절, DEC-04)
REPO_URL = "https://github.com/Capstone-last-dance/AutoAdvisor"

ui.start_page("forward test", "매주 신호를 장 마감 뒤 바로 커밋해, 결과를 보기 전에 신호가 고정됐음을 증명합니다.")

OUTCOME_COLUMNS = ["mean_er_top20", "mean_er_flagged", "portfolio_return"]

log = ui.read("forward_log")
if log is None or log.empty:
    st.info("아직 forward test 기록이 없습니다.")
else:
    ui.cards([
        ("공식 기록", len(log), "건", "forward_log.csv", "green"),
        ("최근 신호일", log["signal_date"].max().strftime("%Y-%m-%d"), "", "커밋 해시로 생성 시점 고정", "blue"),
        # 성과는 ER 평균이나 포트폴리오 수익률 중 하나라도 있으면 기록된 것으로 센다
        # (11/06 기준선 기록처럼 positions가 없는 주는 ER 평균만 있다).
        ("성과 기록", int(log[OUTCOME_COLUMNS].notna().any(axis=1).sum()), "건",
         "신호 20거래일 뒤 라벨 확정 후 기록", "violet"),
    ])
    ui.rules([
        ("무엇을 증명하나", "결과가 나오기 전에 신호를 고정했다는 것만 증명합니다. 성과가 좋다는 뜻이 아닙니다."),
        ("고정 방법", "신호일 다음 거래일 09:00 KST 전에 신호·비중을 커밋하고 <code>ft-신호일</code> 태그를 답니다. "
                   "커밋 해시로 생성 시점을 확인할 수 있습니다."),
        ("빠진 주", "마감을 넘겨 기록한 주는 이 표에 넣지 않고 <code>ft-late-신호일</code> 태그로 따로 남깁니다. "
                  "마감을 지킨 기록과 섞지 않기 위해서입니다."),
    ])
    ui.section("기록 목록", "신호일 순")
    st.dataframe(pd.DataFrame({
        "신호일": log["signal_date"].dt.strftime("%Y-%m-%d"),
        "커밋 해시": log["commit_hash"].map(lambda h: f"{REPO_URL}/commit/{h}"),
        "신호 종류": log["signal_source"],
        "비중 기록": log["has_positions"].map({0: "없음", 1: "있음"}),
        "라벨 확정일": log["label_ready_date"].dt.strftime("%Y-%m-%d"),
        "상위 20 평균 ER": log["mean_er_top20"],
        "경보 종목 평균 ER": log["mean_er_flagged"],
        "포트폴리오 수익률": log["portfolio_return"],
        "BM 수익률": log["bm_return"],
    }), hide_index=True, column_config={
        "커밋 해시": st.column_config.LinkColumn("커밋 해시", display_text=r"commit/([0-9a-f]{7})",
                                             help="공개 저장소의 해당 커밋으로 갑니다. 커밋 작성 시각으로 "
                                                  "신호를 언제 고정했는지 직접 확인할 수 있습니다")})
    st.caption("커밋 해시를 누르면 공개 저장소의 그 커밋이 열립니다. 표본이 적어 성과 판정에는 쓰지 않고, "
               "미래 정보 누수가 없다는 증거로만 씁니다.")

ui.end_page()
