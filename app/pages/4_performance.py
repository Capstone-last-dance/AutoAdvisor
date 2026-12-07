"""성과 페이지. reports/final/의 확정 결과만 쓴다 (6.11절, D-09).

KPI 판정 표(kpi.csv), NAV 그림(nav.csv), 분석 구간 표(periods.csv)를 보여준다. 형식은 io.FINAL_TABLES.
파일이 하나도 없으면 '확정된 결과 없음'만 표시한다.
"""

import logging

import pandas as pd
import streamlit as st

import dashboard as ui
from src.common import io

_log = logging.getLogger("dashboard")


@st.cache_data(show_spinner=False)
def _read_final(root: str, name: str, mtime: float) -> pd.DataFrame:
    return io.read_final(name)


def read_final(name: str) -> pd.DataFrame | None:
    """확정 결과 표. 파일이 없거나 읽지 못하면 None (읽기 실패는 화면에 표시한다)."""
    mtime = io.final_mtime(name)
    if mtime is None:
        return None
    try:
        return _read_final(str(io.ROOT), name, mtime)
    except Exception as exc:  # 형식이 틀린 파일이 있어도 페이지를 멈추지 않는다
        _log.exception("reports/final/%s.csv 읽기 실패", name)
        st.error(f"{name}.csv를 읽지 못해 표시하지 않습니다 ({type(exc).__name__}).")
        return None


ui.start_page("성과", "확정된 결과만 보여줍니다. 판정 기준은 2026년 11월 9일 사전등록으로 고정했습니다.")

st.caption("발표 모델 nw_cap은 2016~2026년 결과를 **보고 나서** 고른 모델입니다. "
           "결과를 보기 전에 정한 규칙으로 고른 모델(T7-80-RL)도 함께 보고합니다.")

with st.expander("판정 기준과 계산 방법"):
    ui.rules([
        ("발표 모델 선택", "대시보드와 발표에 쓰는 <code>nw_cap</code>은 2016~2026년 결과를 모두 본 뒤에 고른 "
                      "모델이라 2026년 수치는 고른 구간의 수치로 유리하게 치우칩니다(R-15 예외, DEC-39)."),
        ("KPI 판정", "사전등록 지표(G0~G7)의 판정은 사전등록 설계 그대로이며, 모델을 바꾼 것과 분리해 "
                   "기록합니다. 미달한 지표도 지우지 않고 그대로 싣습니다."),
        ("계산 방법", "모든 성과 수치는 평가 함수(M5) 하나로 계산합니다. 현금은 CD 91일물, 비용은 1배입니다."),
    ])

files = io.list_final_reports()
if not files:
    st.info("확정된 결과 없음")
    with st.container(border=True):
        ui.card_title("확정되면 여기에 표시됩니다", "C의 확정 결과가 들어오면 이 화면이 자동으로 채워집니다")
        ui.rules([
            ("KPI 판정표", "사전등록 지표 G0~G7의 값·기준·판정"),
            ("NAV 그림", "확정된 일별 순자산 추이와 비교 지수"),
            ("분석 구간 표", "구간별 평가 기준과 기간"),
        ])
        st.caption("확정 전에는 실험 중인 수치를 올리지 않습니다 (R-05).")
else:
    st.caption("확정된 reports/final/의 결과만 보여줍니다. 실험 중인 결과는 표시하지 않습니다.")

    ui.section("KPI 판정", "G0~G7 사전등록 지표")
    kpi = read_final("kpi")
    if kpi is None:
        st.write("KPI 판정 표가 아직 없습니다.")
    else:
        st.dataframe(pd.DataFrame({
            "게이트": kpi["gate"], "지표": kpi["kpi"], "값": kpi["value"],
            "기준": kpi["threshold"], "판정": kpi["verdict"],
            **({"비고": kpi["note"]} if "note" in kpi.columns else {}),
        }), hide_index=True)

    ui.section("NAV", "확정된 일별 순자산")
    nav = read_final("nav")
    if nav is None or nav.empty:
        st.write("NAV 자료가 아직 없습니다.")
    else:
        wide = nav.pivot_table(index="date", columns="series", values="nav", aggfunc="last").sort_index()
        wide = wide[sorted(wide.columns)]          # 색이 계열에 고정되도록 열 순서를 정한다
        # 계열 수가 검증된 색 수보다 많으면 색을 지정하지 않는다 (지정하면 Streamlit이 길이 불일치로 멈춘다)
        colors = list(ui.SERIES[: wide.shape[1]]) if wide.shape[1] <= len(ui.SERIES) else None
        st.line_chart(wide, color=colors, height=340)
        st.caption(f"기간: {wide.index[0]:%Y-%m-%d} ~ {wide.index[-1]:%Y-%m-%d}")

    ui.section("분석 구간", "구간별 평가 기준")
    periods = read_final("periods")
    if periods is None:
        st.write("분석 구간 표가 아직 없습니다.")
    else:
        shown = periods.copy()
        shown["start"] = shown["start"].dt.strftime("%Y-%m-%d")
        shown["end"] = shown["end"].dt.strftime("%Y-%m-%d")
        st.dataframe(shown.rename(columns={"period": "구간", "start": "시작", "end": "끝", "description": "설명"}), hide_index=True)

    known = {f"{name}.csv" for name in io.FINAL_TABLES}
    others = [name for name in files if name not in known]
    if others:
        with st.expander("그 밖의 확정 결과 파일"):
            for name in others:
                st.write(f"- {name}")

ui.end_page()
