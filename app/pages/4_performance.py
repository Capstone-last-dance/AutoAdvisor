"""성과 페이지. reports/final/의 확정 결과만 쓴다 (6.11절, D-09).

성과 요약(summary.csv), KPI 판정 표(kpi.csv), NAV 그림(nav.csv), 분석 구간 표(periods.csv)를
보여준다. 형식은 io.FINAL_TABLES. 파일이 하나도 없으면 '확정된 결과 없음'만 표시한다.

수치는 모두 C가 M5로 낸 값을 그대로 읽어 표시하기만 한다. 이 화면에서 다시 계산하지 않는다 (R-05).
"""

import logging

import pandas as pd
import streamlit as st

import dashboard as ui
from src.common import io

_log = logging.getLogger("dashboard")

# summary.csv의 코드 → 화면 이름. nav.csv의 series 이름과 같게 둬서 표와 그림이 서로 읽힌다.
STRATEGY_NAMES = {
    "nw_cap": "nw_cap (발표 모델·탐색)",
    "ew_kospi": "동일가중 코스피",
    "kospi": "코스피 종합",
    "kospi_cash_mix": "코스피 종합+현금 (같은 비중)",
}
SEGMENT_NAMES = {"2016_2025": "2016~2025", "2026": "2026", "chained": "전체 (이어서)"}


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


def summary_frame(rows: pd.DataFrame, segment: str) -> pd.DataFrame:
    """한 구간의 판별 지표 표. 읽은 값을 표기만 맞춰 보여준다 (다시 계산하지 않는다)."""
    part = rows[rows["segment"] == segment].copy()
    if part.empty:
        return part
    keys = list(STRATEGY_NAMES)
    part["_order"] = [keys.index(s) if s in keys else len(keys) for s in part["strategy"]]
    part = part.sort_values(["_order", "strategy"])
    return pd.DataFrame({
        "판": [STRATEGY_NAMES.get(s, s) for s in part["strategy"]],
        "누적 수익률": [ui.pct(v, 1) for v in part["cumulative_return"]],
        "CAGR": [ui.pct(v, 2) for v in part["cagr"]],
        "최대 낙폭": [ui.pct(v, 2) for v in part["mdd"]],
        "샤프": [f"{float(v):.2f}" for v in part["sharpe"]],
    })


ui.start_page("성과", "확정된 결과만 보여줍니다. 판정 기준은 2026년 11월 9일 사전등록으로 고정했습니다.")

st.caption("발표 모델 nw_cap은 2016~2026년 결과를 **보고 나서** 고른 모델입니다. "
           "결과를 보기 전에 정한 규칙으로 고른 모델(T7-80-RL)은 아직 reports/final의 확정 자료"
           "(성과 요약·NAV)에 들어 있지 않아 이 화면에는 표시되지 않습니다.")

with st.expander("판정 기준과 계산 방법"):
    ui.rules([
        ("발표 모델 선택", "대시보드와 발표에 쓰는 <code>nw_cap</code>은 2016~2026년 결과를 모두 본 뒤에 고른 "
                      "모델이라 2026년 수치는 고른 구간의 수치로 유리하게 치우칩니다(R-15 예외, DEC-39)."),
        ("KPI 판정", "G0~G5·G7의 판정은 사전등록 설계 그대로이며, 모델을 바꾼 것과 분리해 기록합니다. "
                   "미달한 지표도 지우지 않고 그대로 싣습니다."),
        ("G6은 변경 실험", "표의 G6은 PM이 승인한 주간 리밸런싱 변경 실험이고 보고 전용입니다. "
                       "원 명세의 일별·5거래일·20거래일 간격 G6은 평가하지 않았으며, 주간 수치를 그 "
                       "사전등록 결과로 해석할 수 없습니다."),
        ("계산 방법", "성과 수치는 평가 함수(M5) 하나로 계산하지만 적용 기준은 구역마다 다릅니다. "
                   "성과 요약·NAV의 발표 모델 <code>nw_cap</code>은 현금 CD 91일물·비용 1배이고, "
                   "비교 기준 세 판에는 거래비용을 부과하지 않았습니다. G4 공식 판정은 사전등록대로 "
                   "코스피 200 기준이며(코스피 종합은 비고의 보조 비교), G6은 현금 수익 0으로 두고 "
                   "비용 전후를 비교합니다."),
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

    # 요약이 아직 없으면 이 구역을 통째로 건너뛴다 (없다는 안내도 띄우지 않는다).
    # summary는 C의 PR #134에서 들어오는 표라, io 스키마에 아직 없으면 읽지 않는다.
    summary = read_final("summary") if "summary" in io.FINAL_TABLES else None
    if summary is not None and not summary.empty:
        ui.section("성과 요약", "발표 모델 nw_cap과 비교 기준")
        with st.container(border=True):
            head = summary[(summary["segment"] == "chained") & (summary["strategy"] == "nw_cap")]
            if not head.empty:
                row = head.iloc[0]
                ui.card_title("nw_cap · 전체 구간", "2016~2025와 2026을 이어서 계산")
                tiles = st.columns(4)
                tiles[0].metric("누적 수익률", ui.pct(row["cumulative_return"], 1))
                tiles[1].metric("CAGR", ui.pct(row["cagr"], 2))
                tiles[2].metric("최대 낙폭", ui.pct(row["mdd"], 2))
                tiles[3].metric("샤프", f"{float(row['sharpe']):.2f}")
            chained = summary_frame(summary, "chained")
            if not chained.empty:
                st.dataframe(chained, hide_index=True)
            st.caption("'코스피 종합+현금'은 nw_cap과 평균 주식 비중을 같게 맞춘 판입니다. "
                       "낮은 주식 비중만으로 나온 결과인지 가려 보려고 함께 싣습니다.")
        shown = [(seg, summary_frame(summary, seg)) for seg in ("2016_2025", "2026")]
        if any(not part.empty for _, part in shown):
            with st.expander("구간을 나눠 보기"):
                for seg, part in shown:
                    if part.empty:
                        continue
                    st.markdown(f"**{SEGMENT_NAMES.get(seg, seg)}**")
                    st.dataframe(part, hide_index=True)

    ui.section("KPI 판정", "사전등록 지표 G0~G5·G7과 변경 실험 G6")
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
