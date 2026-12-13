"""대시보드 공통 함수 (M10, 명세서 6.11절). D 소유.

모든 페이지가 쓴다. 파일은 src/common/io.py로만 읽고, 쓰지 않는다.
DASHBOARD_DATA_ROOT를 지정하면 그 폴더의 데이터를 보여준다 (샘플 데이터 확인용).
"""

from __future__ import annotations

import html as _html
import logging
import os
import sys
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import streamlit as st
import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.common import io  # noqa: E402
from src.events import alerts as m9  # noqa: E402

KST = "Asia/Seoul"
_log = logging.getLogger("dashboard")
CANDIDATE_COUNT = 20
REPO_ROOT = io.ROOT


class AlertWindow(NamedTuple):
    base: str          # 기간 계산에 쓴 마지막 확정 거래일
    files: list[str]   # 기간 안의 경보 파일 날짜 (비거래일 포함)
    complete: bool     # 요청한 날까지 count거래일을 확정할 수 있으면 True
    later: int         # base 뒤의 경보 파일 수
    missing: tuple[str, ...] = ()  # 기간 안 달력일 중 경보 파일이 없는 날 (파일 없음 = 미수집, D-06)


def _apply_data_root() -> bool:
    """DASHBOARD_DATA_ROOT를 적용한다. 경로가 스텁 폴더 또는 그 하위면 적용하지 않고 False (6.11절)."""
    override = os.environ.get("DASHBOARD_DATA_ROOT")
    if override and any(part.lower() == io.STUB_DIR for part in Path(override).resolve().parts):
        return False
    io.ROOT = Path(override) if override else REPO_ROOT
    return True


# 화면 중립색은 테마를 "알아내지" 않는다. 글자색(currentColor)에서 파생시키므로
# Streamlit이 어떤 테마를 그리든 배경과 어긋날 수 없다. st.context.theme은 앱 최초 로드와
# 설정 메뉴에서 테마를 바꾼 직후에 값이 틀릴 수 있다고 Streamlit 문서에 명시돼 있어 믿지 않는다.
_NEUTRALS = """.stApp{
/* 글자·흐린글자는 currentColor에서 파생한다 — 어떤 테마를 그리든 배경과 어긋날 수 없다. */
--aa-text:currentColor;
--aa-strong:color-mix(in srgb,currentColor 88%,transparent);
--aa-muted:color-mix(in srgb,currentColor 68%,transparent);
--aa-bg:transparent;
/* 면·선·강조색은 Streamlit이 .stApp에 심어 주는 color-scheme을 light-dark()로 그대로 따라간다.
   설정 메뉴에서 테마를 바꿔도 즉시 맞고, 다크는 면을 더 올려야 보이므로 비율을 따로 준다. */
--aa-panel:light-dark(rgba(16,22,30,.05),rgba(255,255,255,.10));
--aa-line:light-dark(rgba(16,22,30,.18),rgba(255,255,255,.26));
--aa-line2:light-dark(rgba(16,22,30,.08),rgba(255,255,255,.14));
--aa-blue:light-dark(#2563eb,#5b8def);
--aa-red:light-dark(#c0392f,#e05260);
--aa-green:light-dark(#15795a,#3fa37a);
--aa-amber:light-dark(#8a5c06,#c9922f);
--aa-violet:light-dark(#5f57ab,#8a86c9);
--aa-blue-fg:light-dark(#1f4fbf,#9dbaf3);
--aa-red-fg:light-dark(#b4323f,#f0919a);
--aa-green-fg:light-dark(#0f6d4b,#6ec5a1);
--aa-amber-fg:light-dark(#7a5105,#dcb066);
--aa-accent-bg:color-mix(in srgb,var(--aa-blue) 14%,transparent);
--aa-accent-bg2:color-mix(in srgb,var(--aa-blue) 24%,transparent);
--aa-red-bd:color-mix(in srgb,var(--aa-red-fg) 42%,transparent);
--aa-green-bd:color-mix(in srgb,var(--aa-green-fg) 42%,transparent);
--aa-amber-bd:color-mix(in srgb,var(--aa-amber-fg) 42%,transparent);
--aa-blue-bd:color-mix(in srgb,var(--aa-blue-fg) 42%,transparent);
--aa-blue-bd2:color-mix(in srgb,var(--aa-blue-fg) 60%,transparent);
}"""


def mode() -> str | None:
    """보는 사람이 고른 테마. 알 수 없으면 None (추측하지 않는다)."""
    theme = getattr(getattr(st, "context", None), "theme", None)
    t = getattr(theme, "type", None)
    return t if t in ("light", "dark") else None


_CSS = """<style>
__AA_ROOT__
html,body,[class*="css"],.stMarkdown,.stCaption{font-family:Pretendard,"Malgun Gothic","Apple SD Gothic Neo",sans-serif}
.block-container{padding-top:2rem;max-width:1320px}
header[data-testid="stHeader"]{background:transparent;height:2.2rem}
[data-testid="stToolbar"]{right:.4rem}
.stAppDeployButton,[data-testid="stAppDeployButton"]{display:none}
[data-testid="stSidebar"],[data-testid="stSidebarNav"],[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],[data-testid="stSidebarCollapseButton"],[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarHeader"],[data-testid="stSidebarContent"]{display:none !important}
.aa-topbar{display:flex;align-items:baseline;gap:10px;padding:0 0 10px}
.aa-topbar b{color:var(--aa-text);font-size:1rem;font-weight:600}
.aa-topbar span{color:var(--aa-muted);font-size:.78rem}
a[data-testid="stPageLink-NavLink"]{border-radius:5px;padding:6px 10px;border:1px solid transparent;
justify-content:center;margin-bottom:8px}
a[data-testid="stPageLink-NavLink"]:hover{background:var(--aa-line2)}
a[data-testid="stPageLink-NavLink"] p{font-size:.9rem !important;font-weight:500 !important;
color:var(--aa-muted) !important;white-space:nowrap}
a[data-testid="stPageLink-NavLink"][aria-current] p,
a[data-testid="stPageLink-NavLink"]:has([aria-current]) p{color:var(--aa-text) !important;font-weight:600 !important}
.aa-head{border-top:1px solid var(--aa-line);border-bottom:1px solid var(--aa-line);padding:16px 0 14px;margin-bottom:4px}
.aa-head h1{font-size:1.5rem;line-height:1.3;margin:0 0 .3rem;padding:0;color:var(--aa-text);font-weight:600;letter-spacing:-.01em}
.aa-head p{color:var(--aa-muted);margin:0;font-size:.92rem;line-height:1.55}
[data-testid="stCaptionContainer"]{color:var(--aa-muted)}
.aa-meta{color:var(--aa-muted);font-size:.8rem;margin:10px 0 2px;font-variant-numeric:tabular-nums}
.aa-meta b{color:var(--aa-strong);font-weight:600}
.aa-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1px;margin:16px 0 4px;
background:var(--aa-line);border:1px solid var(--aa-line);border-radius:6px;overflow:hidden}
.aa-card{background:var(--aa-panel);padding:13px 16px 12px}
.aa-card .k{color:var(--aa-muted);font-size:.79rem;font-weight:500}
.aa-card .v{color:var(--aa-text);font-size:1.55rem;font-weight:600;line-height:1.2;margin-top:5px;font-variant-numeric:tabular-nums}
.aa-card .v small{font-size:.82rem;color:var(--aa-muted);font-weight:500;margin-left:3px}
.aa-card .d{color:var(--aa-muted);font-size:.75rem;margin-top:5px;line-height:1.45}
.aa-card.red .v{color:var(--aa-red-fg)}
div[data-testid="stMetric"]{background:var(--aa-panel) !important;border:1px solid var(--aa-line) !important;
border-radius:6px !important;padding:13px 16px 12px !important;margin-top:8px}
label[data-testid="stMetricLabel"] *{color:var(--aa-muted) !important;font-weight:500 !important;font-size:.79rem !important}
div[data-testid="stMetricValue"] *{color:var(--aa-text) !important;font-weight:600 !important;font-size:1.5rem !important;
font-variant-numeric:tabular-nums}
.aa-sec{display:flex;align-items:baseline;gap:9px;margin:26px 0 8px;flex-wrap:wrap}
.aa-sec h3{margin:0;padding:0;font-size:1.02rem;color:var(--aa-text);font-weight:600}
.aa-sec .sub{color:var(--aa-muted);font-size:.8rem}
.aa-badge{display:inline-block;padding:1px 7px;border-radius:3px;font-size:.73rem;font-weight:500;white-space:nowrap;
border:1px solid var(--aa-line);color:var(--aa-muted);background:var(--aa-line2)}
.aa-badge.red{color:var(--aa-red-fg);border-color:var(--aa-red-bd)}
.aa-badge.green{color:var(--aa-green-fg);border-color:var(--aa-green-bd)}
.aa-badge.amber{color:var(--aa-amber-fg);border-color:var(--aa-amber-bd)}
.aa-badge.blue{color:var(--aa-blue-fg);border-color:var(--aa-blue-bd)}
.aa-rules{border-top:1px solid var(--aa-line2)}
.aa-rules .r{display:grid;grid-template-columns:minmax(120px,190px) 1fr;gap:16px;padding:11px 2px;border-bottom:1px solid var(--aa-line2)}
@container (max-width:560px){.aa-rules .r{grid-template-columns:1fr;gap:4px}}
.aa-rules .r:last-child{border-bottom:none;padding-bottom:2px}
.aa-rules .r b{color:var(--aa-strong);font-size:.84rem;font-weight:600}
.aa-rules .r span{color:var(--aa-muted);font-size:.84rem;line-height:1.55}
.aa-rules .r span code{background:var(--aa-line2);border:1px solid var(--aa-line);border-radius:3px;padding:0 4px;
font-size:.8rem;color:var(--aa-strong);font-variant-numeric:tabular-nums}
.aa-tick{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin:14px 0 10px}
.aa-tick .code{font-size:1.3rem;font-weight:600;color:var(--aa-text);font-variant-numeric:tabular-nums}
.aa-quote{background:var(--aa-panel);border:1px solid var(--aa-line);border-left:2px solid var(--accent,var(--aa-blue));
border-radius:4px;padding:14px 18px;font-size:.95rem;color:var(--aa-strong);line-height:1.85;margin-bottom:8px;
white-space:pre-line}   /* M6 요약문의 줄바꿈을 그대로 살린다 (문구는 바꾸지 않는다) */
.aa-quote .lab{display:block;font-size:.76rem;color:var(--aa-muted);font-weight:500;margin-bottom:6px}
.aa-src{display:grid;grid-template-columns:26px 1fr auto;gap:14px;align-items:center;background:var(--aa-panel);
border:1px solid var(--aa-line);border-radius:4px;padding:11px 16px;margin:6px 0}
.aa-src .no{color:var(--aa-muted);font-size:.82rem;font-variant-numeric:tabular-nums}
.aa-src .t{color:var(--aa-text);font-weight:500;line-height:1.45;font-size:.92rem}
.aa-src .m{color:var(--aa-muted);font-size:.78rem;margin-top:2px;font-variant-numeric:tabular-nums}
.aa-src a{color:var(--aa-blue-fg) !important;text-decoration:none;white-space:nowrap;font-size:.84rem;
border:1px solid var(--aa-blue-bd);border-radius:4px;padding:5px 11px}
.aa-note{color:var(--aa-muted);font-size:.8rem;margin-top:4px}
[data-testid="stAlert"],[data-testid="stAlertContainer"],[data-testid="stNotification"],.stAlert{
background:var(--aa-panel) !important;border:1px solid var(--aa-line) !important;border-radius:6px !important;
box-shadow:none !important}
[data-testid="stAlert"] p,[data-testid="stAlertContainer"] p,.stAlert p{color:var(--aa-muted) !important;
font-size:.88rem !important}
[data-testid="stAlert"] svg,[data-testid="stAlertContainer"] svg{fill:var(--aa-muted) !important}
.aa-go{display:inline-block;margin-top:9px;color:var(--aa-blue-fg) !important;text-decoration:none;font-size:.88rem;border:1px solid var(--aa-blue-bd);border-radius:5px;padding:6px 12px;background:var(--aa-accent-bg)}
.aa-go:hover{background:var(--aa-accent-bg2)}
.aa-split{margin:10px 0 2px}
.aa-split .track{display:flex;gap:2px;height:14px;border-radius:3px;overflow:hidden}
.aa-split .seg{height:100%}
.aa-split .lgs{display:flex;gap:18px;flex-wrap:wrap;margin-top:9px}
.aa-split .lg{color:var(--aa-text);font-size:.85rem;display:inline-flex;align-items:center;gap:7px;
font-variant-numeric:tabular-nums}
.aa-split .lg i{width:10px;height:10px;border-radius:2px;display:inline-block}
[data-testid="stExpander"]{border:1px solid var(--aa-line);border-radius:6px;background:var(--aa-panel)}
[data-testid="stExpander"] summary{font-size:.86rem;color:var(--aa-muted)}
[data-testid="stExpander"] summary:hover{color:var(--aa-text)}
[data-testid="stVerticalBlockBorderWrapper"]:has(>div>[data-testid="stVerticalBlock"]){border-radius:8px}
div[data-testid="stVerticalBlockBorderWrapper"][style*="border"],
div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"]{background:var(--aa-panel)}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--aa-line) !important}
.aa-cardtitle{display:flex;align-items:baseline;gap:9px;margin:0 0 10px;flex-wrap:wrap}
.aa-cardtitle b{font-size:.95rem;color:var(--aa-text);font-weight:600}
.aa-cardtitle span{color:var(--aa-muted);font-size:.78rem}
[data-testid="stDataFrame"]{border:1px solid var(--aa-line);border-radius:6px}
[data-testid="stElementToolbar"]{display:none}
[role="radiogroup"]{gap:6px}
[role="radiogroup"] label{background:var(--aa-line2);border:1px solid var(--aa-line);border-radius:5px;
padding:3px 11px;margin:0 !important}
[role="radiogroup"] label > div:first-child,
[role="radiogroup"] [data-baseweb="radio"] > div:first-child{display:none}
[role="radiogroup"] label p{font-size:.84rem !important;color:var(--aa-muted) !important}
[role="radiogroup"] label:has(input:checked){border-color:var(--aa-blue-bd2);background:var(--aa-accent-bg2)}
[role="radiogroup"] label:has(input:checked) p{color:var(--aa-text) !important;font-weight:600 !important}
[data-baseweb="select"] > div{background:var(--aa-panel) !important;border-color:var(--aa-line) !important}
</style>"""


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def esc(value) -> str:
    return _html.escape(str(value))


def badge(text: str, kind: str = "blue") -> str:
    return f'<span class="aa-badge {kind}">{esc(text)}</span>'


def cards(items: list[tuple]) -> None:
    """[(제목, 값, 단위, 설명, 색)] 카드 줄. 색은 red만 값 색을 바꾸고 나머지는 같다."""
    body = "".join(
        f'<div class="aa-card{" red" if accent == "red" else ""}"><div class="k">{esc(k)}</div>'
        f'<div class="v">{esc(v)}<small>{esc(unit)}</small></div><div class="d">{esc(d)}</div></div>'
        for k, v, unit, d, accent in items)
    html(f'<div class="aa-cards">{body}</div>')


def section(title: str, sub: str = "", tag: str = "") -> None:
    html(f'<div class="aa-sec"><h3>{esc(title)}</h3>{tag}<span class="sub">{esc(sub)}</span></div>')


def card_title(title: str, sub: str = "", tag: str = "") -> None:
    """카드(st.container(border=True)) 안의 제목 줄."""
    html(f'<div class="aa-cardtitle"><b>{esc(title)}</b>{tag}<span>{esc(sub)}</span></div>')


def rules(items: list[tuple[str, str]]) -> None:
    """[(항목, 설명)] 규칙 표. 설명의 <code>는 그대로 쓴다 (호출부가 esc한 값만 넣는다)."""
    body = "".join(f'<div class="r"><b>{esc(k)}</b><span>{v}</span></div>' for k, v in items)
    html(f'<div class="aa-rules">{body}</div>')


def pct(value: float, digits: int = 1) -> str:
    """확률·비중 표기를 화면마다 같게 한다 (6.11절)."""
    return f"{float(value) * 100:.{digits}f}%"


# 어두운 바탕(#0e1116)에서 색각 검증을 통과한 계열 색(파랑·주황·청록·노랑 순서 고정).
# 계열이 이 수보다 많으면 색을 지정하지 않고 기본값에 맡긴다.
# 계열색 네 개. 라이트는 같은 색상을 선형광 0.62배로 어둡게 한 값이라 색상 구분 구조가 같다.
#   다크  (#0e1116 바탕) 최저 대비 4.87:1, 최저 ΔE 명시야 33.9 / 2색형(녹) 12.6 / (적) 24.2
#   라이트(#eef1f5 바탕) 최저 대비 4.01:1, 최저 ΔE 명시야 28.9 / 2색형(녹) 10.7 / (적) 20.6
SERIES_BY_MODE = {"dark": ("#3987e5", "#d95926", "#199e70", "#c98500"),
                  "light": ("#2c6cb9", "#af461d", "#127f59", "#a26a00")}
SERIES = SERIES_BY_MODE["dark"]          # 길이만 쓰는 곳을 위해 남겨 둔다
C_RISK = "#d03b3b"   # 양쪽 테마에서 대비를 만족하는 빨강 하나를 쓴다


def series_colors() -> tuple[str, ...]:
    """테마에 맞춘 계열색 네 개. 테마를 모르면 라이트(어두운) 쪽을 쓴다."""
    return SERIES_BY_MODE[mode() or "light"]


def series1() -> str:
    """단일 계열 차트(막대·선)의 기본색."""
    return series_colors()[0]


# 차트 색은 vega 스펙에 값으로 박히므로 서버에서 고른다. 테마를 모를 때는
# 어느 배경에서도 읽히는 중립값을 쓴다 (추측해서 반대로 찍지 않는다).
_CHART = {
    "light": dict(ink="#272f3a", muted="#4d5765", grid="#dde2ea", rest="#c3cbd6"),
    "dark": dict(ink="#c3c2b7", muted="#898781", grid="#242a33", rest="#333b47"),
    None: dict(ink="#6f757f", muted="#7f8692", grid="#8b909a40", rest="#9aa1ad"),
}


def rest_color() -> str:
    """막대의 '나머지' 몫 색 (현금 비중 등). CSS 변수라 테마를 따라간다."""
    return "var(--aa-line)"


def _chart_colors() -> tuple[str, str, str, str]:
    """(글자, 흐린 글자, 격자, 나머지 막대) — 테마를 모르면 중립값."""
    c = _CHART[mode()]
    return c["ink"], c["muted"], c["grid"], c["rest"]


def _theme(chart):
    ink, muted, _grid, _rest = _chart_colors()
    return (chart.configure_view(stroke=None, fill=None)
            .configure(background="transparent", font='Pretendard, "Malgun Gothic", sans-serif')
            .configure_axis(domain=False, tickSize=0, grid=False, labelColor=muted, titleColor=muted,
                            labelFontSize=12, labelPadding=8)
            .configure_legend(labelColor=ink, titleColor=muted, labelFontSize=12, symbolType="stroke",
                              symbolStrokeWidth=3, orient="top", direction="horizontal", offset=6))


def risk_chart(labels, values) -> None:
    """급락 확률 상위 종목 가로 막대. values는 0~100. 값은 막대 밖에 직접 적는다."""
    import altair as alt
    ink, muted, grid, rest = _chart_colors()
    df = pd.DataFrame({"종목": list(labels), "급락 확률": [float(v) for v in values]})
    base = alt.Chart(df).encode(
        y=alt.Y("종목:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, labelFontSize=13)),
        x=alt.X("급락 확률:Q", title=None, scale=alt.Scale(domain=[0, max(112.0, float(df["급락 확률"].max()) * 1.12)]),
                axis=alt.Axis(labels=False, grid=False)),
        tooltip=[alt.Tooltip("종목:N"), alt.Tooltip("급락 확률:Q", format=".1f")])
    bars = base.mark_bar(height=11, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=C_RISK)
    text = base.mark_text(align="left", dx=8, color=ink, fontSize=12).encode(
        text=alt.Text("급락 확률:Q", format=".1f"))
    st.altair_chart(_theme((bars + text).properties(height=alt.Step(30))), use_container_width=True)


def count_chart(labels, values, unit: str = "건") -> None:
    """항목별 건수 가로 막대. 값은 막대 밖에 직접 적는다."""
    import altair as alt
    ink, muted, grid, rest = _chart_colors()
    df = pd.DataFrame({"항목": list(labels), "건수": [int(v) for v in values]})
    base = alt.Chart(df).encode(
        y=alt.Y("항목:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)),
        x=alt.X("건수:Q", title=None, axis=alt.Axis(labels=False, grid=False),
                scale=alt.Scale(domain=[0, max(1, int(df["건수"].max()) ) * 1.18])),
        tooltip=[alt.Tooltip("항목:N"), alt.Tooltip("건수:Q")])
    bars = base.mark_bar(height=11, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=series1())
    text = base.mark_text(align="left", dx=8, color=ink, fontSize=12).encode(
        text=alt.Text("label:N")).transform_calculate(label=f'datum.건수 + "{unit}"')
    st.altair_chart(_theme((bars + text).properties(height=alt.Step(30))), use_container_width=True)


def prob_distribution(probs, cut: float | None) -> None:
    """분석 종목 전체의 급락 확률 분포. cut(0~100)은 경보 컷 선으로 표시한다.

    구간은 직접 나눈다. 막대 높이의 최댓값을 알아야 위쪽에 여백을 만들 수 있고,
    그래야 '경보 컷' 라벨이 막대에 가리지 않는다.
    """
    import altair as alt
    import numpy as np
    ink, muted, grid, rest = _chart_colors()
    values = np.asarray([float(p) * 100 for p in probs], dtype=float)
    if values.size == 0:
        return
    low, high = float(values.min()), float(values.max())
    if high <= low:
        high = low + 1.0
    # 구간을 너무 잘게 쪼개면 막대가 실처럼 보인다. 종목 수에 맞춰 8~24구간으로 묶는다.
    bins = max(8, min(24, int(round(values.size ** 0.5))))
    step = (high - low) / bins
    edges = np.linspace(low, high, bins + 1)
    counts, edges = np.histogram(values, bins=edges)
    # 막대 사이를 조금 띄운다. 붙여 두면 하나의 띠처럼 보인다.
    frame = pd.DataFrame({"x0": edges[:-1], "x1": edges[:-1] + step * 0.86, "n": counts})
    tallest = int(counts.max()) or 1
    # 컷 선이 있으면 라벨이 앉을 자리를 위에 비워 둔다
    headroom = tallest * (1.32 if cut is not None else 1.04)
    hist = alt.Chart(frame).mark_bar(color=series1()).encode(
        x=alt.X("x0:Q", title="급락 확률 (%)", axis=alt.Axis(labels=True, grid=False)),
        x2="x1:Q",
        y=alt.Y("n:Q", title=None, scale=alt.Scale(domain=[0, headroom], nice=False),
                axis=alt.Axis(grid=True, gridColor=grid, tickCount=4, tickMinStep=1, format="d")),
        tooltip=[alt.Tooltip("n:Q", title="종목 수")])
    layers = [hist]
    if cut is not None:
        right_edge = cut > (low + high) / 2        # 컷이 오른쪽에 있으면 라벨을 왼쪽으로 뒤집는다
        line = alt.Chart(pd.DataFrame({"x": [cut]})).mark_rule(color=C_RISK, strokeWidth=2).encode(x="x:Q")
        label = alt.Chart(pd.DataFrame({"x": [cut], "t": [f"경보 컷 {cut:.1f}%"]})).mark_text(
            align="right" if right_edge else "left", dx=-7 if right_edge else 7,
            color=C_RISK, fontSize=12, baseline="middle").encode(
            x="x:Q", y=alt.value(14), text="t:N")
        layers += [line, label]
    st.altair_chart(_theme(alt.layer(*layers).properties(height=190)), use_container_width=True)


def index_chart(index: pd.DataFrame, latest: str, months: int = 6) -> None:
    """신호일까지의 코스피 200 지수 흐름. 신호일 이후 값은 그리지 않는다 (4.2절)."""
    import altair as alt
    ink, muted, grid, rest = _chart_colors()
    bm = index[index["index_code"] == "KOSPI200"][["date", "close"]].sort_values("date")
    end = pd.Timestamp(latest)
    bm = bm[(bm["date"] <= end) & (bm["date"] >= end - pd.DateOffset(months=months))]
    if bm.empty:
        st.write("지수 자료가 없습니다.")
        return
    line = alt.Chart(bm).mark_line(color=series1(), strokeWidth=2).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%-m월", tickCount=months, grid=False)),
        y=alt.Y("close:Q", title=None, scale=alt.Scale(zero=False),
                axis=alt.Axis(grid=True, gridColor=grid, tickCount=4)),
        tooltip=[alt.Tooltip("date:T", title="날짜", format="%Y-%m-%d"),
                 alt.Tooltip("close:Q", title="종가", format=",.2f")])
    last = bm.iloc[[-1]]
    dot = alt.Chart(last).mark_point(color=series1(), filled=True, size=70).encode(x="date:T", y="close:Q")
    label = alt.Chart(last).mark_text(align="right", dx=-10, dy=-12, color=ink, fontSize=12).encode(
        x="date:T", y="close:Q", text=alt.Text("close:Q", format=",.2f"))
    st.altair_chart(_theme((line + dot + label).properties(height=190)), use_container_width=True)


def nav_decimate(nav: pd.DataFrame, target: int = 1400) -> pd.DataFrame:
    """긴 NAV를 그림용으로 솎는다. 계열마다 구간 최솟값·최댓값과 양 끝을 반드시 남기므로
    낙폭 골짜기와 고점이 사라지지 않는다. 값은 파일에 있는 그대로이고 새로 계산하지 않는다 (R-05)."""
    if len(nav) <= target:
        return nav
    per = max(2, target // max(1, nav["series"].nunique()))
    kept = []
    for _, part in nav.groupby("series", sort=False):
        part = part.sort_values("date")
        step = max(1, len(part) // max(1, per // 2))
        bucket = pd.Series(range(len(part)), index=part.index) // step
        idx = set(part.groupby(bucket)["nav"].idxmin()) | set(part.groupby(bucket)["nav"].idxmax())
        idx |= {part.index[0], part.index[-1]}
        kept.append(part.loc[sorted(idx)])
    return pd.concat(kept).sort_values(["series", "date"])


def nav_chart(nav: pd.DataFrame, height: int = 340) -> int:
    """일별 NAV 선 그림. 점마다 툴팁을 달지 않아 10년 구간에서도 끊기지 않는다.
    돌려주는 값은 실제로 그린 점의 개수다."""
    import altair as alt
    ink, muted, grid, rest = _chart_colors()
    data = nav_decimate(nav)
    names = sorted(data["series"].unique())
    palette = series_colors()
    colors = list(palette[: len(names)]) if len(names) <= len(palette) else None
    line = alt.Chart(data).mark_line(strokeWidth=1.6, clip=True).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False)),
        y=alt.Y("nav:Q", title=None, scale=alt.Scale(zero=False),
                axis=alt.Axis(grid=True, gridColor=grid, gridOpacity=1)),
        color=(alt.Color("series:N", title=None, sort=names,
                         scale=alt.Scale(domain=names, range=colors) if colors else alt.Undefined)),
    )
    st.altair_chart(_theme(line.properties(height=height)), use_container_width=True)
    return len(data)


def table_height(rows: int, cap: int = 330) -> int:
    """표 높이를 내용에 맞춘다. 고정 높이는 행이 적을 때 빈 줄만 길게 남는다."""
    return min(cap, 60 + 35 * max(int(rows), 1))


def evidence_link(tickers, selected, names: dict) -> None:
    """표에서 고른 종목의 근거 화면으로 가는 링크. 고르지 않았으면 안내만 둔다."""
    rows = []
    try:
        rows = list(selected.selection["rows"])
    except (KeyError, AttributeError, TypeError):  # 선택 기능을 쓸 수 없는 환경에서는 안내만 남긴다
        rows = []
    if not rows:
        st.caption("표에서 종목을 클릭하면 그 종목의 공시·뉴스 근거로 갑니다.")
        return
    ticker = str(list(tickers)[rows[0]])
    html(f'<a class="aa-go" href="evidence?ticker={esc(ticker)}">'
         f'{esc(ticker_label(ticker, names))} 근거 보기 →</a>')


def split_bar(parts: list[tuple[str, float, str]]) -> None:
    """부분-전체 한 줄 막대. parts = [(이름, 0~1 비중, 색)]. 칸 사이는 2px 띄우고 값을 직접 적는다."""
    cells = "".join(
        f'<div class="seg" style="flex:{max(w, 0.001)};background:{c}"></div>' for _, w, c in parts if w > 0)
    legend = "".join(f'<span class="lg"><i style="background:{c}"></i>{esc(n)} {pct(w)}</span>'
                     for n, w, c in parts if w > 0)
    html(f'<div class="aa-split"><div class="track">{cells}</div><div class="lgs">{legend}</div></div>')


NAV = [("Home.py", "개요"), ("pages/1_weekly_signals.py", "이번 주 신호"),
       ("pages/2_alerts.py", "주중 경보"), ("pages/3_evidence.py", "근거"),
       ("pages/4_performance.py", "성과"), ("pages/5_forward_test.py", "forward test")]


def _nav() -> None:
    """상단 가로 메뉴. 사이드바는 숨기고 파일명·주소는 그대로 둔다."""
    html('<div class="aa-topbar"><b>AutoAdvisor</b><span>급락 위험 경보 · 공시 근거</span></div>')
    cols = st.columns(len(NAV) + 2)
    for col, (path, label) in zip(cols, NAV):
        with col:
            try:
                st.page_link(str(REPO / "app" / path), label=label)
            except st.errors.StreamlitAPIException:  # 멀티페이지가 아니면 기본 사이드바 메뉴를 되살린다
                html('<style>[data-testid="stSidebar"],[data-testid="stSidebarNav"]{display:block !important}</style>')
                return


def start_page(title: str, subtitle: str = "") -> str | None:
    """페이지 상단을 그리고 최신 신호일을 돌려준다. 신호가 없으면 None."""
    allowed = _apply_data_root()
    st.set_page_config(page_title=f"{title} · AutoAdvisor", layout="wide",
                       initial_sidebar_state="collapsed")
    html(_CSS.replace("__AA_ROOT__", _NEUTRALS))
    _nav()
    html(f'<div class="aa-head"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>')
    if not allowed:
        st.error("스텁 데이터는 대시보드에 표시하지 않습니다. DASHBOARD_DATA_ROOT를 확인하세요.")
        end_page()
        st.stop()
    latest = latest_signal_date()
    if latest is None:
        st.caption("최신 신호일: 없음")
    else:
        st.caption(f"최신 신호일: {latest} · 파일 생성 시각: {_kst(io.file_mtime('signals', latest))} KST")
    return latest


def end_page() -> None:
    st.divider()
    st.caption(io.DISCLAIMER)


def latest_signal_date() -> str | None:
    dates = io.list_dates("signals")
    return dates[-1] if dates else None


def read(name: str, date: str | None = None) -> pd.DataFrame | None:
    """테이블을 읽는다. 파일이 없거나 읽기·스키마 검사에 실패하면 None (실패는 화면에 표시한다)."""
    mtime = io.file_mtime(name, date)
    if mtime is None:
        return None
    try:
        return _read_table(str(io.ROOT), name, date, mtime)
    except Exception as exc:  # 부분 파일 등 어떤 읽기 오류든 페이지를 멈추지 않는다
        _log.exception("%s %s 읽기 실패", name, date)  # 예외 문장(로컬 경로 등)은 화면에 쓰지 않는다
        where = f"({date})" if date else ""
        st.error(f"{name} 파일{where}을 읽지 못해 표시하지 않습니다 ({type(exc).__name__}).")
        return None


def read_evidence(date: str) -> list[dict]:
    mtime = io.file_mtime("evidence", date)
    if mtime is None:
        return []
    try:
        return _read_evidence(str(io.ROOT), date, mtime)
    except Exception as exc:  # 부분 파일 등 어떤 읽기 오류든 페이지를 멈추지 않는다
        _log.exception("evidence %s 읽기 실패", date)
        st.error(f"evidence 파일({date})을 읽지 못해 표시하지 않습니다 ({type(exc).__name__}).")
        return []


# 파일 수정 시각을 인자로 받아, 파일이 바뀌면 다시 읽는다 (6.11절)
@st.cache_data(show_spinner=False)
def _read_table(root: str, name: str, date: str | None, mtime: float) -> pd.DataFrame:
    return io.read_table(name, date=date)


@st.cache_data(show_spinner=False)
def _read_evidence(root: str, date: str, mtime: float) -> list[dict]:
    return io.read_evidence(date)


@st.cache_data(show_spinner=False)
def trigger_names() -> dict[str, str]:
    """부록 1 events.triggers의 {T1: name}."""
    with open(REPO / "configs" / "prereg.yaml", encoding="utf-8") as f:
        triggers = yaml.safe_load(f)["events"]["triggers"]
    return {code: rule["name"] for code, rule in triggers.items()}


def ticker_names() -> dict[str, str]:
    """{종목코드: 종목명} (tickers 표, KRX 공개 정보). 파일이 없거나 읽지 못하면 빈 dict라 코드만 보인다."""
    tickers = read("tickers")
    if tickers is None or tickers.empty:
        return {}
    return {str(t): str(n) for t, n in zip(tickers["ticker"], tickers["name"]) if pd.notna(n) and str(n).strip()}


def ticker_label(ticker: str, names: dict[str, str]) -> str:
    """"종목명 (종목코드)". 이름을 모르면 코드만."""
    name = names.get(str(ticker))
    return f"{name} ({ticker})" if name else str(ticker)


def ticker_labels(tickers: pd.Series, names: dict[str, str]) -> pd.Series:
    return tickers.map(lambda t: ticker_label(t, names))


@st.cache_data(show_spinner=False)
def cooldown_days() -> int:
    with open(REPO / "configs" / "prereg.yaml", encoding="utf-8") as f:
        return int(yaml.safe_load(f)["events"]["cooldown_trading_days"])


def alert_window(count: int, until: str | None = None) -> AlertWindow | None:
    """until까지 최근 count거래일 범위에 든 경보 파일을 찾는다. index를 읽지 못하면 None.

    거래일은 코스피 200 종가가 있는 날이다 (Q-14). 확정된 거래일로만 세고 추정하지 않는다.
    until을 주지 않으면 마지막 확정 거래일이 기준이다.
    """
    index = read("index")
    if index is None or index.empty:
        return None
    days = sorted(index["date"].dt.strftime("%Y-%m-%d").unique())
    files = io.list_dates("alerts")
    end = until or days[-1]
    known = [d for d in days if d <= end]
    base = known[-1] if known else days[0]
    later = sum(d > base for d in files)
    if end > days[-1] or len(known) < count:
        return AlertWindow(base, [], False, later)
    start = known[-count]
    calendar = pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")
    have = set(files)
    missing = tuple(d for d in calendar if d not in have)
    return AlertWindow(base, [d for d in files if start <= d <= end], True, later, missing)


def alert_gap_warning(window: AlertWindow, read_all: bool) -> str | None:
    """경보가 빠졌을 수 있으면 경고 문구. 파일이 없는 날이 있거나 읽지 못한 파일이 있으면 0건으로 보지 않는다."""
    gaps = []
    if window.missing:
        days = ", ".join(window.missing[:5]) + (f" 외 {len(window.missing) - 5}일" if len(window.missing) > 5 else "")
        gaps.append(f"경보 파일이 없는 날 {len(window.missing)}일({days})")
    if not read_all:
        gaps.append("읽지 못한 경보 파일")
    if not gaps:
        return None
    return f"미수집: {', '.join(gaps)}이 있어 경보가 빠졌을 수 있습니다. 확정 경보 0건으로 보지 않습니다."


def load_alerts(days: list[str]) -> tuple[pd.DataFrame | None, bool]:
    """(합친 경보, 모든 파일을 읽었는지)."""
    loaded = [read("alerts", d) for d in days]
    frames = [df for df in loaded if df is not None and not df.empty]
    return (pd.concat(frames, ignore_index=True) if frames else None), all(df is not None for df in loaded)


def m9_cooldown(signal_date: str) -> set[str] | None:
    """M9 `cooldown_at`: 신호일 t의 다음 거래일에 신규 진입이 금지된 종목 (6.10절).

    경보를 확정할 수 없으면 정해진 문구로 오류를 표시하고 None을 돌려준다. 예외 문장에는 로컬 경로가 들어갈 수
    있어 화면에 쓰지 않고 서버 로그에만 남긴다 (Q-16, 클라우드 배포).
    """
    try:
        return m9.cooldown_at(signal_date)
    except m9.AlertsNotStarted:
        st.error("경보 파일이 아직 하나도 없습니다. 일간 경보(M9)를 먼저 실행해야 합니다.")
    except m9.AlertsNotCollected:
        st.error(f"{signal_date}까지 쿨다운 계산에 필요한 날짜 중 경보 파일이 없는 날이 있습니다 (미수집). "
                 "일간 경보를 먼저 실행해야 합니다.")
    except Exception as exc:  # 손상된 파일 등 어떤 오류든 페이지를 멈추지 않는다
        _log.exception("M9 cooldown_at(%s) 실패", signal_date)
        st.error(f"M9 쿨다운을 계산하지 못했습니다 ({type(exc).__name__}).")
    return None


def entry_candidates(signals: pd.DataFrame, cooldown: set[str]) -> pd.DataFrame:
    """crash_flag = 0이고 M9 쿨다운이 아닌 종목을 rank 오름차순으로 20개 (2.2절).

    rank가 같으면 종목코드 오름차순이다 (M6 m6_step과 같은 기준).
    """
    keep = (signals["crash_flag"] == 0) & ~signals["ticker"].isin(cooldown)
    return signals[keep].sort_values(["rank", "ticker"]).head(CANDIDATE_COUNT)


def _kst(timestamp: float) -> str:
    return pd.Timestamp(timestamp, unit="s", tz="UTC").tz_convert(KST).strftime("%Y-%m-%d %H:%M")
