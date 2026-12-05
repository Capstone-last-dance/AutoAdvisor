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


_CSS = """<style>
:root{--aa-bg:#0b1220;--aa-panel:#111a2e;--aa-panel2:#162238;--aa-line:#22304b;--aa-text:#e7eef9;
--aa-muted:#8b9bb8;--aa-blue:#4f8cff;--aa-red:#ff5d6c;--aa-green:#2fd5a2;--aa-amber:#ffb547;--aa-violet:#a78bfa}
html,body,[class*="css"],.stMarkdown,.stCaption{font-family:Pretendard,"Malgun Gothic","Apple SD Gothic Neo",sans-serif}
.block-container{padding-top:1.6rem;max-width:1320px}
header[data-testid="stHeader"]{background:transparent}
.stAppDeployButton,[data-testid="stAppDeployButton"]{display:none}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f1a33 0%,#0b1220 70%);border-right:1px solid var(--aa-line)}
[data-testid="stSidebarNav"] a span{font-weight:600;letter-spacing:.01em}
.aa-brand{display:flex;align-items:center;gap:10px;padding:4px 2px 14px;border-bottom:1px solid var(--aa-line);margin-bottom:6px}
.aa-logo{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;font-weight:900;color:#fff;
background:linear-gradient(135deg,#4f8cff,#a78bfa);box-shadow:0 6px 18px rgba(79,140,255,.35)}
.aa-brand b{display:block;color:var(--aa-text);font-size:1.02rem}
.aa-brand span{color:var(--aa-muted);font-size:.74rem}
.aa-hero{position:relative;border:1px solid var(--aa-line);border-radius:20px;padding:22px 28px 20px;margin-bottom:6px;overflow:hidden;
background:radial-gradient(900px 260px at 0% 0%,rgba(79,140,255,.22),transparent 60%),
radial-gradient(700px 240px at 100% 0%,rgba(167,139,250,.16),transparent 60%),linear-gradient(135deg,#111a2e,#0d1526)}
.aa-hero .eyebrow{font-size:.74rem;letter-spacing:.18em;color:#9cc0ff;font-weight:800;text-transform:uppercase}
.aa-hero h1{font-size:2.05rem;line-height:1.25;margin:.25rem 0 .35rem;padding:0;color:var(--aa-text);font-weight:800}
.aa-hero p{color:var(--aa-muted);margin:0;font-size:.98rem}
[data-testid="stCaptionContainer"]{color:var(--aa-muted)}
.aa-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:14px 0 8px}
.aa-card{position:relative;background:linear-gradient(180deg,var(--aa-panel2),var(--aa-panel));border:1px solid var(--aa-line);
border-radius:16px;padding:16px 18px 14px;overflow:hidden}
.aa-card::before{content:"";position:absolute;left:0;top:0;right:0;height:3px;background:var(--accent,var(--aa-blue))}
.aa-card .k{color:var(--aa-muted);font-size:.84rem;font-weight:600}
.aa-card .v{color:var(--aa-text);font-size:2.15rem;font-weight:800;line-height:1.15;margin-top:6px;font-variant-numeric:tabular-nums}
.aa-card .v small{font-size:.95rem;color:var(--aa-muted);font-weight:600;margin-left:4px}
.aa-card .d{color:var(--aa-muted);font-size:.78rem;margin-top:6px}
div[data-testid="stMetric"]{position:relative !important;background:linear-gradient(180deg,#162238,#111a2e) !important;
border:1px solid #22304b !important;border-radius:16px !important;padding:16px 18px 14px !important;overflow:hidden !important;margin-top:10px}
div[data-testid="stMetric"]::before{content:"";position:absolute;left:0;top:0;right:0;height:3px;background:var(--accent,#4f8cff)}
div[data-testid="stColumn"]:nth-child(1) div[data-testid="stMetric"]{--accent:#ff5d6c}
div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"]{--accent:#ffb547}
div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"]{--accent:#2fd5a2}
div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"]{--accent:#4f8cff}
label[data-testid="stMetricLabel"] *{color:#8b9bb8 !important;font-weight:600 !important;font-size:.86rem !important}
div[data-testid="stMetricValue"] *{color:#e7eef9 !important;font-weight:800 !important;font-size:2.0rem !important}
.aa-sec{display:flex;align-items:center;gap:10px;margin:26px 0 10px}
.aa-sec h3{margin:0;padding:0;font-size:1.22rem;color:var(--aa-text);font-weight:800}
.aa-sec .sub{color:var(--aa-muted);font-size:.85rem}
.aa-badge{display:inline-flex;align-items:center;gap:6px;padding:3px 11px;border-radius:999px;font-size:.76rem;font-weight:800;white-space:nowrap}
.aa-badge::before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor}
.aa-badge.red{background:rgba(255,93,108,.13);color:var(--aa-red);border:1px solid rgba(255,93,108,.35)}
.aa-badge.green{background:rgba(47,213,162,.12);color:var(--aa-green);border:1px solid rgba(47,213,162,.35)}
.aa-badge.amber{background:rgba(255,181,71,.12);color:var(--aa-amber);border:1px solid rgba(255,181,71,.35)}
.aa-badge.blue{background:rgba(79,140,255,.13);color:#8fb6ff;border:1px solid rgba(79,140,255,.35)}
.aa-flow{display:grid;grid-template-columns:1fr 28px 1fr 28px 1fr;gap:8px;align-items:stretch;margin:6px 0 4px}
.aa-step{background:var(--aa-panel);border:1px solid var(--aa-line);border-radius:14px;padding:14px 16px}
.aa-step .n{font-size:.72rem;color:var(--aa-blue);font-weight:800;letter-spacing:.12em}
.aa-step b{display:block;color:var(--aa-text);font-size:1.02rem;margin:4px 0 2px}
.aa-step span{color:var(--aa-muted);font-size:.82rem}
.aa-arrow{display:grid;place-items:center;color:#5d7bb3;font-size:1.3rem;font-weight:900}
.aa-risk{background:var(--aa-panel);border:1px solid var(--aa-line);border-radius:16px;padding:8px 18px}
.aa-risk .row{display:grid;grid-template-columns:28px minmax(120px,240px) 1fr 64px;gap:12px;align-items:center;padding:9px 0;border-bottom:1px solid rgba(34,48,75,.6)}
.aa-risk .row:last-child{border-bottom:none}
.aa-risk .i{color:var(--aa-muted);font-weight:800;font-size:.85rem}
.aa-risk .c{color:var(--aa-text);font-weight:800;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.aa-risk .bar{height:9px;border-radius:9px;background:#1b2741;overflow:hidden}
.aa-risk .bar i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#ff8a5d,#ff5d6c)}
.aa-risk .p{color:var(--aa-red);font-weight:800;text-align:right;font-variant-numeric:tabular-nums}
.aa-tick{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:6px 0 12px}
.aa-tick .code{font-size:2rem;font-weight:900;color:var(--aa-text);letter-spacing:.02em;font-variant-numeric:tabular-nums}
.aa-quote{background:linear-gradient(180deg,var(--aa-panel2),var(--aa-panel));border:1px solid var(--aa-line);border-left:4px solid var(--accent,var(--aa-blue));
border-radius:14px;padding:16px 20px;font-size:1.06rem;color:var(--aa-text);line-height:1.75;margin-bottom:10px}
.aa-quote .lab{display:block;font-size:.74rem;color:var(--aa-muted);font-weight:800;letter-spacing:.12em;margin-bottom:6px}
.aa-src{display:grid;grid-template-columns:40px 1fr auto;gap:14px;align-items:center;background:var(--aa-panel);border:1px solid var(--aa-line);
border-radius:12px;padding:12px 16px;margin:8px 0}
.aa-src .no{width:32px;height:32px;border-radius:9px;display:grid;place-items:center;background:#1b2741;color:#9cc0ff;font-weight:800}
.aa-src .t{color:var(--aa-text);font-weight:700;line-height:1.4}
.aa-src .m{color:var(--aa-muted);font-size:.78rem;margin-top:2px}
.aa-src a{color:#fff !important;font-weight:800;text-decoration:none;white-space:nowrap;padding:7px 14px;border-radius:10px;
background:linear-gradient(135deg,#4f8cff,#6f7dff);font-size:.82rem}
.aa-note{color:var(--aa-muted);font-size:.8rem;margin-top:4px}
@media (max-width:900px){.aa-flow{grid-template-columns:1fr}.aa-arrow{display:none}}
</style>"""


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def esc(value) -> str:
    return _html.escape(str(value))


def badge(text: str, kind: str = "blue") -> str:
    return f'<span class="aa-badge {kind}">{esc(text)}</span>'


def cards(items: list[tuple]) -> None:
    """[(제목, 값, 단위, 설명, 색)] 카드 줄. 색: red·green·amber·blue·violet."""
    body = "".join(
        f'<div class="aa-card" style="--accent:var(--aa-{accent})"><div class="k">{esc(k)}</div>'
        f'<div class="v">{esc(v)}<small>{esc(unit)}</small></div><div class="d">{esc(d)}</div></div>'
        for k, v, unit, d, accent in items)
    html(f'<div class="aa-cards">{body}</div>')


def section(title: str, sub: str = "", tag: str = "") -> None:
    html(f'<div class="aa-sec"><h3>{esc(title)}</h3>{tag}<span class="sub">{esc(sub)}</span></div>')


def start_page(title: str, subtitle: str = "") -> str | None:
    """페이지 상단을 그리고 최신 신호일을 돌려준다. 신호가 없으면 None."""
    allowed = _apply_data_root()
    st.set_page_config(page_title=f"{title} · AutoAdvisor", layout="wide")
    html(_CSS)
    with st.sidebar:
        html('<div class="aa-brand"><div class="aa-logo">A</div><div><b>AutoAdvisor</b>'
             '<span>급락 위험 경보 · 공시 근거</span></div></div>')
    html(f'<div class="aa-hero"><div class="eyebrow">AutoAdvisor · Last Dance</div><h1>{esc(title)}</h1>'
         f'<p>{esc(subtitle)}</p></div>')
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
