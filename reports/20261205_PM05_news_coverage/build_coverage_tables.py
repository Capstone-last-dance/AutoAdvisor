"""PM-05 완료 기준 (2)·(3) 표 (명세서 6.1절, 2026-12-05).

(2) 뉴스 원천별 수집 기간·건수(`sources.csv`), `news_daily` 집계 범위(`news_daily_summary.json`), 상호 변경 반영 내역
(`rename_steps.csv`). (3) 원천별·종목별로 수집되지 않은 기간(`uncollected_tickers.csv`, `uncollected_summary.csv`).

PM-09 v7(`pm_features_20261117`, DEC-35)의 수집 종목·covered_from은 v7 생성 스크립트 앞부분을 그대로 실행해 얻는다
(v7이 v6 앞부분을 실행하는 방식과 같다). 로컬 원본·중간 표(Git 제외, 빅카인즈 이용 조건상 비공개)만 읽고 집계값만 쓴다.
기사 제목·본문은 쓰지 않는다. 수익률·라벨·피처 값은 읽지 않는다. API 호출·원본 수정은 없다.
사용: .venv/Scripts/python.exe -X utf8 -B <이 파일> <DEC-35 코드 worktree> <repo root>
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
WORK, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
RAW = ROOT / "data/raw"
INTERIM = ROOT / "data/interim"
V7 = ROOT / "reports/20261116_PM09_rename_pit/build_report_v7.py"

# ---- PM-09 v7 수집 종목·covered_from (v7 스크립트에서 피처 계산 직전까지) ----
src = V7.read_text(encoding="utf-8").splitlines()
end = next(i for i, line in enumerate(src) if line.startswith("members = "))
g = {"__file__": str(V7), "__name__": "v7_prefix"}
sys.argv = [str(V7), str(WORK), str(ROOT)]
exec(compile("\n".join(src[:end]), str(V7), "exec"), g)
v7 = json.loads((V7.parent / "v7_summary.json").read_text(encoding="utf-8"))
COVERAGE = g["COVERAGE"]
collected, since, until = g["collected"], g["since"], g["until"]
review, added, noisy, excluded, cleared, moved = g["review"], g["added"], g["noisy"], g["excluded"], g["cleared"], g["moved"]
universe, articles, days = g["universe"], g["articles"], g["days"]
assert len(collected) == v7["collected_tickers"] and sorted(excluded) == v7["excluded_tickers"]
assert sorted(cleared) == v7["cleared_tickers"] and len(moved) == v7["old_name_tickers"]
print("v7 재현: 수집", len(collected), "옛 이름", len(moved), "제외", len(excluded), "해제", len(cleared),
      "| 이름 검토", len(review), "그중 보완 수집", len(added & review), "보완 수집 전체", len(added), "잡음 키워드", sorted(noisy))

members = universe[universe["in_universe"]].assign(ticker=lambda x: x["ticker"].astype(str),
                                                   date=lambda x: pd.to_datetime(x["date"]))
u_tickers = set(members["ticker"])
mapping = pd.read_csv(ROOT / "reports/20261104_PM_news_bigkinds_plan/keyword_ticker_map.csv", dtype=str, encoding="utf-8-sig")
names = dict(zip(mapping["ticker"], mapping["name"])) if "name" in mapping else {}
review_csv = pd.read_csv(ROOT / "reports/20261104_PM_news_bigkinds_plan/names_to_review.csv", dtype=str, encoding="utf-8-sig")
for col in ("name", "corp_name", "현재 이름"):
    if col in review_csv:
        names = {**dict(zip(review_csv["ticker"], review_csv[col])), **names}
        break
pit = pd.read_csv(V7.parent / "rename_pit_classification.csv", dtype=str, encoding="utf-8-sig").fillna("")
names = {**names, **dict(zip(pit["ticker"], pit["name"]))}


# ---- (2-1) 원천별 수집 기간·건수 ----
def manifest_rows(run_dir):
    path = run_dir / "manifest.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def span(df, col="date"):
    d = pd.to_datetime(df[col])
    return d.min().date().isoformat(), d.max().date().isoformat()


rows = []
trend_dir = RAW / "2026-11-04/20261104_PM_news_bigkinds_trend_full"
trend = manifest_rows(trend_dir)
windows = sorted({(r["start"], r["end"]) for r in trend})
heads = []
for f in sorted(trend_dir.glob("*.csv")):
    with open(f, encoding="utf-8-sig") as fh:
        heads.append([k for k in next(csv.reader(fh)) if k != "date"])
rows.append({"원천": "빅카인즈 키워드 트렌드", "수집": "20261104_PM_news_bigkinds_trend_full", "받은 날": "2026-11-04",
             "용도": "일별 건수 대조 (DEC-06 (2) 뒤 피처 건수는 기사 엑셀로 셈)",
             "기간": f"{windows[0][0]}~{windows[-1][1]}", "파일": len(trend),
             "검색어·묶음": f"키워드 {len({k for h in heads for k in h}):,}개, (키워드, 기간) {sum(map(len, heads)):,}칸, 기간 {len(windows)}개",
             "엑셀 행": "", "기사": "", "(기사, 종목) 연결": "", "분석 대상 연결": "", "종목": ""})

excel = json.loads((INTERIM / "news_bigkinds_excel/build_report.json").read_text(encoding="utf-8"))["report"]
links = pd.read_parquet(INTERIM / "news_bigkinds_excel/news_bigkinds.parquet", columns=["date", "ticker", "bk_excluded"])
lo, hi = span(links)
rows.append({"원천": "빅카인즈 기사 엑셀 (기본)", "수집": "20261106_PM_news_bigkinds_excel_full", "받은 날": "2026-11-06~07",
             "용도": "`news` 기본 표, PM-09 피처, M6 기본 런",
             "기간": f"{lo}~{hi}", "파일": f"{excel['files']} (잘린 1개 제외)", "검색어·묶음": "계획 키워드 1,186개",
             "엑셀 행": excel["totals"]["rows"], "기사": excel["articles"], "(기사, 종목) 연결": len(links),
             "분석 대상 연결": int((links["bk_excluded"].fillna("") == "").sum()), "종목": links["ticker"].nunique()})

rv = pd.read_parquet(INTERIM / "news_bigkinds_review250/news_review250.parquet", columns=["date", "ticker", "bk_excluded"])
rv_art = pd.read_parquet(INTERIM / "news_bigkinds_review250/articles_review250.parquet", columns=["news_id"])
rv_files = {d: len([f for f in (RAW / d).glob("*.xlsx")]) for d in (
    "2026-11-12/20261112_PM_news_bigkinds_excel_review250", "2026-11-13/20261113_PM_news_bigkinds_excel_rename132",
    "2026-11-16/20261116_PM_news_bigkinds_excel_rename_pit")}
lo, hi = span(rv)
rows.append({"원천": "빅카인즈 기사 엑셀 (이름 검토·옛 이름 보완)",
             "수집": "20261112_…_review250 · 20261113_…_rename132 · 20261116_…_rename_pit", "받은 날": "2026-11-12~16",
             "용도": "`news` 보완 표, PM-09 v6·v7, M6 기본 런",
             "기간": f"{lo}~{hi}", "파일": " + ".join(str(v) for v in rv_files.values()),
             "검색어·묶음": f"이름 검토 보완 {len(added)}종목, 옛 이름 v6 {len(g['g']['old_named'])}종목 → v7 {len(moved)}종목", "엑셀 행": "", "기사": len(rv_art),
             "(기사, 종목) 연결": len(rv), "분석 대상 연결": int((rv["bk_excluded"].fillna("") == "").sum()),
             "종목": rv["ticker"].nunique()})

for stamp, run, got in (("20261130", "20261130_PM_news_bigkinds_excel_increment1129", "2026-11-30"),
                        ("20261130b", "20261130_PM_news_bigkinds_excel_increment1129b", "2026-11-30"),
                        ("20261205", "20261205_PM_news_bigkinds_excel_increment1204", "2026-12-05")):
    rep = json.loads((INTERIM / f"news_bigkinds_increment_{stamp}/build_report.json").read_text(encoding="utf-8"))
    main = pd.read_parquet(INTERIM / f"news_bigkinds_increment_{stamp}/news_bigkinds_increment.parquet",
                           columns=["date", "ticker"])
    rev = pd.read_parquet(INTERIM / f"news_bigkinds_increment_{stamp}/news_review_increment.parquet",
                          columns=["date", "ticker"])
    both = pd.concat([main, rev])
    rows.append({"원천": "빅카인즈 기사 엑셀 (증분)", "수집": run, "받은 날": got, "용도": "M6 뉴스 런 (PM-11)",
                 "기간": f"{rep['date_min']}~{rep['date_max']}", "파일": rep["files"], "검색어·묶음": "",
                 "엑셀 행": rep["excel_rows"], "기사": rep["articles"],
                 "(기사, 종목) 연결": rep["main"]["links"] + rep["review"]["links"],
                 "분석 대상 연결": rep["main"]["analysis_links"] + rep["review"]["analysis_links"],
                 "종목": both["ticker"].astype(str).nunique()})
sources = pd.DataFrame(rows)
sources.to_csv(OUT / "sources.csv", index=False, encoding="utf-8-sig")

m6 = []
for mf in sorted(RAW.glob("*/*_news_m6_*/manifest.json")):
    m = json.loads(mf.read_text(encoding="utf-8"))
    m6.append({"런": m["run_id"], "다운로드 시각": m["downloaded_at"], "기사 날짜": f"{m['date_min']}~{m['date_max']}",
               "연결": m["links"], "수집 범위 종목": m["tickers_covered"], "원본": " · ".join(m["raw"])})
pd.DataFrame(m6).to_csv(OUT / "m6_runs.csv", index=False, encoding="utf-8-sig")

# ---- (2-2) news_daily 집계 범위: PM-09 v7이 쓰는 (기사, 종목) 분석 대상 연결을 거래일로 묶은 것 ----
art = articles.assign(ticker=lambda x: x["ticker"].astype(str), date=lambda x: pd.to_datetime(x["date"]))
art = art[art["ticker"].isin(collected)]
start = art["ticker"].map(since).fillna(COVERAGE[0])
stop = art["ticker"].map(until).fillna(COVERAGE[1])
art = art[(art["date"] >= start) & (art["date"] <= stop)]
cal = pd.DatetimeIndex(days)
pos = cal.searchsorted(art["date"], side="right") - 1              # 주말·휴장일은 직전 거래일 버킷
art = art[pos >= 0].assign(bucket=cal[pos[pos >= 0]])
day_rows = 0
for t in collected:
    a, b = since.get(t, COVERAGE[0]), until.get(t, COVERAGE[1])
    day_rows += int(((cal >= a) & (cal <= b)).sum())
daily = {
    "정의": "명세서 9.3절. (거래일, 종목)마다 그날과 다음 거래일 전까지의 주말·휴장일 기사 수. 수집이 확인된 구간만 행을 둔다",
    "저장": "따로 파일로 두지 않고 PM-09 v7 생성 때 `compute_news_features`가 같은 규칙으로 집계한다",
    "기간": [str(COVERAGE[0].date()), str(COVERAGE[1].date())],
    "수집 종목": len(collected),
    "수집 구간 거래일 행 (0건 포함)": day_rows,
    "기사 1건 이상 행": int(art.groupby(["bucket", "ticker"]).ngroups),
    "집계 기사 수 합": len(art),
    "분석 대상 연결 (v7 전체)": len(articles),
    "트렌드 대조 (11/8, 기본 표)": "분석 대상 기사 2,972,989건 / 트렌드 2,972,485건 = 1.0002배, (키워드, 일자) 칸 99.89% 일치",
}
(OUT / "news_daily_summary.json").write_text(json.dumps(daily, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(daily, ensure_ascii=False, indent=1))

# ---- (2-3) 상호 변경 반영 내역 ----
notices = pd.read_csv(ROOT / "reports/20261105_PM_name_history/name_history_notices.csv", dtype=str, encoding="utf-8-sig")
suspects = pd.read_csv(ROOT / "reports/20261113_PM09_rename_suspects/rename_suspects_checked.csv", dtype=str,
                       encoding="utf-8-sig")
r132 = pd.read_csv(ROOT / "reports/20261112_PM09_news/rename132_classification.csv", dtype=str, encoding="utf-8-sig")
periods = pd.read_csv(V7.parent / "rename_pit_periods.csv", dtype=str, encoding="utf-8-sig")
steps = [
    ("11/5", "상호변경 공시 수집 (DART)", f"{notices['ticker'].nunique()}종목, 공시 {len(notices)}건",
     "현재 이름 효력일 전은 결측 (v1~v4)", "reports/20261105_PM_name_history/name_history_notices.csv"),
    ("11/13", "공시 없던 의심 종목 확인 (사업보고서·정관)", f"{suspects['ticker'].nunique()}종목 중 변경 132·변경 없음 17",
     "마지막 변경일 전 결측 (v5)", "reports/20261113_PM09_rename_suspects/"),
    ("11/13", "의심 종목 옛 이름 기사 수집 (rename132)", f"{int((r132['action'] == '수집').sum())}종목 수집",
     "옛 이름 기간 건수로 채움 (v6)", "reports/20261112_PM09_news/rename132_classification.csv"),
    ("11/16", "신호일 시점 상호 이력으로 다시 정리 (DEC-35)",
     f"옛 이름 수집 {len(moved)}·전 기간 제외 {len(excluded)}·해제 {len(cleared)}, 옛 이름 기간 {len(periods)}행",
     f"covered_from이 신호일 뒤인 행 {v7['covered_from_after_signal_rows']['v6']:,} → 0 (v7)",
     "reports/20261116_PM09_rename_pit/"),
]
pd.DataFrame(steps, columns=["날짜", "단계", "대상", "반영", "근거"]).to_csv(OUT / "rename_steps.csv", index=False,
                                                                          encoding="utf-8-sig")

# ---- (3) 종목별로 수집되지 않은 기간 (PM-09 피처용 빅카인즈 기사, U_t 종목) ----
c0, c1 = COVERAGE
suspect_since, old_named = g["g"]["suspect_since"], g["g"]["old_named"]       # v7 안의 v6 이름공간


def before_reason(t):
    if t in moved:
        return "옛 이름 검색 기간 시작 전 (DEC-35)"
    if t in added:
        return "보완 수집 검색어 기간 시작 전"
    if t in old_named:
        return "일반어라 받지 않은 옛 이름 기간 (v6)"
    if t in suspect_since:
        return "공시 없던 상호 변경의 마지막 변경일 전 (옛 이름 미수집)"
    return "상호변경 공시 효력일 전 (옛 이름 미수집)"


recs = []
for t in sorted(u_tickers):
    if t in excluded:
        recs.append((t, c0, c1, "옛 이름을 받을 수 없어 전 기간 제외 (DEC-35)"))
    elif t in noisy and t not in collected:
        recs.append((t, c0, c1, "일반 단어·다른 이름 일부인 키워드 (잡음 키워드)"))
    elif t in review and t not in added:
        recs.append((t, c0, c1, "이름 검토 대상, 보완 수집 안 함"))
    elif t not in collected:
        recs.append((t, c0, c1, "수집 계획 키워드 없음"))
    else:
        if t in since and since[t] > c0:
            recs.append((t, c0, since[t] - pd.Timedelta(days=1), before_reason(t)))
        if t in until and until[t] < c1:
            recs.append((t, until[t] + pd.Timedelta(days=1), c1, "검색어 기간 끝 뒤 (보완 수집 종목)"))
unc = pd.DataFrame(recs, columns=["ticker", "미수집 시작", "미수집 끝", "이유"])
unc.insert(1, "이름", unc["ticker"].map(names).fillna(""))

# 신호일 t의 뉴스 피처 창은 t-65~t-1 거래일이다 (prereg news_baseline_offsets·news_window_offsets). 창이 미수집 기간과 겹치면 결측이다
lo_off, hi_off = -min(g["baseline"]), -max(g["window"])          # 65, 1
pos = cal.searchsorted(members["date"])
assert (cal[pos] == members["date"].to_numpy()).all() and (pos >= lo_off).all()
mw = members.assign(w0=cal[pos - lo_off], w1=cal[pos - hi_off])
hit = mw.merge(unc[["ticker", "미수집 시작", "미수집 끝"]], on="ticker")
on_date = hit[(hit["date"] >= hit["미수집 시작"]) & (hit["date"] <= hit["미수집 끝"])]
in_window = hit[(hit["w0"] <= hit["미수집 끝"]) & (hit["w1"] >= hit["미수집 시작"])]
unc = unc.merge(on_date.groupby(["ticker", "미수집 시작"]).size().rename("신호일이 겹치는 U_t 행").reset_index(),
                on=["ticker", "미수집 시작"], how="left")
unc = unc.merge(in_window.groupby(["ticker", "미수집 시작"]).size().rename("피처 창이 겹치는 U_t 행").reset_index(),
                on=["ticker", "미수집 시작"], how="left")
for c in ("신호일이 겹치는 U_t 행", "피처 창이 겹치는 U_t 행"):
    unc[c] = unc[c].fillna(0).astype(int)
for c in ("미수집 시작", "미수집 끝"):
    unc[c] = pd.to_datetime(unc[c]).dt.date.astype(str)
unc.sort_values(["이유", "ticker"]).to_csv(OUT / "uncollected_tickers.csv", index=False, encoding="utf-8-sig")

# 모든 종목 공통: 수집 끝(10/31) 뒤로 창이 넘어가는 신호일
after = mw[mw["ticker"].isin(collected) & (mw["w1"] > c1)]
summary = unc.groupby("이유").agg(종목=("ticker", "nunique"), 기간_행=("ticker", "size"),
                                 신호일_겹침=("신호일이 겹치는 U_t 행", "sum"),
                                 피처창_겹침=("피처 창이 겹치는 U_t 행", "sum")).reset_index()
summary.loc[len(summary)] = [f"수집 끝({c1.date()}) 뒤로 피처 창이 넘어가는 신호일 (수집 종목)", after["ticker"].nunique(),
                             "", "", len(after)]
union = pd.concat([in_window[["date", "ticker"]], after[["date", "ticker"]]]).drop_duplicates()
expected = round(v7["missing_rate"]["news_cnt_spike"] * v7["rows"])
summary.loc[len(summary)] = ["합계 (겹침 제거)", "", "", "", len(union)]
summary.to_csv(OUT / "uncollected_summary.csv", index=False, encoding="utf-8-sig")
print(summary.to_string(index=False))
print("U_t 종목", len(u_tickers), "그중 수집", len(u_tickers & collected), "| 미수집 기간 행", len(unc),
      "| 피처 창 겹침 합", len(union), "v7 news_cnt_spike 결측(요약 파일)", expected)
print("이름 빈 종목", unc.loc[unc["이름"] == "", "ticker"].tolist())
first = members["date"].min()
print("첫 신호일", first.date(), "피처 창 시작", cal[cal.searchsorted(first) - lo_off].date(), "| 수집 시작", c0.date())

# ---- (3) 키워드 트렌드: 기간 묶음에서 값이 빈 키워드 (대조용 원천) ----
blank = pd.DataFrame([(r["start"], r["end"], len(r.get("blank_keywords", [])), r["keywords"]) for r in trend],
                     columns=["start", "end", "blank", "keywords"]).groupby(["start", "end"]).sum().reset_index()
blank.to_csv(OUT / "trend_blank_keywords.csv", index=False, encoding="utf-8-sig")
print(blank.to_string(index=False))

# ---- (3) M6 뉴스 런: 신호일별로 t 15:30 전에 받은 런이 창 [t-19 거래일, t)을 덮는지 (src/rag/news.py 규칙) ----
# 11~12월 KRX 휴장일이 없어 평일을 거래일로 쓴다
runs = [json.loads(mf.read_text(encoding="utf-8")) for mf in sorted(RAW.glob("*/*_news_m6_*/manifest.json"))]
sig = []
for t, note in (("2026-11-20", "리허설"), ("2026-11-27", "마감 후 기록"), ("2026-12-04", "첫 공식 근거"),
                ("2026-12-11", "다음 신호일")):
    t = pd.Timestamp(t)
    cutoff = pd.Timestamp(f"{t.date()} 15:30", tz="Asia/Seoul")
    wd = pd.bdate_range(t - pd.Timedelta(days=40), t - pd.Timedelta(days=1))[-19:]
    on_time = [r for r in runs if pd.Timestamp(r["downloaded_at"]) < cutoff]
    reach = max(pd.Timestamp(r["date_max"]) for r in on_time)
    gap = wd[wd > reach]
    sig.append({"신호일": str(t.date()), "구분": note, "창": f"{wd[0].date()}~{wd[-1].date()}",
                "15:30 전 런": " · ".join(r["run_id"] for r in on_time), "런 기사 끝": str(reach.date()),
                "미수집 기간": f"{gap[0].date()}~{gap[-1].date()}" if len(gap) else ""})
pd.DataFrame(sig).to_csv(OUT / "m6_signal_gaps.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(sig).to_string(index=False))
