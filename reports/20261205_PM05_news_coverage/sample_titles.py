"""PM-05 원천별 (기사, 종목) 연결 표본 (2026-12-05).

기사 엑셀 원천 5개(기본·보완·증분 3회)에서 분석 대상 연결(빅카인즈 분석제외가 빈 연결)을 원천마다 20개씩 무작위로 뽑는다.
날짜·종목·검색어·빅카인즈 분류·언론사·제목·URL·리포트 출처 표시(`kw_as_source`, 기본·증분 기본 표만. 보완 표는 빈칸)를 `sample_titles.csv`에 쓴다. 본문은 넣지 않는다(공개 저장소). 원본은 읽기만 한다.
사용: .venv/Scripts/python.exe -X utf8 -B <이 파일> <repo root>
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1])
INTERIM = ROOT / "data/interim"
SEED, N = 20261205, 20
COLS = ["date", "ticker", "keyword", "press", "title", "url"]

mapping = pd.read_csv(ROOT / "reports/20261104_PM_news_bigkinds_plan/keyword_ticker_map.csv", dtype=str, encoding="utf-8-sig")
tickers = pd.read_parquet(ROOT / "data/processed/tickers.parquet", columns=["ticker", "name"])
names = {**dict(zip(tickers["ticker"].astype(str), tickers["name"])), **dict(zip(mapping["ticker"], mapping["name"]))}


def analysis(df):
    return df[df["bk_excluded"].fillna("") == ""]


def with_titles(links, articles):
    cols = [c for c in ("press", "title", "url") if c not in links]
    art = pd.read_parquet(articles, columns=["news_id", "category"] + cols)
    return links.merge(art, on="news_id", how="left", validate="many_to_one")


sources = {
    "기본 (11/6~7)": with_titles(analysis(pd.read_parquet(INTERIM / "news_bigkinds_excel/news_bigkinds.parquet",
                                                         columns=["news_id", "bk_excluded", "kw_as_source"] + COLS)),
                                INTERIM / "news_bigkinds_excel/articles_bigkinds.parquet"),
    "보완 (11/12~16)": with_titles(analysis(pd.read_parquet(INTERIM / "news_bigkinds_review250/news_review250.parquet",
                                                            columns=["news_id", "date", "ticker", "keyword", "bk_excluded"])),
                                  INTERIM / "news_bigkinds_review250/articles_review250.parquet"),
}
for stamp, label in (("20261130", "증분 (11/30)"), ("20261130b", "증분 보충 (11/30)"), ("20261205", "증분 (12/5)")):
    d = INTERIM / f"news_bigkinds_increment_{stamp}"
    main = with_titles(analysis(pd.read_parquet(d / "news_bigkinds_increment.parquet",
                                                columns=["news_id", "bk_excluded", "kw_as_source"] + COLS)),
                       d / "articles_increment.parquet")
    rev = with_titles(analysis(pd.read_parquet(d / "news_review_increment.parquet",
                                               columns=["news_id", "date", "ticker", "keyword", "bk_excluded"])),
                      d / "articles_increment.parquet")
    sources[label] = pd.concat([main, rev], ignore_index=True)

rows = []
for label, df in sources.items():
    assert df["title"].notna().all(), label
    df = df.assign(date=pd.to_datetime(df["date"]).dt.normalize().dt.tz_localize(None), ticker=df["ticker"].astype(str))
    pick = df.sample(n=min(N, len(df)), random_state=SEED).sort_values(["date", "ticker"])
    rows.append(pick[COLS + ["category"] + [c for c in ("kw_as_source",) if c in pick]].assign(원천=label))
    print(label, "분석 대상 연결", len(df), "표본", len(pick))
out = pd.concat(rows, ignore_index=True)
out["ticker"] = out["ticker"].astype(str)
out["date"] = pd.to_datetime(out["date"]).dt.date.astype(str)
out.insert(3, "이름", out["ticker"].map(names).fillna(""))
# 보완 표(이름 검토·옛 이름)에는 리포트 출처 표시 열이 없어 빈칸으로 둔다
out["kw_as_source"] = out["kw_as_source"].map({True: "예", False: "아니오"}).fillna("")
out = out[["원천", "date", "ticker", "이름", "keyword", "category", "press", "title", "url", "kw_as_source"]]
out.to_csv(OUT / "sample_titles.csv", index=False, encoding="utf-8-sig")
print(out.groupby("원천", sort=False).size().to_string())
