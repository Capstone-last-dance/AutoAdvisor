"""M6 근거 요약 채점 표 (작업 D-11, 명세서 6.7절 평가). D 소유.

    python -m src.pipeline.rag_score sheet --dates 2026-12-04 --n 50 --seed 20261121 \
        --sha256 2026-12-04=<evidence 파일 SHA-256> --scorer D --out rag_D.csv
    python -m src.pipeline.rag_score score rag_D.csv
    python -m src.pipeline.rag_score compare rag_PM.csv rag_D.csv

6.7절 평가: 무작위 50건을 PM과 D가 따로 채점한다. 근거로 뒷받침되는 문장의 비율이 0.90 이상이고,
신호일 t 15:30 KST부터의 정보가 0건이어야 한다. 채점이 다르면 합의로 정한다.

PM 기준 (11/30, PR #102)
- 표본: 12/4 LLM 적용 산출본(evidence/2026-12-04.jsonl)에서 seed 20261121로 50건. PM과 D가 같은 JSONL과
  SHA-256을 12/7까지 확인해 표본을 확정한다(--sha256). 50건 미만이면 확보한 건수를 모두 쓰고 표본 미달을 알린다.
- 충실도 = Y / (Y + P + N). P(일부 뒷받침)는 분모에만 들어간다.
- 고정 안내문("조회된 근거가 없습니다", 출처 없음)인 건은 표본 건수에 남기되 문장 충실도 분모에서 빼고 따로 센다.
  인용 없이 사실을 주장한 문장은 N으로 채점한다.
- 12/9까지 각자 채점, 12/10까지 compare로 불일치를 합의한다.

- sheet: 문장마다 한 줄인 채점 표(CSV, 엑셀용 BOM)를 만든다. 인용 번호([1])로 출처 제목·시각·링크를 붙이고 자동 표시를 넣는다.
  - auto_no_citation: 문장에 인용 번호가 없거나 출처 목록에 없는 번호를 인용했다.
  - auto_after_cutoff: 인용한 출처의 timestamp가 신호일 15:30 KST 이후다.
  - excluded = notice: 고정 안내문 건이다. 판정 칸을 비워 둔다.
  자동 표시는 도움일 뿐 판정이 아니다. 채점자가 supported·after_cutoff 칸을 직접 채운다.
- 채점 칸: supported = Y(전체 뒷받침), P(일부만), N(뒷받침 안 됨). after_cutoff = Y/N(15:30부터의 정보가 들어 있음).
- score: 충실도와 15:30부터의 정보 건수, 고정 안내문 건수, 표본 건수를 내고 기준 통과 여부를 낸다.
- compare: PM·D 두 표에서 판정이 다른 문장을 뽑는다 (합의할 목록).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.common import io

KST = "Asia/Seoul"
CUTOFF = pd.Timedelta(hours=15, minutes=30)   # 6.7절 검색 범위: t일 15:30 이전 문서
SUPPORT_MIN = 0.90
DEFAULT_N, DEFAULT_SEED = 50, 20261121        # PM 11/30
NOTICE_MARK = "조회된 근거가 없습니다"        # M6 고정 안내문 (출처 없음)
COLUMNS = ["item", "date", "ticker", "signal_type", "sentence_no", "sentence", "cited", "sources",
           "auto_no_citation", "auto_after_cutoff", "excluded", "supported", "after_cutoff", "note", "scorer"]
_CITE = re.compile(r"\[(\d+)\]")


def split_sentences(summary: str) -> list[str]:
    """요약을 문장으로 나눈다. 줄바꿈과, 인용 번호나 마침표 뒤의 공백에서 나눈다."""
    out: list[str] = []
    for line in summary.splitlines():
        parts = re.split(r"(?<=\])\s+(?=\S)|(?<=[.!?])\s+(?=[^\[\s])", line.strip())
        out.extend(p.strip() for p in parts if p.strip())
    return out


def is_notice(rec: dict) -> bool:
    """출처가 비어 있고 고정 안내문만 나온 건."""
    return not rec["sources"] and NOTICE_MARK in rec["summary"]


def evidence_sha256(date: str) -> str:
    return hashlib.sha256((io.ROOT / "evidence" / f"{date}.jsonl").read_bytes()).hexdigest()


def sample_records(dates: Sequence[str], n: int, seed: int) -> list[dict]:
    """여러 신호일 evidence에서 seed로 n건을 뽑는다. 날짜·종목순으로 정렬한 뒤 뽑아 실행마다 같다.

    전체가 n건보다 적으면 모두 돌려준다 (표본 미달은 부르는 쪽이 알린다).
    """
    records = []
    for date in sorted(dates):
        records.extend(io.read_evidence(date))
    records.sort(key=lambda r: (r["date"], r["ticker"], r["signal_type"]))
    if n >= len(records):
        return records
    picked = random.Random(seed).sample(range(len(records)), n)
    return [records[i] for i in sorted(picked)]


def sheet_rows(records: Sequence[dict], scorer: str) -> list[dict]:
    rows = []
    for item, rec in enumerate(records, start=1):
        base = {"item": item, "date": rec["date"], "ticker": rec["ticker"], "signal_type": rec["signal_type"],
                "supported": "", "after_cutoff": "", "note": "", "scorer": scorer}
        if is_notice(rec):
            rows.append({**base, "sentence_no": 1, "sentence": rec["summary"].strip(), "cited": "", "sources": "",
                         "auto_no_citation": "", "auto_after_cutoff": "", "excluded": "notice"})
            continue
        cutoff = pd.Timestamp(rec["date"]).tz_localize(KST) + CUTOFF
        sources = {int(s["n"]): s for s in rec["sources"]}
        for no, sentence in enumerate(split_sentences(rec["summary"]), start=1):
            cited = [int(c) for c in _CITE.findall(sentence)]
            known = [sources[c] for c in cited if c in sources]
            late = [s for s in known if pd.Timestamp(s["timestamp"]).tz_convert(KST) >= cutoff]
            rows.append({
                **base, "sentence_no": no, "sentence": sentence, "cited": " ".join(f"[{c}]" for c in cited),
                "sources": "\n".join(f"[{s['n']}] {s['title']} | {s['timestamp']} | {s['url']}" for s in known),
                "auto_no_citation": "Y" if not cited or len(known) < len(cited) else "",
                "auto_after_cutoff": "Y" if late else "", "excluded": "",
            })
    return rows


def write_sheet(rows: Sequence[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:   # 엑셀에서 한글이 깨지지 않게 BOM을 붙인다
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def read_sheet(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: 채점 표 열이 없다 {missing}")
    for col in ("supported", "after_cutoff"):
        df[col] = df[col].str.strip().str.upper()
    scored = df[df["excluded"] != "notice"]
    bad = scored[~scored["supported"].isin(["Y", "P", "N"]) | ~scored["after_cutoff"].isin(["Y", "N"])]
    if not bad.empty:
        where = ", ".join(f"{r.item}-{r.sentence_no}" for r in bad.head(10).itertuples())
        raise ValueError(f"{path}: 채우지 않았거나 잘못된 칸이 {len(bad)}줄 있다 (item-문장: {where})")
    return df


def score(df: pd.DataFrame) -> dict:
    notice = df["excluded"] == "notice"
    scored = df[~notice]
    total = len(scored)
    supported = int((scored["supported"] == "Y").sum())
    ratio = supported / total if total else float("nan")
    after = int((scored["after_cutoff"] == "Y").sum())
    return {
        "items": int(df["item"].nunique()), "notice_items": int(df.loc[notice, "item"].nunique()),
        "sentences": total, "supported": supported,
        "partial": int((scored["supported"] == "P").sum()), "unsupported": int((scored["supported"] == "N").sum()),
        "support_ratio": ratio, "after_cutoff": after,
        "pass": bool(total and ratio >= SUPPORT_MIN and after == 0),
    }


def compare(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    key = ["item", "date", "ticker", "sentence_no"]
    merged = a.merge(b, on=key, suffixes=("_a", "_b"), validate="one_to_one")
    if len(merged) != len(a) or len(merged) != len(b):
        raise ValueError("두 표의 문장이 다르다. 같은 seed·날짜·JSONL로 만든 표인지 확인한다")
    merged = merged[merged["excluded_a"] != "notice"]
    diff = merged[(merged["supported_a"] != merged["supported_b"])
                  | (merged["after_cutoff_a"] != merged["after_cutoff_b"])]
    return diff[key + ["sentence_a", "supported_a", "supported_b", "after_cutoff_a", "after_cutoff_b",
                       "note_a", "note_b"]].rename(columns={"sentence_a": "sentence"})


def _report(name: str, result: dict) -> str:
    short = f" (표본 미달: {DEFAULT_N}건 기준)" if result["items"] < DEFAULT_N else ""
    return (f"{name}: 표본 {result['items']}건{short}, 고정 안내문 {result['notice_items']}건 제외, "
            f"채점 {result['sentences']}문장 — Y {result['supported']}, P {result['partial']}, N {result['unsupported']}, "
            f"충실도 Y/(Y+P+N) {result['support_ratio']:.3f} (기준 {SUPPORT_MIN:.2f} 이상), "
            f"15:30부터의 정보 {result['after_cutoff']}건 (기준 0) → {'통과' if result['pass'] else '미달'}")


def _check_hashes(pairs: Sequence[str]) -> list[str]:
    lines = []
    for pair in pairs:
        date, _, expected = pair.partition("=")
        io._check_date_arg(date)
        got = evidence_sha256(date)
        if got != expected.strip().lower():
            raise ValueError(f"evidence/{date}.jsonl SHA-256이 다르다 (받은 값 {expected}, 이 PC {got}). 같은 산출본인지 확인한다")
        lines.append(f"evidence/{date}.jsonl SHA-256 일치")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M6 근거 요약 채점 표 (6.7절, D-11)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet", help="채점 표 CSV를 만든다")
    s.add_argument("--dates", nargs="+", required=True, help="표본을 뽑을 신호일들 YYYY-MM-DD (PM 기준: 2026-12-04)")
    s.add_argument("--n", type=int, default=DEFAULT_N)
    s.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"PM과 같은 값 (기본 {DEFAULT_SEED})")
    s.add_argument("--sha256", nargs="*", default=[], metavar="날짜=해시",
                   help="PM과 확인한 evidence 파일 SHA-256. 다르면 표를 만들지 않는다")
    s.add_argument("--scorer", required=True, help="채점자 (PM 또는 D)")
    s.add_argument("--out", type=Path, required=True)
    sc = sub.add_parser("score", help="채운 표를 채점한다")
    sc.add_argument("sheet", type=Path)
    cp = sub.add_parser("compare", help="두 채점 표에서 판정이 다른 문장을 뽑는다")
    cp.add_argument("a", type=Path)
    cp.add_argument("b", type=Path)
    cp.add_argument("--out", type=Path, help="다른 문장을 CSV로 저장")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "sheet":
            for d in args.dates:
                io._check_date_arg(d)
            for line in _check_hashes(args.sha256):
                print(line)
            for d in args.dates:
                print(f"evidence/{d}.jsonl SHA-256 {evidence_sha256(d)}")
            records = sample_records(args.dates, args.n, args.seed)
            rows = sheet_rows(records, args.scorer)
            write_sheet(rows, args.out)
            notices = sum(r["excluded"] == "notice" for r in rows)
            print(f"{args.out}: {len(records)}건 {len(rows)}줄 (seed {args.seed}, 고정 안내문 {notices}건)")
            if len(records) < args.n:
                print(f"표본 미달: 산출본이 {len(records)}건이라 {args.n}건을 채우지 못했다. 발표에 확보 건수를 적는다")
        elif args.cmd == "score":
            print(_report(args.sheet.name, score(read_sheet(args.sheet))))
        else:
            a, b = read_sheet(args.a), read_sheet(args.b)
            print(_report(args.a.name, score(a)))
            print(_report(args.b.name, score(b)))
            diff = compare(a, b)
            print(f"판정이 다른 문장 {len(diff)}개")
            if args.out is not None:
                diff.to_csv(args.out, index=False, encoding="utf-8-sig")
            elif len(diff):
                print(diff.to_string(index=False))
    except (ValueError, FileNotFoundError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
