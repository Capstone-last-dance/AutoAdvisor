"""이미 나온 요약 시도에 v2 검사기를 다시 대 본다 (모델 실행 없음).

같은 글을 v1 검사(본문판: body_check, 제목판: 공식 check)와 v2 검사(body_check_v2)가 어떻게 판정하는지 비교한다.
v2 프롬프트로 다시 쓴 글이 아니므로, 'v2라면 몇 건이 통과했을까'가 아니라 '검사기가 무엇을 다르게 보는가'만 본다.

사용 (저장소 루트):
  python reports/20261207_PM_m6_body_summary/recheck.py \
    --input data/interim/pm13-llm-20261204/input/2026-12-04.jsonl \
    --excerpts <store>/excerpts.jsonl --report <store>/run/body/2026-12-04.report.json \
    --arm body --out <store>/report/recheck_v2_body.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body_summary as B  # noqa: E402
import body_summary_v2 as V  # noqa: E402
import compare as C  # noqa: E402
from body_summary import S  # noqa: E402

V2_REASONS = (V.DATE_NO_LABEL, V.DATE_NOT_IN_BODY, V.DATE_IS_DISCLOSURE, V.NUMBER_NO_LABEL, V.NUMBER_NOT_IN_BODY,
              V.WORD_V2)


def reason(problem: str) -> str:
    for prefix in V2_REASONS:
        if problem.startswith(prefix):
            return prefix
    return C.category(problem)


def recheck(records: list[dict], report: dict, bodies: dict[str, str], arm: str) -> list[dict]:
    by_ticker = {r["ticker"]: r for r in records}
    old_check = (lambda text, rec: B.body_check(text, rec, bodies)) if arm == "body" else S.check
    rows = []
    for row in report["records"]:
        record, _ = S.disclosure_part(by_ticker[row["ticker"]])     # 공식 흐름처럼 공시 출처만 남긴다
        for i, attempt in enumerate(row.get("attempts") or []):
            text = attempt["summary"]
            if arm == "body_v2":                     # 앞 코드의 v2 판정은 기록된 것을 그대로 쓴다
                old = attempt["problems"]
            else:
                old = old_check(text, record)
                assert old == attempt["problems"], (row["ticker"], i)     # 기록된 판정이 다시 나와야 한다
            new = V.body_check_v2(text, record, bodies)
            rows.append({"ticker": row["ticker"], "attempt": i + 1, "method": row["method"], "summary": text,
                         "v1": old, "v2": new, "v1_pass": not old, "v2_pass": not new})
    return rows


def summarize(rows: list[dict]) -> dict:
    first = [r for r in rows if r["attempt"] == 1]
    out = {
        "attempts": len(rows), "first_attempts": len(first),
        "first_pass": {"v1": sum(r["v1_pass"] for r in first), "v2": sum(r["v2_pass"] for r in first)},
        "first_v1_pass_v2_fail": [r["ticker"] for r in first if r["v1_pass"] and not r["v2_pass"]],
        "first_v1_fail_v2_pass": [r["ticker"] for r in first if not r["v1_pass"] and r["v2_pass"]],
        # 레코드 단위 (한 레코드에 같은 이유가 여럿이어도 1) — compare.reason_counts와 같은 셈
        "first_reasons": {
            "v1": dict(Counter(x for r in first for x in {reason(p) for p in r["v1"]}).most_common()),
            "v2": dict(Counter(x for r in first for x in {reason(p) for p in r["v2"]}).most_common()),
        },
        # WORD_V2는 B.BODY_WORD와 같은 문구라 compare.word_misses로 센다
        "v2_words_still_missing": dict(C.word_misses([{"attempts": [{"problems": r["v2"]}]} for r in rows])
                                       .most_common()),
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--excerpts", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--arm", choices=("title", "body", "body_v2"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    records = C.read_jsonl(args.input)
    bodies = B.read_bodies(args.excerpts)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = recheck(records, report, bodies, args.arm)
    result = {"arm": args.arm, "input": str(args.input), "report": str(args.report), "summary": summarize(rows),
              "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
