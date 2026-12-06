"""제목판·본문판 실험 결과를 비교한다 (PM, 2026-12-07).

출력 (--out, Git 제외 폴더):
- summary.json      집계: 방법별 건수, 위반 이유 분포, 숫자 든 요약 수, 본문에서 온 내용 수, 시간·VRAM·토큰
- compare_20.html   표본 20건: 제목판·본문판·본문 발췌를 나란히 (공시 원문 발췌가 들어 있어 Git에 올리지 않는다)
- compare_20.csv    같은 20건 + 직접 판정 칸(엑셀용)
- compare_all.html  공시가 있는 레코드 전체

표본: 공시 출처가 있는 레코드를 종목코드 순으로 놓고 random.Random(SEED).sample로 20건.

사용 (저장소 루트):
    python reports/20261207_PM_m6_body_summary/compare.py --run <body_summary 출력 폴더> \\
        --official <906b96c0 LLM 산출본> --excerpts <excerpts.jsonl> --out <보고 폴더> [--tickers <tickers.parquet>]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body_summary as B  # noqa: E402
from body_summary import S  # noqa: E402

SEED = 20261207
SAMPLE = 20
LLM_METHODS = ("llm", "llm_retry")
CATEGORIES = [
    ("빈 요약", "빈 요약"),
    ("생각 과정 출력", "생각 과정 출력"),
    ("출처 번호로 끝나지 않는 문장", "출처 번호로 끝나지 않는 문장"),
    ("없는 출처 번호", "없는 출처 번호"),
    ("평서문", "평서문(~다)이 아님"),
    (B.BODY_WORD, "낱말: 인용 공시 제목·본문에 없음"),
    (B.OFFICIAL_WORD, "낱말: 인용 공시 제목에 없음"),
    (B.BODY_NUMBER, "숫자: 인용 공시 제목·본문에 없음"),
    (B.OFFICIAL_NUMBER, "숫자: 출처에 없음"),
    ("인용 공시에 없는 '", "인용 공시에 없는 정정·철회·취소·연장"),
    ("정정 공시를 정정이라고 쓰지 않은", "정정 공시를 정정이라 안 씀"),
    ("인용 공시의 '", "문맥 표현(미확정 등) 누락"),
    ("공시 주체인", "공시 주체 누락"),
    ("인용하지 않은 출처", "인용하지 않은 출처"),
    ("금지 표현", "금지 표현"),
]


def category(problem: str) -> str:
    if re.match(r"\d+문장 \(3문장 초과\)", problem):
        return "3문장 초과"
    for prefix, name in CATEGORIES:
        if problem.startswith(prefix):
            return name
    return "기타"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def disclosure_text(summary: str) -> str:
    return "\n".join(line for line in summary.splitlines() if not line.startswith(S.NEWS_LINE))


def has_number(text: str) -> bool:
    return bool(re.search(r"\d", S._CITE.sub(" ", text)))


def reason_counts(report: list[dict], which: str) -> Counter:
    """레코드 단위로 센다(한 레코드에 같은 이유가 여럿이어도 1). which: first=첫 시도, final=템플릿 대체의 마지막 시도."""
    counts = Counter()
    for row in report:
        if not row["attempts"]:
            continue
        if which == "final" and row["method"] != "template_fallback":
            continue
        attempt = row["attempts"][0] if which == "first" else row["attempts"][-1]
        counts.update({category(p) for p in attempt["problems"]})
    return counts


def beyond_dates(text: str, record: dict) -> list[str]:
    """요약 숫자 중 인용 공시의 공시일(프롬프트 출처 목록의 날짜)에 없는 것 = 본문·제목에서 온 숫자."""
    by_n = {int(s["n"]): s for s in record["sources"]}
    out = []
    for part in S.sentences(text):
        cited = [by_n[int(c)] for c in S._CITE.findall(part) if int(c) in by_n]
        dates = B.source_numbers(" ".join(s["timestamp"][:10] for s in cited))
        out += [n for n in B.sentence_numbers(part) if n not in dates]
    return out


def word_misses(report: list[dict]) -> Counter:
    """본문판 낱말 위반으로 걸린 낱말(모든 시도)."""
    counts = Counter()
    for row in report:
        for attempt in row["attempts"]:
            for p in attempt["problems"]:
                if p.startswith(B.BODY_WORD):
                    counts.update(re.findall(r"'([^']+)'", p.split("]:")[0]))
    return counts


def arm_stats(records: list[dict], report: list[dict], meta: dict, inputs: list[dict]) -> dict:
    methods = Counter(r["method"] for r in report)
    accepted = [(rec, row, full) for rec, row, full in zip(records, report, inputs) if row["method"] in LLM_METHODS]
    numbers = [rec["ticker"] for rec, _, _ in accepted if has_number(disclosure_text(rec["summary"]))]
    body_numbers = [rec["ticker"] for rec, _, full in accepted
                    if beyond_dates(disclosure_text(rec["summary"]), S.disclosure_part(full)[0])]
    first_word_only = [row["ticker"] for row in report if row["attempts"] and row["attempts"][0]["problems"]
                       and all(p.startswith(B.BODY_WORD) for p in row["attempts"][0]["problems"])]
    calls = meta["calls"]
    return {
        "methods": dict(sorted(methods.items())),
        "with_disclosures": sum(row["n_sources"] > row["n_news"] for row in report),
        "llm_pass": sum(methods[m] for m in LLM_METHODS),
        "template_fallback": methods["template_fallback"],
        "llm_with_numbers": len(numbers),
        "llm_with_numbers_beyond_dates": len(body_numbers),
        "llm_with_numbers_beyond_dates_tickers": body_numbers,
        "first_attempt_reasons": dict(reason_counts(report, "first").most_common()),
        "final_fallback_reasons": dict(reason_counts(report, "final").most_common()),
        "first_attempt_only_body_word": first_word_only,
        "body_word_misses": dict(word_misses(report).most_common()),
        "seconds": meta["seconds"],
        "calls": len(calls),
        "sec_per_call_median": round(statistics.median(c["sec"] for c in calls), 2) if calls else None,
        "in_tokens_median": statistics.median(c["in_tokens"] for c in calls) if calls else None,
        "in_tokens_max": max((c["in_tokens"] for c in calls), default=None),
        "out_tokens_at_limit": sum(c["out_tokens"] >= S.MAX_NEW_TOKENS - 2 for c in calls),
        "max_memory_allocated_gib": round(meta["max_memory_allocated"] / 2**30, 2),
        "max_memory_reserved_gib": round(meta["max_memory_reserved"] / 2**30, 2),
        "output_sha256": meta["output_sha256"],
    }


def body_only_content(records: list[dict], report: list[dict], inputs: list[dict]) -> dict:
    """본문판에서 LLM 요약이 채택됐지만 공식(제목 기준) 검사로는 위반인 것 = 본문에서 가져온 낱말·숫자가 있는 요약."""
    out = {"records": 0, "word": 0, "number": 0, "tickers": []}
    for rec, row, full in zip(records, report, inputs):
        if row["method"] not in LLM_METHODS:
            continue
        disclosure_record, _ = S.disclosure_part(full)
        problems = S.check(disclosure_text(rec["summary"]), disclosure_record)
        word = any(p.startswith(B.OFFICIAL_WORD) for p in problems)
        number = any(p.startswith(B.OFFICIAL_NUMBER) for p in problems)
        if problems:
            out["records"] += 1
            out["word"] += word
            out["number"] += number
            out["tickers"].append(rec["ticker"])
    return out


def transitions(title_report: list[dict], body_report: list[dict]) -> dict:
    def kind(row):
        return "LLM" if row["method"] in LLM_METHODS else "템플릿"
    counts = Counter(f"{kind(t)}→{kind(b)}" for t, b in zip(title_report, body_report)
                     if t["n_sources"] > t["n_news"])
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# 표
# ---------------------------------------------------------------------------

METHOD_LABEL = {"llm": "LLM", "llm_retry": "LLM(재작성 후)", "template_fallback": "템플릿 대체"}


def _cell_summary(rec: dict, row: dict) -> str:
    label = METHOD_LABEL.get(row["method"], row["method"])
    text = html.escape(disclosure_text(rec["summary"]))
    reasons = ""
    if row["method"] == "template_fallback":
        tried = html.escape(row["attempts"][-1]["summary"])
        why = "<br>".join(html.escape(p) for p in row["attempts"][-1]["problems"])
        reasons = f"<div class='tried'><b>마지막 LLM 시도(버림)</b><br>{tried}<div class='why'>{why}</div></div>"
    return f"<div class='m {row['method']}'>{label}</div><div>{text}</div>{reasons}"


def build_rows(inputs, title_out, title_report, body_out, body_report, excerpts, names):
    rows = []
    for full, t_rec, t_row, b_rec, b_row in zip(inputs, title_out, title_report, body_out, body_report):
        if t_row["n_sources"] <= t_row["n_news"]:
            continue
        sources = [s for s in full["sources"] if s.get("type", "disclosure") != "news"]
        rows.append({"full": full, "sources": sources, "title": (t_rec, t_row), "body": (b_rec, b_row),
                     "name": names.get(full["ticker"], "")})
    rows.sort(key=lambda r: r["full"]["ticker"])
    return rows


def render_html(rows: list[dict], excerpts: dict[str, dict], heading: str) -> str:
    style = """
body{font-family:'Malgun Gothic',sans-serif;font-size:13px;margin:16px;color:#222}
table{border-collapse:collapse;width:100%;table-layout:fixed}
th,td{border:1px solid #ccc;padding:6px;vertical-align:top;word-break:break-all}
th{background:#f2f2f2;position:sticky;top:0}
col.a{width:11%}col.b{width:22%}col.c{width:22%}col.d{width:45%}
.m{font-weight:bold;margin-bottom:4px}.llm,.llm_retry{color:#11603a}.template_fallback{color:#9a4a00}
.tried{margin-top:6px;padding:4px;background:#fff6e8;font-size:12px}.why{color:#9a4a00;margin-top:4px}
pre{white-space:pre-wrap;margin:2px 0 8px;max-height:260px;overflow:auto;background:#fafafa;padding:4px;font-size:12px}
.src{font-weight:bold;margin-top:4px}.note{color:#555;margin:6px 0 12px}
"""
    head = (f"<h2>{html.escape(heading)}</h2><div class='note'>공시 원문 발췌가 들어 있는 로컬 파일이다. Git·공개 저장소에 "
            "올리지 않는다. 읽을 때 볼 것: 문장마다 인용 공시 본문과 맞는지, 숫자가 맞는 칸(항목)에서 왔는지, 본문판이 "
            "제목판보다 실제로 더 알려 주는지. 자동 검사는 숫자·낱말이 발췌 어딘가에 있는지만 본다.</div>")
    body = ["<table><colgroup><col class='a'><col class='b'><col class='c'><col class='d'></colgroup>",
            "<tr><th>종목·공시</th><th>제목판 (12/4 공식 산출본과 같음)</th><th>본문판</th><th>본문 발췌</th></tr>"]
    for i, row in enumerate(rows, 1):
        full = row["full"]
        src = "<br>".join(f"[{s['n']}] {s['timestamp'][:10]} {html.escape(s['title'])}" for s in row["sources"])
        info = f"<b>{i}. {full['ticker']} {html.escape(row['name'])}</b><br>{full['signal_type']}<br><br>{src}"
        parts = []
        for s in row["sources"]:
            ex = excerpts.get(s["id"], {})
            meta = (f"{ex.get('chars', 0)}자" + (f" / 원문 {ex.get('full_chars')}자에서 자름" if ex.get("truncated") else "")
                    if ex.get("status") == "ok" else "원문 받지 못함(DART 014)")
            parts.append(f"<div class='src'>[{s['n']}] {html.escape(s['title'])} · {s['id']} · {meta}</div>"
                         f"<pre>{html.escape(ex.get('excerpt', ''))}</pre>")
        body.append(f"<tr><td>{info}</td><td>{_cell_summary(*row['title'])}</td><td>{_cell_summary(*row['body'])}</td>"
                    f"<td>{''.join(parts)}</td></tr>")
    body.append("</table>")
    return f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>{html.escape(heading)}</title>" \
           f"<style>{style}</style></head><body>{head}{''.join(body)}</body></html>"


def write_csv(path: Path, rows: list[dict], excerpts: dict[str, dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["번호", "종목코드", "종목명", "공시", "제목판_방법", "제목판_요약", "본문판_방법", "본문판_요약",
                    "본문판_버린_시도", "본문판_위반", "본문_발췌", "판정_제목판", "판정_본문판", "메모"])
        for i, row in enumerate(rows, 1):
            (t_rec, t_row), (b_rec, b_row) = row["title"], row["body"]
            tried = b_row["attempts"][-1] if b_row["method"] == "template_fallback" else None
            w.writerow([i, row["full"]["ticker"], row["name"],
                        "\n".join(f"[{s['n']}] {s['timestamp'][:10]} {s['title']}" for s in row["sources"]),
                        t_row["method"], disclosure_text(t_rec["summary"]), b_row["method"],
                        disclosure_text(b_rec["summary"]), tried["summary"] if tried else "",
                        "\n".join(tried["problems"]) if tried else "",
                        "\n\n".join(f"[{s['n']}] {excerpts.get(s['id'], {}).get('excerpt', '')}" for s in row["sources"]),
                        "", "", ""])


def read_names(path: Path | None) -> dict[str, str]:
    if not path:
        return {}
    import pandas as pd

    frame = pd.read_parquet(path, columns=["ticker", "name", "delisting_date"])
    frame = frame.sort_values("delisting_date", na_position="last")
    return dict(zip(frame["ticker"], frame["name"]))


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="제목판·본문판 비교")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--official", type=Path, required=True)
    ap.add_argument("--excerpts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tickers", type=Path)
    args = ap.parse_args(argv)

    run = json.loads((args.run / "run_meta.json").read_text(encoding="utf-8"))
    date = run["date"]
    inputs = read_jsonl(Path(run["input"]))
    arms = {}
    for arm in ("title", "body"):
        out = read_jsonl(args.run / arm / f"{date}.jsonl")
        report = json.loads((args.run / arm / f"{date}.report.json").read_text(encoding="utf-8"))["records"]
        arms[arm] = (out, report)
    official_sha = hashlib.sha256(args.official.read_bytes()).hexdigest()
    excerpt_rows = read_jsonl(args.excerpts)
    excerpts = {r["receipt"]: r for r in excerpt_rows}

    summary = {
        "date": date, "input_sha256": run["input_sha256"], "excerpts_sha256": run["excerpts_sha256"],
        "code_commit": run["code_commit"], "git_dirty": run["git_dirty"], "model": run["model"],
        "revision": run["revision"], "max_new_tokens": run["max_new_tokens"], "gpu": run["gpu"],
        "torch": run["torch"], "transformers": run["transformers"],
        "model_loaded_gib": round(run["model_loaded_bytes"] / 2**30, 2),
        "official_sha256": official_sha,
        "title_matches_official": run["arms"]["title"]["output_sha256"] == official_sha,
        "excerpts": {"receipts": len(excerpt_rows), "ok": sum(r["status"] == "ok" for r in excerpt_rows),
                     "truncated": sum(r["truncated"] for r in excerpt_rows),
                     "chars_median": statistics.median(r["chars"] for r in excerpt_rows if r["status"] == "ok"),
                     "missing": [r["receipt"] for r in excerpt_rows if r["status"] != "ok"]},
        "arms": {arm: arm_stats(*arms[arm], run["arms"][arm], inputs) for arm in arms},
        "transitions": transitions(arms["title"][1], arms["body"][1]),
        "body_only_content": body_only_content(*arms["body"], inputs),
    }

    names = read_names(args.tickers)
    rows = build_rows(inputs, *arms["title"], *arms["body"], excerpts, names)
    picked = sorted(random.Random(SEED).sample(range(len(rows)), min(SAMPLE, len(rows))))
    sample = [rows[i] for i in picked]
    summary["sample"] = {"seed": SEED, "population": len(rows), "tickers": [r["full"]["ticker"] for r in sample],
                         "transitions": transitions([r["title"][1] for r in sample], [r["body"][1] for r in sample])}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.out / "compare_20.html").write_text(
        render_html(sample, excerpts, f"M6 근거 요약 제목판·본문판 표본 {len(sample)}건 ({date}, seed {SEED})"),
        encoding="utf-8")
    write_csv(args.out / "compare_20.csv", sample, excerpts)
    (args.out / "compare_all.html").write_text(
        render_html(rows, excerpts, f"M6 근거 요약 제목판·본문판 전체 {len(rows)}건 ({date})"), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sample"}, ensure_ascii=False, indent=1))
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
