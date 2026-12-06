"""공시 원문(document.xml)에서 텍스트를 뽑아 공시마다 2,000자 안팎의 본문 발췌를 만든다 (실험, PM).

원문은 두 형식이다.
- DART 서식(dart4.xsd XML): DOCUMENT > BODY > (LIBRARY >) SECTION-1 > TITLE·P·TABLE(TR > TH·TD·TE·TU)
- 거래소 공시 서식(HTML): html > body > table(tr > td) — 접수번호 9~10번째 자리가 80·90인 공시

규칙(서식마다 핵심 표를 고르지 않고 모든 공시에 같은 규칙을 쓴다):
1. style·script·head와 DART 표지(COVER, '귀중'·'대표이사'가 함께 있는 LIBRARY 안 표지 표)는 뺀다.
2. 표는 행마다 칸 글자를 ' | '로 이어 한 줄로 만들고, 빈 칸은 뺀다(같은 값이 이어져도 남긴다: 시작일=종료일).
3. 표 밖 글(P·TITLE·div 등)은 줄로 남긴다. 공백은 하나로 줄이고 빈 줄은 없앤다.
4. 문서 순서대로 줄을 붙여 2,000자에서 멈춘다. 넘치는 줄은 남은 자리가 200자 이상이면 그만큼만 잘라 넣고,
   200자 미만이면 넣지 않는다(긴 서술 칸 하나가 발췌를 일찍 끝내지 않게).

표준 라이브러리만 쓴다. 원문 파일은 읽기만 하고, 발췌는 --store 폴더(Git 제외)에 쓴다.

사용 (저장소 루트):
    python -I reports/20261207_PM_m6_body_summary/excerpts.py --store <원문 보관 폴더> [--limit 2000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

LIMIT = 2000
CELL_TAGS = {"td", "th", "te", "tu"}
BLOCK_TAGS = {"p", "title", "div", "br", "h1", "h2", "h3", "h4", "li", "document-name", "pgbrk", "section-1",
              "section-2", "section-3", "table", "table-group"}
SKIP_TAGS = {"style", "script", "head", "cover", "cover-title", "company-name", "formula-version"}


class _Text(HTMLParser):
    """표는 행 단위 한 줄, 표 밖 글은 블록 단위 줄로 모은다."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.buf: list[str] = []          # 표 밖 글
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.skip = 0

    def _flush(self):
        text = _space("".join(self.buf))
        if text:
            self.lines.append(text)
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip += 1
            return
        if self.skip:
            return
        if tag == "tr":
            self._flush()
            self.row = []
        elif tag in CELL_TAGS and self.row is not None:
            self.cell = []
        elif tag == "br":
            if self.cell is not None:
                self.cell.append(" ")
            else:
                self._flush()
        elif tag in BLOCK_TAGS and self.cell is None:
            self._flush()

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag in CELL_TAGS and self.cell is not None and self.row is not None:
            text = _space("".join(self.cell))
            if text:
                self.row.append(text)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.lines.append(" | ".join(self.row))
            self.row = None
        elif tag in BLOCK_TAGS and self.cell is None:
            self._flush()

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif self.row is None:
            self.buf.append(data)

    def close(self):
        super().close()
        self._flush()


def _space(text: str) -> str:
    return re.sub(r"[\s　\xa0]+", " ", text).strip()


def document_text(raw: str) -> str:
    """원문 XML·HTML 문자열을 줄 단위 텍스트로 바꾼다."""
    raw = re.sub(r"<\?xml[^>]*\?>", "", raw)
    raw = _drop_cover_library(raw)
    parser = _Text()
    parser.feed(raw)
    parser.close()
    return "\n".join(line for line in parser.lines if line)


def _drop_cover_library(raw: str) -> str:
    """DART 주요사항보고서 등은 첫 LIBRARY 안 SECTION이 표지(제출처·회사명·대표이사·주소)다. 그 LIBRARY를 뺀다.

    표지 판정: LIBRARY 안 글(공백 제거)에 '귀중'과 '대표이사'가 함께 있다(금융위원회·거래소 귀중 + 회사 정보 표).
    """
    match = re.search(r"<LIBRARY>(.*?)</LIBRARY>", raw, flags=re.S)
    if match:
        inner = re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", match.group(1)))
        if "귀중" in inner and "대표이사" in inner:
            return raw[:match.start()] + raw[match.end():]
    return raw


MIN_PARTIAL = 200


def excerpt(text: str, limit: int = LIMIT) -> tuple[str, bool]:
    """(발췌, 잘렸는지). 줄을 붙이다 limit에서 멈추고, 넘치는 줄은 남은 자리가 MIN_PARTIAL 이상일 때만 잘라 넣는다."""
    lines, size = [], 0
    for line in text.splitlines():
        sep = 1 if lines else 0
        if size + sep + len(line) > limit:
            room = limit - size - sep
            if room >= MIN_PARTIAL or not lines:
                lines.append(line[:max(room, 0)])
            return "\n".join(lines), True
        lines.append(line)
        size += sep + len(line)
    return "\n".join(lines), False


def read_document(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8", "cp949"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def build(store: Path, limit: int = LIMIT) -> list[dict]:
    receipts = (store / "receipts.txt").read_text(encoding="utf-8").split()
    rows = []
    for receipt in receipts:
        path = store / "documents" / f"{receipt}.xml"
        if not path.exists():
            rows.append({"receipt": receipt, "status": "no_document", "excerpt": "", "chars": 0, "full_chars": 0,
                         "truncated": False, "xml_sha256": None})
            continue
        text = document_text(read_document(path))
        body, truncated = excerpt(text, limit)
        rows.append({"receipt": receipt, "status": "ok" if body else "empty", "excerpt": body, "chars": len(body),
                     "full_chars": len(text), "truncated": truncated,
                     "xml_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=LIMIT)
    args = ap.parse_args(argv)
    rows = build(args.store, args.limit)
    out = args.store / "excerpts.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts = {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}
    print(f"발췌 {len(rows)}건 {counts}, 잘림 {sum(r['truncated'] for r in rows)}건 → {out}")
    print(f"SHA-256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
