"""M6 근거 요약 본문판 실험 (PM, 2026-12-07). 공식 src/rag/summarize.py는 바꾸지 않는다.

공식(제목판)은 공시 제목과 날짜만 LLM에 넣고, 요약 낱말·숫자를 인용 공시 제목에서 찾는다. 본문판은 공시마다
본문 발췌(excerpts.py, 2,000자 안팎)를 함께 넣고, 낱말·숫자를 '인용 공시의 제목+본문'에서 찾는다.

공식 모듈을 import해 그대로 쓰는 것
- 요약 흐름 `summarize_records`(공시만 LLM, 뉴스 줄 그대로, 위반이면 이유를 알려 1회 재작성 → 그래도 위반이면 템플릿)
- 검사 `check` 전체: 3문장·출처 번호·평서문·모든 출처 인용·금지 표현·정정·철회·취소·연장·정정 상태·공시 주체·
  미확정 등 문맥. 금지 표현 예외와 정정·주체·문맥 검사는 지금처럼 '제목' 기준이다. 본문을 기준에 넣으면
  본문의 '투자위험·하락·기대·연장' 같은 말이 허용돼 그 검사들이 풀리기 때문이다.
- 모델 읽기 `load_generator`, 정리 `clean`, 출력 `write_outputs`, 같은 revision·탐욕 디코딩·최대 160토큰

본문판에서 바꾸는 것 (실행하는 동안에만 공식 모듈의 SYSTEM·user_prompt·check를 바꿔 끼우고 끝나면 되돌린다)
1. SYSTEM_BODY: 공식 SYSTEM에서 규칙 1(제목·날짜 → 제목·날짜·본문 발췌의 사실만)과 규칙 7(숫자 금지 →
   발췌의 숫자를 표기 그대로만)과 예시 입력·출력만 바꾼다.
2. body_user_prompt: 공시 줄 아래에 '본문 발췌:'를 붙인다. 원문을 받지 못한 공시는 '(받지 못함)'.
3. body_check: 공식 check를 돌린 뒤 두 항목만 본문 기준 결과로 바꾼다.
   - 낱말: 공식 규칙(제목에 그대로 있거나 글자 사이 4자 이내로 순서대로 있음)으로 제목에 없으면, 인용 공시
     본문에 '그대로' 있는지 본다. 본문에는 글자 사이를 띄우는 규칙을 쓰지 않는다(2,000자에선 거의 다 맞음).
     숫자는 낱말 검사에서 빼고 아래 숫자 검사로 본다.
   - 숫자: 공식은 \\d+로 쪼개(1,234,567 → 1·234·567) 모든 출처 제목·날짜에서 찾는다. 본문판은 쉼표 자릿수를 뺀
     전체 숫자(소수 포함)를, 그 문장이 인용한 공시의 제목·날짜·본문에서만 찾는다. 단위 환산(25억)은 위반이다.

중간 저장 (12/8 추가, run_arm_checkpointed): 판 안에서 약 10분(SAVE_EVERY)마다 끝난 레코드를
<출력>/<판>/<날짜>.partial.jsonl에 덧붙이고, 판이 끝날 때마다 run_meta.json을 쓴다. 같은 명령을 다시 실행하면
끝난 판은 건너뛰고, 중간 저장된 레코드 다음부터 이어 돌린다. 날짜·입력·발췌·코드 커밋·미커밋 여부가 다르면 멈춘다.
판의 seconds는 레코드별 시간의 합이다(이어 돌린 사이는 빠진다). VRAM 최대는 구간별 최대 중 큰 값이다.

사용 (저장소 루트, CUDA 환경 — 공식 summarize 실행과 같은 Python·패키지 경로):
    python -B reports/20261207_PM_m6_body_summary/body_summary.py --date 2026-12-04 --input <근거 JSONL> \\
        --excerpts <excerpts.jsonl> --model-dir <qwen3-1.7b-70d244c> --extra-path <pydeps> --out <출력 폴더>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag import summarize as S  # noqa: E402

OFFICIAL_CHECK = S.check            # body_mode가 S.check를 바꿔 끼우므로 공식 함수를 따로 잡아 둔다

SYSTEM_BODY = (
    "너는 한국 상장사 공시 목록을 요약하는 도우미다. 다음 규칙을 반드시 지켜라.\n"
    "1. 아래 번호가 붙은 공시의 제목·날짜와 '본문 발췌'에 적힌 사실만 쓴다. 발췌에 없는 이유·금액·결과·해석을 만들지 않는다.\n"
    "2. 한국어 평서문 1~3문장으로 쓴다. 같은 종류의 공시는 한 문장으로 묶어도 된다.\n"
    "3. 모든 문장은 근거 공시 번호로 끝낸다. 예: '자기주식 취득 결정을 공시했다 [1].'\n"
    "4. 주가·가격 전망, 매수·매도 권유, 투자 의견, 좋다·나쁘다 같은 평가를 쓰지 않는다.\n"
    "5. 모든 공시 번호를 한 번 이상 인용한다. 제목을 그대로 옮기지 말고 '~을 공시했다' 형태의 문장으로 쓴다.\n"
    "6. 정정 공시를 인용하면 문장에 '정정'을 쓴다.\n"
    "7. 금액·수량·비율·날짜를 쓸 때는 본문 발췌에 적힌 숫자를 그대로 옮긴다. 단위를 바꾸거나 반올림하지 않는다.\n"
    "8. 요약만 출력한다. 머리말, 목록 기호, 설명을 붙이지 않는다.\n"
    "9. 제목의 '종속회사의 주요경영사항'·'자회사의 주요경영사항'은 해당 회사가 주체임을 문장에 남긴다.\n\n"
    "예시 입력:\n[1] 2024-05-10 주식소각결정\n본문 발췌:\n1. 소각할 주식의 종류와 수 | 보통주식 (주) | 1,000,000\n"
    "[2] 2024-05-08 [기재정정]유형자산양수결정\n본문 발췌:\n정정사유 | 양수 예정일 변경\n"
    "[3] 2024-05-08 자기주식처분결과보고서\n본문 발췌: (받지 못함)\n"
    "예시 출력:\n보통주식 1,000,000주 소각 결정을 공시했다 [1]. 유형자산 양수 결정 공시를 정정했다 [2]. "
    "자기주식 처분 결과를 보고했다 [3].\n"
    "제목에 '정정'이 없는 공시를 정정했다고 쓰지 마라.\n"
    "(예시의 내용은 다른 요약에 쓰지 마라. 실제 입력의 공시만 요약한다.)"
)

NO_BODY = "(받지 못함)"
ARM_MAX_NEW_TOKENS: dict[str, int] = {}          # 판별 출력 한도 기록용 (v2가 body_v2 = 256을 넣는다)
OFFICIAL_WORD = "인용 공시 제목에 없는 말"
OFFICIAL_NUMBER = "출처에 없는 숫자"
BODY_WORD = "인용 공시 제목·본문에 없는 말"
BODY_NUMBER = "인용 공시 제목·본문에 없는 숫자"

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")


# ---------------------------------------------------------------------------
# 숫자
# ---------------------------------------------------------------------------

def _canon(token: str) -> str:
    """'0042,550'·'42550.0' 같은 표기를 비교용 문자열로 (앞자리 0, 소수 끝 0 제거)."""
    whole, _, frac = token.partition(".")
    whole = str(int(whole)) if whole else "0"
    frac = frac.rstrip("0")
    return f"{whole}.{frac}" if frac else whole


def sentence_numbers(text: str) -> list[str]:
    """문장(출처 번호 뺀)의 숫자. 자릿수 쉼표(1,234,567)는 한 숫자, 그 밖의 쉼표는 숫자 나열로 본다."""
    out = []
    for m in NUMBER.finditer(S._CITE.sub(" ", text)):
        token = m.group(0).rstrip(",")
        parts = [token.replace(",", "")] if THOUSANDS.fullmatch(token) else [p for p in token.split(",") if p]
        out += [_canon(p) for p in parts]
    return out


def source_numbers(text: str) -> set[str]:
    """출처(제목·날짜·본문)에 있는 숫자. 문장 쪽 규칙에 더해, 점으로 이은 날짜(2026.11.24)의 각 부분도 넣는다.

    자릿수 쉼표 숫자의 쪼갠 조각(1,234,567의 234)은 넣지 않는다.
    """
    found = set()
    for m in NUMBER.finditer(text):
        token = m.group(0).rstrip(",")
        parts = [token.replace(",", "")] if THOUSANDS.fullmatch(token) else [p for p in token.split(",") if p]
        for part in parts:
            found.add(_canon(part))
            if "." in part:
                found |= {_canon(p) for p in part.split(".") if p}
    return found


# ---------------------------------------------------------------------------
# 낱말
# ---------------------------------------------------------------------------

def _in_body(raw: str, body: str) -> bool:
    """공식 unsupported_tokens와 같은 세 형태(낱말·'했다' 앞말·조사 뗀 말) 중 하나가 본문에 그대로 있으면 참."""
    word = S._norm(raw)
    forms = [word, S._PARTICLE.sub("", word)]
    if word.endswith(("했다", "하고")):
        forms.append(S._VERB_TAIL.sub("", word[:-2]))
    return any(f and (f in S._FUNCTION_WORDS or f in body) for f in forms)


def unsupported_body_tokens(sentence: str, titles: str, bodies: str) -> list[str]:
    """제목 기준(공식 규칙)으로도, 본문 기준(그대로 있음)으로도 근거가 없는 낱말. 숫자는 빼고 본다."""
    text = NUMBER.sub(" ", S._CITE.sub(" ", sentence))
    body = S._norm(bodies)
    return [raw for raw in S.unsupported_tokens(text, titles) if not _in_body(raw, body)]


# ---------------------------------------------------------------------------
# 프롬프트와 검사
# ---------------------------------------------------------------------------

def body_user_prompt(record: dict, bodies: dict[str, str]) -> str:
    """공식 user_prompt와 같은 틀에 공시마다 '본문 발췌:'를 붙인다."""
    sources = record["sources"]
    lines = [f"신호일: {record['date']}", "공시 목록:"]
    for s in sources:
        lines.append(f"[{s['n']}] {s['timestamp'][:10]} {s['title']}")
        body = bodies.get(s["id"], "")
        lines.append(f"본문 발췌:\n{body}" if body else f"본문 발췌: {NO_BODY}")
    context = S._disclosure_context([source["title"] for source in sources])
    if context:
        lines.append(f"다음 표현은 해당 공시를 인용하는 문장에 남겨라: {', '.join(context)}.")
    lines.append("위 공시를 규칙에 따라 요약하라.")
    return "\n".join(lines)


def body_check(summary: str, record: dict, bodies: dict[str, str]) -> list[str]:
    """공식 check에서 낱말·숫자 두 항목만 '인용 공시 제목+본문' 기준으로 바꾼 위반 목록."""
    problems = OFFICIAL_CHECK(summary, record)
    text = summary.strip()
    if not text:
        return problems
    problems = [p for p in problems if not p.startswith((OFFICIAL_WORD, OFFICIAL_NUMBER))]
    by_n = {int(s["n"]): s for s in record["sources"]}
    for part in S.sentences(text):
        cites = {int(c) for c in S._CITE.findall(part)}
        if not cites or not cites <= set(by_n) or not re.search(r"\[\d+\]\s*[.。]?$", part):
            continue                                       # 공식 check가 이미 위반으로 잡았다
        cited = [by_n[n] for n in sorted(cites)]
        titles = " ".join(s["title"] for s in cited)
        texts = " ".join(bodies.get(s["id"], "") for s in cited)
        missing = unsupported_body_tokens(part, titles, texts)
        if missing:
            problems.append(f"{BODY_WORD} {missing}: {part[:40]}")
        allowed = source_numbers(" ".join(f"{s['title']} {s['timestamp'][:10]} {bodies.get(s['id'], '')}"
                                          for s in cited))
        for num in dict.fromkeys(sentence_numbers(part)):
            if num not in allowed:
                problems.append(f"{BODY_NUMBER} '{num}': {part[:40]}")
    return problems


@contextmanager
def body_mode(bodies: dict[str, str]):
    """공식 모듈의 SYSTEM·user_prompt·check를 본문판으로 잠시 바꾼다. 끝나면(예외가 나도) 되돌린다."""
    saved = S.SYSTEM, S.user_prompt, S.check
    S.SYSTEM = SYSTEM_BODY
    S.user_prompt = lambda record: body_user_prompt(record, bodies)
    S.check = lambda summary, record: body_check(summary, record, bodies)
    try:
        yield
    finally:
        S.SYSTEM, S.user_prompt, S.check = saved


def run_arm(arm: str, records: list[dict], generate, bodies: dict[str, str] | None = None):
    """arm='title'은 공식 summarize_records 그대로, 'body'는 body_mode 안에서 같은 함수를 부른다."""
    if arm == "title":
        return S.summarize_records(records, generate)
    if arm == "body":
        with body_mode(bodies or {}):
            return S.summarize_records(records, generate)
    raise ValueError(f"arm은 title·body: {arm}")


def read_bodies(path: Path) -> dict[str, str]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["receipt"]: r["excerpt"] for r in rows if r["status"] == "ok" and r["excerpt"]}


# ---------------------------------------------------------------------------
# GPU 실행
# ---------------------------------------------------------------------------

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


SAVE_EVERY = 600       # 초. 중간 저장 간격 (PM 요청 12/8: 약 10분에 한 번)
SAME_RUN = ("date", "input_sha256", "excerpts_sha256", "code_commit", "summarize_sha256", "model", "revision")


def _read_partial(path: Path, records: list[dict], stamp: dict) -> list[dict]:
    """중간 저장 파일을 읽는다. 쓰다 꺼진 마지막 줄은 버린다. 다른 입력·코드·판으로 쓴 파일이면 멈춘다."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    done = []
    for n, line in enumerate(lines):
        try:
            done.append(json.loads(line))
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise
    for i, row in enumerate(done):
        if row["stamp"] != stamp or row["i"] != i or i >= len(records) or row["ticker"] != records[i]["ticker"]:
            raise SystemExit(f"{path}: 다른 입력·코드·판의 중간 저장이다 ({i + 1}번째 줄). 지우거나 새 --out을 쓴다")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in done), encoding="utf-8")
    tmp.replace(path)
    return done


def run_arm_checkpointed(arm: str, records: list[dict], generate, bodies: dict[str, str] | None, calls: list,
                         folder: Path, date: str, stamp: dict, peak=lambda: (None, None),
                         save_every: float = SAVE_EVERY, clock=time.time) -> list[dict]:
    """run_arm을 레코드 하나씩 부르고, save_every초가 지날 때마다 끝난 레코드를 중간 저장 파일에 덧붙인다.

    다시 실행하면 저장된 레코드는 건너뛰고 이어 돌린다. 공식 summarize_records는 레코드마다 따로 생성하고
    레코드끼리 상태를 나누지 않으므로, 이어 돌린 출력은 한 번에 돌린 출력과 같다(탐욕 디코딩).
    Python 예외(Ctrl+C 포함)로 멈추면 그때까지 끝난 레코드를 저장한다. 전원이 꺼지면 마지막 저장 뒤 것은 잃는다.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{date}.partial.jsonl"
    done = _read_partial(path, records, stamp)
    if done:
        print(f"{arm}: 중간 저장 {len(done)}/{len(records)}건에서 이어 돌림", flush=True)
    segment = 1 + max((row["segment"] for row in done), default=0)
    pending: list[dict] = []

    def save():
        if pending:
            with path.open("a", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pending))
                fh.flush()
                os.fsync(fh.fileno())
            done.extend(pending)
            pending.clear()

    last = clock()
    try:
        for i in range(len(done), len(records)):
            before, start = len(calls), clock()
            out, report = run_arm(arm, [records[i]], generate, bodies)
            alloc, reserved = peak()
            pending.append({"i": i, "ticker": records[i]["ticker"], "segment": segment,
                            "sec": round(clock() - start, 2), "record": out[0], "report": report[0],
                            "calls": calls[before:], "max_memory_allocated": alloc,
                            "max_memory_reserved": reserved, "stamp": stamp})
            if clock() - last >= save_every:
                save()
                last = clock()
                print(f"{arm}: 중간 저장 {len(done)}/{len(records)}건", flush=True)
    finally:
        save()
    return done


def _instrument(generate, tok, calls: list):
    """생성 함수는 그대로 두고 입력·출력 토큰 수와 시간만 잰다(출력 토큰은 디코딩 글자를 다시 토큰화한 추정)."""
    def wrapped(messages):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        start = time.time()
        raw = generate(messages)
        calls.append({"in_tokens": len(tok(prompt).input_ids), "out_tokens": len(tok(raw, add_special_tokens=False).input_ids),
                      "sec": round(time.time() - start, 2)})
        return raw
    return wrapped


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="M6 근거 요약 본문판 실험")
    ap.add_argument("--date", required=True)
    ap.add_argument("--input", type=Path, required=True, help="M6 근거 JSONL (12/4 보강판)")
    ap.add_argument("--excerpts", type=Path, required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--extra-path")
    ap.add_argument("--out", type=Path, required=True, help="출력 폴더 (Git 제외 경로). title/·body/ 아래에 쓴다")
    ap.add_argument("--arms", default="title,body")
    args = ap.parse_args(argv)

    records = S.read_records(args.input)
    bodies = read_bodies(args.excerpts)
    generate = S.load_generator(args.model_dir, args.extra_path)
    import torch
    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout
    run = {"date": args.date, "input": str(args.input), "input_sha256": _sha(args.input),
           "excerpts": str(args.excerpts), "excerpts_sha256": _sha(args.excerpts), "bodies": len(bodies),
           "code_commit": commit, "git_dirty": bool(dirty.strip()),
           "summarize_sha256": _sha(ROOT / "src" / "rag" / "summarize.py"),
           "model": S.MODEL_ID, "revision": S.MODEL_REVISION, "max_new_tokens": S.MAX_NEW_TOKENS,
           "decoding": "greedy, enable_thinking=False", "torch": torch.__version__,
           "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
           "model_loaded_bytes": torch.cuda.memory_allocated(), "arms": {}}
    meta_path = args.out / "run_meta.json"
    if meta_path.exists():                       # 앞 실행이 판 몇 개를 끝내고 꺼졌다
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        if [prev.get(k) for k in SAME_RUN] != [run[k] for k in SAME_RUN]:
            raise SystemExit(f"{meta_path}: 날짜·입력·발췌·코드가 다른 실행 기록이 있다. 새 --out을 쓴다")
        run["arms"], run["git_dirty"] = prev["arms"], prev["git_dirty"] or run["git_dirty"]
    for arm in args.arms.split(","):
        folder, limit = args.out / arm, ARM_MAX_NEW_TOKENS.get(arm, S.MAX_NEW_TOKENS)
        output = folder / f"{args.date}.jsonl"
        if arm in run["arms"] and output.exists() and _sha(output) == run["arms"][arm]["output_sha256"]:
            print(f"{arm}: 실행 기록에 끝난 판으로 있음 → 건너뜀", flush=True)
            continue
        calls: list = []
        torch.cuda.reset_peak_memory_stats()
        stamp = {"arm": arm, "date": args.date, "input_sha256": run["input_sha256"],
                 "excerpts_sha256": run["excerpts_sha256"], "code_commit": commit,
                 "git_dirty": bool(dirty.strip()), "max_new_tokens": limit}
        done = run_arm_checkpointed(arm, records, _instrument(generate, tok, calls), bodies, calls, folder,
                                    args.date, stamp,
                                    peak=lambda: (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
        out, report = [row["record"] for row in done], [row["report"] for row in done]
        seconds = round(sum(row["sec"] for row in done), 1)     # 레코드별 시간의 합 (이어 돌린 사이는 빠진다)
        meta = {"date": args.date, "input": str(args.input), "model": S.MODEL_ID, "revision": S.MODEL_REVISION,
                "max_new_tokens": limit, "decoding": "greedy, enable_thinking=False", "seconds": seconds,
                "arm": arm}
        path = S.write_outputs(args.date, out, report, meta, folder)
        run["arms"][arm] = {"seconds": seconds, "output_sha256": _sha(path),
                            "max_memory_allocated": max((row["max_memory_allocated"] for row in done), default=0),
                            "max_memory_reserved": max((row["max_memory_reserved"] for row in done), default=0),
                            "max_new_tokens": limit, "calls": [c for row in done for c in row["calls"]],
                            "segments": len({row["segment"] for row in done}), "save_every_sec": SAVE_EVERY}
        meta_path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")   # 판마다 쓴다
        (folder / f"{args.date}.partial.jsonl").unlink()
        counts = {m: sum(r["method"] == m for r in report) for m in sorted({r["method"] for r in report})}
        print(f"{arm}: {len(out)}건 {counts} {seconds}초 → {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
