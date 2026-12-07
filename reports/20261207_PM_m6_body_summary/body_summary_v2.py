"""M6 근거 요약 본문판 v2 (PM, 2026-12-07). v1(body_summary.py) 결과를 보고 고친 조건이다. 공식 모듈은 그대로다.

v1에서 본 문제와 v2에서 바꾼 것
1. 맞는 요약을 버림 — 본문 낱말 검사가 '11월 30일부터', '개최한', '예정이다', '것을' 같은 문법 형태를 출처에 없는
   말로 봤다. → 날짜·숫자 표현(뒤 단위·조사 포함)은 낱말 검사에서 빼고 따로 본다. 낱말은 끝(조사·어미·활용)을
   떼어 본 형태로도 찾는다. 뗀 말이 2글자 미만이면 본문에서 찾지 않는다(한 글자는 2,000자 어디에나 있다).
2. 틀린 요약이 통과 — 숫자가 발췌 어딘가에만 있으면 통과해, 실적기간 시작일(11/1)을 공시일처럼 쓴 요약이 통과했다.
   → 날짜: 공시일은 요약에 쓰지 않는다(출처 목록에 따로 표시). 본문 날짜는 '행사일 2026-11-18'처럼 발췌의 항목명을
     함께 쓸 때만 통과한다. → 숫자: 금액·수량·비율도 그 숫자가 있는 발췌 줄의 항목명 낱말이 문장에 있어야 한다.
   항목명 = 그 줄의 값이 아닌 칸. 값만 있는 줄(표 머리가 위에 따로 있는 표)은 바로 위 두 줄의 칸. 번호 없이 시작하는
   이어진 줄('종료일 | 2030-07-01')은 위 세 줄 안의 번호 줄·제목 줄('5. 계약기간')의 첫 칸도 더한다. 40자 넘는 서술
   칸은 그 값 바로 앞 20자의 낱말. '공시·관련·사항' 같은 일반어는 항목명으로 치지 않는다.
   항목명 낱말은 문장 안에서 그 날짜·숫자 가까이(앞 25자·뒤 12자, 공백·기호·숫자 빼고 센 글자) 있어야 한다.
   공시일과 같은 날짜를 항목명 없이 쓰면 '공시일을 요약에 씀'으로 본다(본문 결정일자와 공시일이 같은 때가 많다).
   공시일과 같은 날짜에는 인용 공시 제목에 있는 낱말을 항목명으로 치지 않는다(제목을 옮기기만 해도 통과하므로).
3. 길어서 잘리거나 형식이 틀림 — 3문장 초과·출처 누락·출력 한도(160토큰) 도달·정정 누락이 있었다.
   → 공시마다 한 문장, 숫자는 공시당 2개까지(지시만, 검사하지 않음), 정정 공시 번호를 프롬프트에 미리 적는다,
     출력 한도 256토큰(본문판만, 실행하는 동안만).

그대로 둔 것: 공식 summarize_records 흐름(1회 재작성 → 템플릿), 공식 check의 나머지 항목(3문장·출처 번호·평서문·
모든 출처 인용·금지 표현·정정·철회·취소·연장·정정 상태·공시 주체·문맥 — 모두 제목 기준), 같은 모델·탐욕 디코딩.

v2 첫 실행(코드 5c7e243, 12/4)에서 LLM 통과가 4건으로 떨어져 한 번 더 고쳤다(이 파일이 고친 판).
- 프롬프트: 예시 출력의 '결정했고 … 이다'를 IR·계약 공시에도 따라 써서('결정했고' 41번) 예시를
  '보통주식 1,000,000주, 소각 예정일 2024-05-20인 주식 소각 결정을 공시했다 [1].' 꼴로 바꿨다. 사실은 '항목명 값'으로
  문장 앞에 두고 '~을 공시했다'로 끝낸다. 발췌에 없는 변화·비교와 발췌에 대한 설명('발췌했다')을 쓰지 말라는 규칙을 더했다.
- 검사기: 단위 없는 숫자·시각 뒤 조사('13:15이며'), 두세 단위('6,480억 원'), '되었고·했으며' 같은 활용형, 숫자가 붙은
  용어('3분기'·'1심'·'중도금1', 발췌에 그대로 있을 때), 로마자 조각('J.P.')을 처리한다. 칸 앞 항목 번호('4. 실시목적'의
  4)는 값으로 치지 않는다.

사용은 body_summary.py와 같다. --arms title,body_v2
"""
from __future__ import annotations

import re
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body_summary as B  # noqa: E402
from body_summary import S  # noqa: E402

MAX_NEW_TOKENS_V2 = 256

SYSTEM_BODY_V2 = (
    "너는 한국 상장사 공시 목록을 요약하는 도우미다. 다음 규칙을 반드시 지켜라.\n"
    "1. 아래 번호가 붙은 공시의 제목과 '본문 발췌'에 적힌 사실만 쓴다. 발췌에 없는 이유·금액·결과·해석을 만들지 않는다.\n"
    "2. 한국어 평서문으로 공시마다 한 문장씩, 모두 3문장 이하로 쓴다. 같은 종류의 공시는 한 문장으로 묶어도 된다. "
    "사실은 '항목명 값' 꼴로 문장 앞에 두고, 문장은 '~을 공시했다'로 끝낸다.\n"
    "3. 모든 문장은 근거 공시 번호로 끝낸다. 예: '처분예정주식 59,880주인 자기주식 처분 결정을 공시했다 [1].'\n"
    "4. 주가·가격 전망, 매수·매도 권유, 투자 의견, 좋다·나쁘다 같은 평가를 쓰지 않는다.\n"
    "5. 모든 공시 번호를 [1]부터 차례로 한 번 이상 인용한다. 제목을 그대로 옮기지 말고 '~을 공시했다' 형태로 쓴다.\n"
    "6. 정정 공시를 인용하면 문장에 '정정'을 쓴다.\n"
    "7. 금액·수량·비율·날짜는 공시마다 가장 중요한 것 2개까지만, 발췌의 항목명 바로 뒤에 발췌 표기 그대로 쓴다. "
    "예: '처분예정주식 59,880주', '행사일 2026-11-18'. 단위를 바꾸거나 반올림하지 않는다. 항목명 없이 날짜·숫자만 "
    "쓰지 않는다.\n"
    "8. 공시일은 쓰지 않는다(출처에 따로 표시된다).\n"
    "9. 발췌에 없는 변화(증가·감소)·비교·이유·평가를 쓰지 않고, 발췌에 대한 설명('발췌했다', '명시되지 않았다')도 "
    "쓰지 않는다. 공시 종류는 제목의 말로 쓴다.\n"
    "10. 요약만 출력한다. 머리말, 목록 기호, 설명을 붙이지 않는다.\n"
    "11. 제목의 '종속회사의 주요경영사항'·'자회사의 주요경영사항'은 해당 회사가 주체임을 문장에 남긴다.\n\n"
    "예시 입력:\n[1] 공시일 2024-05-10 · 주식소각결정\n본문 발췌:\n1. 소각할 주식의 종류와 수 | 보통주식 (주) | 1,000,000\n"
    "7. 소각 예정일 | 2024-05-20\n"
    "[2] 공시일 2024-05-08 · [기재정정]유형자산양수결정\n본문 발췌:\n정정사유 | 양수 예정일 변경\n"
    "[3] 공시일 2024-05-08 · 자기주식처분결과보고서\n본문 발췌: (받지 못함)\n"
    "정정 공시: [2]. 이 번호를 인용하는 문장에는 '정정'을 쓴다.\n"
    "예시 출력:\n보통주식 1,000,000주, 소각 예정일 2024-05-20인 주식 소각 결정을 공시했다 [1]. "
    "유형자산 양수 결정 공시를 정정했다 [2]. 자기주식 처분 결과를 보고했다 [3].\n"
    "제목에 '정정'이 없는 공시를 정정했다고 쓰지 마라.\n"
    "(예시의 내용은 다른 요약에 쓰지 마라. 실제 입력의 공시만 요약한다.)"
)

DATE_NO_LABEL = "항목명 없이 쓴 날짜"
DATE_NOT_IN_BODY = "인용 공시 본문에 없는 날짜"
DATE_IS_DISCLOSURE = "공시일을 요약에 씀"
NUMBER_NO_LABEL = "항목명 없이 쓴 숫자"
NUMBER_NOT_IN_BODY = "인용 공시 제목·본문에 없는 숫자"     # v1의 B.BODY_NUMBER와 같은 문구
WORD_V2 = "인용 공시 제목·본문에 없는 말"                 # v1의 B.BODY_WORD와 같은 문구
RETRY_HINT = {
    DATE_NO_LABEL: "날짜 앞에 발췌의 항목명(예: 행사일·계약기간·소각 예정일)을 붙여라",
    DATE_IS_DISCLOSURE: "공시일은 쓰지 마라",
    NUMBER_NO_LABEL: "숫자 앞에 발췌의 항목명을 붙여라",
}

# 날짜: 2026-11-18 · 2026.11.18 · 2026년 11월 18일 · 11월 18일 · 2026년 11월 (연·일 생략 가능, '월'이 있어야 함)
# 날짜·숫자 뒤에 붙는 조사·어미, 두 개까지 ('까지의', '주이며')
_PARTICLES = r"(?:부터|까지|이며|이고|이다|에는|에서|에|의|은|는|인|이|가|로|으로|을|를|과|와|도){0,2}"
DATE = re.compile(
    r"(?P<y1>\d{4})\s*[-.]\s*(?P<m1>\d{1,2})\s*[-.]\s*(?P<d1>\d{1,2})(?:\s*일(?!시|자|정|간))?" + _PARTICLES
    + r"|(?:(?P<y2>\d{4})\s*년\s*)?(?P<m2>\d{1,2})\s*월(?:\s*(?P<d2>\d{1,2})\s*일)?" + _PARTICLES
)
# 숫자 표현: 숫자 + (단위 1~3개: '억 원', '백만원') + (조사). 단위 없이 조사만 붙어도 된다('13:15이며').
# 뒤에 한글이 바로 이어지면 단위·조사로 보지 않는다(3개최 → 3 + 개최).
_UNITS = r"(?:%|원|주|억|만|천|백|명|개월|개|건|회차|회|차|배|년|월|일|시간|시|분|초|달러)"
NUMBER_EXPR = re.compile(
    r"\d[\d,]*(?:\.\d+)?(?:(?:\s?" + _UNITS + r"){1,3}" + _PARTICLES + r"(?![가-힣])|" + _PARTICLES + r"(?![가-힣]))?")
_ENDINGS = sorted(
    ["되었으며", "되었고", "되었다", "되었음", "됐으며", "됐고", "됐다", "했으며", "했으나", "하였고", "였으며", "이었고",
     "입니다", "됩니다", "합니다", "에서는", "으로는", "까지의", "에서의",
     "이었으며", "이었다", "하였으며", "하였다", "이며", "이고", "이다", "였다", "으로", "하여", "하며", "하고", "했고",
     "했다", "한다", "된다", "되며", "되는", "되어", "로는", "에는", "부터", "까지", "라는",
     "될", "된", "한", "할", "인", "로", "에서", "에게", "을", "를", "이", "가",
     "은", "는", "의", "에", "와", "과", "도"], key=len, reverse=True)
# 내용 없는 말만 더한다. '있다·없다·결정했다' 같은 주장은 넣지 않는다(본문·제목에서 찾아야 한다).
# 떨어져 나온 조사·어미('(10%) 이며'), 수·양을 가리키는 한 글자 말도 넣는다.
FUNCTION_WORDS_V2 = set(S._FUNCTION_WORDS) | {"것", "따른", "따라", "위한", "위해", "통해", "통한", "대해", "관한",
                                              "이다", "제", "전", "후", "원", "인", "이며", "이고", "부터", "까지",
                                              "에서", "까지이며", "까지이다", "입니다", "각", "수", "중", "외", "시",
                                              "주", "모두"}
LABEL_STOP = {"공시", "관련", "관련공시", "관련내용", "사항", "내용", "기타", "참고", "구분", "비고", "해당", "여부", "단위",
              "합계", "주식"}
# 표의 항목 머리: '5. 계약기간', '가. ', '(1)', '①', '-최근 사업연도말'
ITEM_HEAD = re.compile(r"^\s*(?:\d{1,2}\s*[.)]|[가-하]\s*[.)]|\(\d{1,2}\)|[①-⑳]|-)")
NEAR_BEFORE, NEAR_AFTER = 25, 12


# ---------------------------------------------------------------------------
# 날짜·숫자 찾기
# ---------------------------------------------------------------------------

def find_dates(text: str) -> list[tuple[tuple, int, int]]:
    """[((연|None, 월, 일|None), 시작, 끝)]. 끝은 붙은 조사까지."""
    out = []
    for m in DATE.finditer(text):
        y, mo, d = (m["y1"], m["m1"], m["d1"]) if m["m1"] else (m["y2"], m["m2"], m["d2"])
        if not 1 <= int(mo) <= 12 or (d and not 1 <= int(d) <= 31):
            continue
        out.append(((int(y) if y else None, int(mo), int(d) if d else None), m.start(), m.end()))
    return out


def same_date(a: tuple, b: tuple) -> bool:
    return all(x is None or y is None or x == y for x, y in zip(a, b)) and a[1] == b[1]


def _blank(text: str, spans) -> str:
    """spans를 같은 길이의 공백으로 바꾼다(위치가 그대로 남는다)."""
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def without_dates(text: str) -> str:
    return _blank(text, [(s, e) for _, s, e in find_dates(text)])


# ---------------------------------------------------------------------------
# 낱말
# ---------------------------------------------------------------------------

def word_forms(word: str) -> list[str]:
    """비교할 형태: 공식과 같은 셋(그대로·조사 뗀 말·'했다' 앞말)에, 끝(조사·어미·활용)을 1~2번 뗀 2글자 이상 말."""
    forms = [word, S._PARTICLE.sub("", word)]
    if word.endswith(("했다", "하고")):
        forms.append(S._VERB_TAIL.sub("", word[:-2]))
    stem = word
    for _ in range(2):
        cut = next((e for e in _ENDINGS if stem.endswith(e) and len(stem) - len(e) >= 2), None)
        if not cut:
            break
        stem = stem[: -len(cut)]
        forms.append(stem)
    return [f for f in dict.fromkeys(forms) if f]


_TOKEN = re.compile(r"[0-9A-Za-z가-힣ㆍ·・]+")
_UNIT_TAIL = re.compile(r"(?:" + _UNITS + r"){0,3}" + _PARTICLES)      # 단위·조사만 붙은 것은 용어가 아니다


def _is_term(token: str) -> bool:
    """숫자가 낱말의 일부인 말: '중도금1'(글자 뒤 숫자), '3분기'·'1심'(숫자 뒤 단위가 아닌 글자). '59,880주'는 아니다."""
    if re.match(r"[^\d]+\d", token):
        return True
    m = re.fullmatch(r"\d+([가-힣A-Za-z]+)", token)
    return bool(m) and not _UNIT_TAIL.fullmatch(m.group(1))


def term_spans(text: str, title_norm: str, body_norm: str) -> list[tuple[int, int]]:
    """제목·본문에 그대로 있는 숫자 붙은 용어의 위치. 낱말·숫자 검사에서 통째로 인정한다."""
    return [(m.start(), m.end()) for m in _TOKEN.finditer(text)
            if _is_term(m.group(0)) and (S._norm(m.group(0)) in body_norm or S._norm(m.group(0)) in title_norm)]


def unsupported_words_v2(sentence: str, titles: str, bodies: str) -> list[str]:
    text = without_dates(S._CITE.sub(" ", sentence))
    title, body = S._norm(titles), S._norm(bodies)
    text = NUMBER_EXPR.sub(" ", _blank(text, term_spans(text, title, body)))
    missing = []
    for raw in _TOKEN.findall(text):
        word = S._norm(raw)
        if not word:
            continue
        ok = False
        for form in word_forms(word):
            if form in FUNCTION_WORDS_V2 or S._in_title(form, title) or (len(form) >= 2 and form in body) \
                    or (re.fullmatch(r"[a-z]+", form) and form in body):      # 'J.P.' 같은 로마자 조각
                ok = True
                break
        if not ok:
            missing.append(raw)
    return missing


# ---------------------------------------------------------------------------
# 항목명
# ---------------------------------------------------------------------------

def _is_value(cell: str) -> bool:
    return not re.search(r"[가-힣A-Za-z]", cell)


def _label_words(text: str) -> set[str]:
    words = set()
    for raw in re.findall(r"[0-9A-Za-z가-힣ㆍ·・]+", text):
        word = S._norm(raw)
        for form in (word, S._PARTICLE.sub("", word), *word_forms(word)[1:]):
            form = re.sub(r"\d", "", form)          # '중도금1' → '중도금' (비교하는 문장 쪽도 숫자를 뺀다)
            if len(form) >= 2 and form not in LABEL_STOP | FUNCTION_WORDS_V2 and set(form) - set("년월일"):
                words.add(form)
    return words


def labels_for(lines: list[str], idx: int, hit) -> set[str]:
    """lines[idx]에서 값(hit(cell)이 위치 목록을 주는 것)을 찾아 그 값의 항목명 낱말을 돌려준다."""
    cells = [c.strip() for c in lines[idx].split("|")]
    words: set[str] = set()
    for cell in cells:
        if len(cell) > 40:
            for pos in hit(cell):
                words |= _label_words(cell[max(0, pos - 20):pos])
        elif not _is_value(cell):
            words |= _label_words(cell)
    if _is_value(cells[0]):                      # 값만 있는 줄 → 위 두 줄의 표 머리
        for j in (idx - 1, idx - 2):
            if j >= 0:
                words |= {w for c in lines[j].split("|") if len(c.strip()) <= 40 for w in _label_words(c)}
    elif not ITEM_HEAD.match(lines[idx]):        # 이어진 줄 → 위 세 줄 안의 번호 줄·제목 줄 첫 칸
        for j in range(idx - 1, max(-1, idx - 4), -1):
            head_cells = [c.strip() for c in lines[j].split("|")]
            if ITEM_HEAD.match(lines[j]) or (len(head_cells) == 1 and not _is_value(head_cells[0])):
                if len(head_cells[0]) <= 40:
                    words |= _label_words(head_cells[0])
                break
    return words


_CELL_MARK = re.compile(r"(?:^|(?<=\|))(\s*(?:\d{1,2}\s*[.)]|\(\d{1,2}\)))(?!\d)")


def values_only(text: str) -> str:
    """칸 앞의 항목 번호('4. 실시목적', '(1)')를 같은 길이의 공백으로 지운다. 항목 번호는 값이 아니다
    (12/4 v2 첫 실행 뒤 점검: '4분기'의 4가 '4. 실시목적'에 걸려 통과했다)."""
    return _CELL_MARK.sub(lambda m: " " * len(m.group(1)), text)


def _number_hits(n: str):
    def hit(cell: str) -> list[int]:
        out = []
        for m in B.NUMBER.finditer(values_only(cell)):
            if n in B.source_numbers(m.group(0)):
                out.append(m.start())
        return out
    return hit


def _date_hits(date: tuple):
    def hit(cell: str) -> list[int]:
        return [s for d, s, _ in find_dates(cell) if same_date(date, d)]
    return hit


def _near(sentence: str, start: int, end: int, words: set[str], title_norm: str = "") -> bool:
    """항목명 낱말이 sentence[start:end](날짜·숫자) 앞 25자 또는 뒤 12자 안에 있는가. 숫자·공백·기호는 세지 않는다.

    title_norm을 주면 그 제목에 들어 있는 낱말은 항목명으로 치지 않는다. 공시일과 같은 날짜에만 준다: 제목을
    옮기기만 해도 공시일이 통과했다(12/4 067310: 본문 'IR 자료게재 | 게재일시 | 2026-11-20'의 IR이 제목에도 있음).
    다른 날짜·숫자는 제목 낱말도 항목명으로 친다('주권매매거래 정지기간 2026년 04월 07일부터').
    """
    words = {w for w in words if w not in title_norm} if title_norm else words
    before = re.sub(r"\d", "", S._norm(sentence[max(0, start - 80):start]))[-NEAR_BEFORE:]
    after = re.sub(r"\d", "", S._norm(sentence[end:end + 60]))[:NEAR_AFTER]
    return any(w in before or w in after for w in words)


# ---------------------------------------------------------------------------
# 검사
# ---------------------------------------------------------------------------

def body_check_v2(summary: str, record: dict, bodies: dict[str, str]) -> list[str]:
    """공식 check에서 낱말·숫자 항목을 빼고 v2 낱말·날짜·숫자 검사를 더한다."""
    problems = B.OFFICIAL_CHECK(summary, record)
    text = summary.strip()
    if not text:
        return problems
    problems = [p for p in problems if not p.startswith((B.OFFICIAL_WORD, B.OFFICIAL_NUMBER))]
    by_n = {int(s["n"]): s for s in record["sources"]}
    for part in S.sentences(text):
        cites = {int(c) for c in S._CITE.findall(part)}
        if not cites or not cites <= set(by_n) or not re.search(r"\[\d+\]\s*[.。]?$", part):
            continue
        cited = [by_n[n] for n in sorted(cites)]
        titles = " ".join(s["title"] for s in cited)
        lines = [line for s in cited for line in bodies.get(s["id"], "").splitlines()]
        body_text = "\n".join(lines)
        sentence = S._CITE.sub(" ", part)
        head = part[:40]
        disclosure_days = [tuple(int(x) for x in s["timestamp"][:10].split("-")) for s in cited]
        title_norm = S._norm(titles)

        missing = unsupported_words_v2(part, titles, body_text)
        if missing:
            problems.append(f"{WORD_V2} {missing}: {head}")

        reported = set()
        undated = without_dates(sentence)            # 다른 날짜가 항목명 거리를 잡아먹지 않게 지운 문장
        for date, start, end in find_dates(sentence):
            found = [i for i, line in enumerate(lines) if _date_hits(date)(line)]
            shown = "-".join(str(x) for x in date if x is not None)
            is_disclosure = any(same_date(date, day) for day in disclosure_days)
            strict = title_norm if is_disclosure else ""
            if found and any(_near(undated, start, end, labels_for(lines, i, _date_hits(date)), strict)
                             for i in found):
                continue
            kind = DATE_IS_DISCLOSURE if is_disclosure else DATE_NO_LABEL if found else DATE_NOT_IN_BODY
            if (kind, shown) not in reported:
                reported.add((kind, shown))
                problems.append(f"{kind} '{shown}': {head}")

        title_numbers = B.source_numbers(titles)
        valued = _blank(undated, term_spans(undated, title_norm, S._norm(body_text)))     # '3분기'의 3은 값이 아니다
        for m in B.NUMBER.finditer(valued):
            for num in B.sentence_numbers(m.group(0)):
                if num in title_numbers:
                    continue
                found = [i for i, line in enumerate(lines) if num in B.source_numbers(values_only(line))]
                if not found:
                    kind = NUMBER_NOT_IN_BODY
                elif any(_near(undated, m.start(), m.end(), labels_for(lines, i, _number_hits(num)))
                         for i in found):
                    continue
                else:
                    kind = NUMBER_NO_LABEL
                if (kind, num) not in reported:
                    reported.add((kind, num))
                    problems.append(f"{kind} '{num}': {head}")
    return [_with_hint(p) for p in problems]


def _with_hint(problem: str) -> str:
    for prefix, hint in RETRY_HINT.items():
        if problem.startswith(prefix):
            return f"{problem} ({hint})"
    return problem


# ---------------------------------------------------------------------------
# 프롬프트와 실행
# ---------------------------------------------------------------------------

def body_user_prompt_v2(record: dict, bodies: dict[str, str]) -> str:
    sources = record["sources"]
    lines = [f"신호일: {record['date']}", "공시 목록:"]
    for s in sources:
        lines.append(f"[{s['n']}] 공시일 {s['timestamp'][:10]} · {s['title']}")
        body = bodies.get(s["id"], "")
        lines.append(f"본문 발췌:\n{body}" if body else f"본문 발췌: {B.NO_BODY}")
    corrections = [f"[{s['n']}]" for s in sources if "정정" in s["title"]]
    if corrections:
        lines.append(f"정정 공시: {', '.join(corrections)}. 이 번호를 인용하는 문장에는 '정정'을 쓴다.")
    context = S._disclosure_context([source["title"] for source in sources])
    if context:
        lines.append(f"다음 표현은 해당 공시를 인용하는 문장에 남겨라: {', '.join(context)}.")
    lines.append("위 공시를 규칙에 따라 요약하라.")
    return "\n".join(lines)


@contextmanager
def body_mode_v2(bodies: dict[str, str]):
    saved = S.SYSTEM, S.user_prompt, S.check, S.MAX_NEW_TOKENS
    S.SYSTEM = SYSTEM_BODY_V2
    S.user_prompt = lambda record: body_user_prompt_v2(record, bodies)
    S.check = lambda summary, record: body_check_v2(summary, record, bodies)
    S.MAX_NEW_TOKENS = MAX_NEW_TOKENS_V2           # load_generator의 generate가 부를 때마다 읽는다
    try:
        yield
    finally:
        S.SYSTEM, S.user_prompt, S.check, S.MAX_NEW_TOKENS = saved


RUN_ARM_V1 = B.run_arm


def run_arm_v2(arm: str, records: list[dict], generate, bodies: dict[str, str] | None = None):
    if arm == "body_v2":
        with body_mode_v2(bodies or {}):
            return S.summarize_records(records, generate)
    return RUN_ARM_V1(arm, records, generate, bodies)


if __name__ == "__main__":
    B.run_arm = run_arm_v2                        # body_summary.main의 실행부를 그대로 쓴다
    B.ARM_MAX_NEW_TOKENS["body_v2"] = MAX_NEW_TOKENS_V2
    raise SystemExit(B.main())
