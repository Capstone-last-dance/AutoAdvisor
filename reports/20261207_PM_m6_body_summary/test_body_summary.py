"""본문판 실험의 검사·흐름·발췌 규칙. 모델 없이 가짜 생성기로 본다.

실행 (저장소 루트): python -m pytest reports/20261207_PM_m6_body_summary -q
"""
import json

import pytest

import body_summary as B
import compare as C
import excerpts as E
import fetch_documents as F
from body_summary import S


def record(*titles, date="2026-12-04", ticker="000001"):
    sources = [{"n": i, "type": "disclosure", "id": f"2026112{i}000001", "title": t,
                "url": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo=2026112{i}000001",
                "timestamp": f"2026-11-2{i}T23:59:59+09:00"} for i, t in enumerate(titles, 1)]
    return {"date": date, "ticker": ticker, "signal_type": "rank", "summary": "템플릿 요약", "sources": sources,
            "disclaimer": "면책"}


def bodies_for(rec, *texts):
    return {s["id"]: t for s, t in zip(rec["sources"], texts) if t}


class Fake:
    """정해 둔 답을 차례로 돌려주고 받은 메시지를 남긴다."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        return self.answers.pop(0)


# --- 낱말 -------------------------------------------------------------------

def test_body_word_passes_body_check_but_not_official():
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "5. 처분목적 | 우리사주조합에 대한 무상출연")
    text = "우리사주조합에 대한 무상출연 목적의 자기주식 처분 결정을 공시했다 [1]."
    assert any(p.startswith(B.OFFICIAL_WORD) for p in S.check(text, rec))
    assert B.body_check(text, rec, bodies) == []


def test_word_missing_from_title_and_body_is_rejected():
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "5. 처분목적 | 우리사주조합에 대한 무상출연")
    problems = B.body_check("임직원 성과급 지급을 위한 자기주식 처분 결정을 공시했다 [1].", rec, bodies)
    assert any(p.startswith(B.BODY_WORD) and "성과급" in p for p in problems)


def test_body_needs_exact_word_not_gap_match():
    rec = record("기업설명회(IR)개최")
    bodies = bodies_for(rec, "6. 주요내용 | 실적 등 설명")   # '실적등설명'에서 띄엄 맞춤으로 '실명'이 됨
    assert S._in_title("실명", S._norm("실적 등 설명"))
    problems = B.body_check("실명 기업설명회 개최를 공시했다 [1].", rec, bodies)
    assert any(p.startswith(B.BODY_WORD) and "실명" in p for p in problems)


def test_body_of_uncited_source_does_not_count():
    rec = record("기업설명회(IR)개최", "단일판매ㆍ공급계약체결")
    bodies = bodies_for(rec, "", "1. 판매ㆍ공급계약 내용 | 반도체 검사장비")
    problems = B.body_check("반도체 검사장비 기업설명회 개최를 공시했다 [1]. 단일판매·공급계약 체결을 공시했다 [2].",
                            rec, bodies)
    assert any(p.startswith(B.BODY_WORD) and "반도체" in p for p in problems)


# --- 숫자 -------------------------------------------------------------------

def test_body_number_with_thousands_comma_passes():
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "1. 처분예정주식(주) | 보통주식 | 59,880\n9. 비율(%) | 0.76")
    text = "보통주식 59,880주 자기주식 처분 결정을 공시했다 [1]. 비율 0.76% 자기주식 처분을 공시했다 [1]."
    assert B.body_check(text, rec, bodies) == []
    assert any(p.startswith(B.OFFICIAL_NUMBER) for p in S.check(text, rec))


def test_piece_of_comma_number_and_unit_conversion_are_rejected():
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "3. 처분예정금액(원) | 보통주식 | 2,547,894,000")
    for text, bad in (("보통주식 547주 자기주식 처분 결정을 공시했다 [1].", "547"),
                      ("보통주식 25억원 자기주식 처분 결정을 공시했다 [1].", "25")):
        problems = B.body_check(text, rec, bodies)
        assert any(p.startswith(B.BODY_NUMBER) and f"'{bad}'" in p for p in problems), problems


def test_number_only_from_cited_source():
    rec = record("단일판매ㆍ공급계약체결", "기업설명회(IR)개최")
    bodies = bodies_for(rec, "계약금액(원) | 1,200,000", "시작시간 | 09:00")
    problems = B.body_check("1,200,000 단일판매·공급계약 체결을 공시했다 [2]. 기업설명회 개최를 공시했다 [1].",
                            rec, bodies)
    assert any(p.startswith(B.BODY_NUMBER) and "'1200000'" in p for p in problems)


def test_number_helpers():
    assert B.sentence_numbers("2,547,894,000원과 0.760%, 09시 [3].") == ["2547894000", "0.76", "9"]
    assert B.sentence_numbers("제1,2회차") == ["1", "2"]
    assert {"2026.11", "2026", "11", "24"} <= B.source_numbers("기간 2026.11.24")
    assert "547" not in B.source_numbers("2,547,894,000")


# --- 제목 기준으로 남는 검사 --------------------------------------------------

def test_banned_word_in_body_is_still_rejected():
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "주가 하락에 따른 주주가치 제고 목적")
    problems = B.body_check("주가 하락에 따른 자기주식 처분 결정을 공시했다 [1].", rec, bodies)
    assert "금지 표현 '하락'" in problems


def test_correction_subject_and_context_checks_stay_title_based():
    rec = record("[기재정정]타인에대한채무보증결정")
    bodies = bodies_for(rec, "정정사유 | 차입금 만기 연장 관련 연대보증")
    problems = B.body_check("타인에 대한 채무보증 만기 연장을 공시했다 [1].", rec, bodies)
    assert any("'연장'" in p for p in problems)
    assert any(p.startswith("정정 공시를 정정이라고 쓰지 않은 문장") for p in problems)

    rec = record("타법인주식및출자증권취득결정(종속회사의주요경영사항)")
    problems = B.body_check("타법인 주식 및 출자증권 취득 결정을 공시했다 [1].", rec, bodies_for(rec, "종속회사인 | A사"))
    assert any(p.startswith("공시 주체인 '종속회사'") for p in problems)

    rec = record("기타시장안내(상장적격성 실질심사 사유 발생)")
    problems = B.body_check("기타 시장 안내를 공시했다 [1].", rec, bodies_for(rec, "상장적격성 실질심사 대상 여부"))
    assert any("'상장적격성 실질심사' 누락" in p for p in problems)


def test_structure_checks_unchanged():
    rec = record("주식소각결정", "기업설명회(IR)개최")
    bodies = bodies_for(rec, "소각할 주식 | 1,000", "시작시간 | 09:00")
    problems = B.body_check("1,000주 주식 소각 결정을 공시했다 [1]", rec, bodies)
    assert "인용하지 않은 출처 [2]" in problems
    assert B.body_check("", rec, bodies) == ["빈 요약"]


# --- 프롬프트·흐름 -------------------------------------------------------------

def test_system_body_changes_only_rules_1_7_and_example():
    official, body = S.SYSTEM.splitlines(), B.SYSTEM_BODY.splitlines()
    changed = {line for line in official if line not in body}
    assert {line[:2] for line in changed if line[:1].isdigit()} == {"1.", "7."}
    assert all(line.startswith(("1.", "7.", "[", "주식", "예시")) for line in changed), changed
    assert "숫자는 쓰지 않는다" not in B.SYSTEM_BODY and "본문 발췌" in B.SYSTEM_BODY


def test_body_prompt_lists_excerpts_and_missing_documents():
    rec = record("주식소각결정", "자기주식처분결과보고서")
    prompt = B.body_user_prompt(rec, bodies_for(rec, "소각할 주식 | 1,000"))
    assert "[1] 2026-11-21 주식소각결정\n본문 발췌:\n소각할 주식 | 1,000" in prompt
    assert f"[2] 2026-11-22 자기주식처분결과보고서\n본문 발췌: {B.NO_BODY}" in prompt
    assert prompt.endswith("위 공시를 규칙에 따라 요약하라.")


def test_title_arm_is_official_flow():
    rec = record("주식소각결정")
    answer = "주식 소각 결정을 공시했다 [1]."

    def without_seconds(result):                     # 기록의 sec(실행 시간)은 매번 조금씩 다르다
        out, report = result
        return out, [{**row, "attempts": [{k: v for k, v in a.items() if k != "sec"} for a in row["attempts"]]}
                     for row in report]

    assert without_seconds(B.run_arm("title", [rec], Fake(answer))) == \
        without_seconds(S.summarize_records([rec], Fake(answer)))


def test_body_arm_retry_then_template_and_restores_official_module():
    official = S.SYSTEM, S.user_prompt, S.check
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "1. 처분예정주식(주) | 보통주식 | 59,880")
    good = "보통주식 59,880주 자기주식 처분 결정을 공시했다 [1]."
    bad = "보통주식 60,000주 자기주식 처분 결정을 공시했다 [1]."

    fake = Fake(bad, good)
    out, report = B.run_arm("body", [rec], fake, bodies)
    assert report[0]["method"] == "llm_retry" and out[0]["summary"] == good
    assert fake.seen[0][0]["content"] == B.SYSTEM_BODY and "본문 발췌:" in fake.seen[0][1]["content"]
    assert B.BODY_NUMBER in fake.seen[1][-1]["content"]            # 재작성 요청에 본문 기준 이유가 간다

    out, report = B.run_arm("body", [rec], Fake(bad, bad), bodies)
    assert report[0]["method"] == "template_fallback" and out[0]["summary"] == rec["summary"]
    assert (S.SYSTEM, S.user_prompt, S.check) == official

    with pytest.raises(RuntimeError):
        B.run_arm("body", [rec], lambda messages: (_ for _ in ()).throw(RuntimeError("gpu")), bodies)
    assert (S.SYSTEM, S.user_prompt, S.check) == official


def test_body_arm_keeps_news_lines_and_record_fields():
    rec = record("주식소각결정")
    rec["sources"].append({"n": 2, "type": "news", "id": "n1", "title": "기사", "url": "https://example.com",
                           "timestamp": "2026-12-01T09:00:00+09:00"})
    rec["summary"] = "템플릿 요약 [1].\n최근 20거래일 뉴스: 기사 (언론사, 2026-12-01) [2]"
    out, report = B.run_arm("body", [rec], Fake("1,000주 주식 소각 결정을 공시했다 [1]."),
                            bodies_for(rec, "소각할 주식 | 1,000"))
    assert out[0]["summary"].splitlines()[1].startswith(S.NEWS_LINE)
    assert {k: v for k, v in out[0].items() if k != "summary"} == {k: v for k, v in rec.items() if k != "summary"}


# --- 발췌·원문 받기 -----------------------------------------------------------

DART = """<?xml version="1.0" encoding="utf-8"?>
<DOCUMENT><DOCUMENT-NAME ACODE="1">주요사항보고서(자기주식 처분 결정)</DOCUMENT-NAME><BODY><LIBRARY><SECTION-1>
<TABLE><TR><TD>금융위원회 / 한국거래소 귀중</TD></TR><TR><TD>대 표 이 사 :</TD><TD>홍길동</TD></TR></TABLE>
</SECTION-1></LIBRARY><SECTION-1><TITLE>자기주식 처분 결정</TITLE><TABLE><TBODY>
<TR><TD>1. 처분예정주식(주)</TD><TD>보통주식</TD><TE>59,880</TE></TR><TR><TD>2. 기간</TD><TU>2026-11-24</TU><TU>2026-11-24</TU><TD></TD></TR>
</TBODY></TABLE><P>기타 &amp; 참고</P></SECTION-1></BODY></DOCUMENT>"""

KRX = """<html><head><style>.x{}</style></head><body><div>기업설명회(IR) 개최</div>
<table><tr><td><span>1. 일시</span></td><td>2026-11-27</td></tr></table></body></html>"""


def test_document_text_dart_and_krx():
    text = E.document_text(DART)
    assert "귀중" not in text and "홍길동" not in text
    assert "1. 처분예정주식(주) | 보통주식 | 59,880" in text.splitlines()
    assert "2. 기간 | 2026-11-24 | 2026-11-24" in text.splitlines()          # 같은 값 칸도 남긴다
    assert "기타 & 참고" in text.splitlines()
    assert E.document_text(KRX).splitlines() == ["기업설명회(IR) 개최", "1. 일시 | 2026-11-27"]


def test_excerpt_limit_and_partial_line():
    text = "가" * 1000 + "\n" + "나" * 1500
    body, cut = E.excerpt(text, 2000)
    assert cut and len(body) == 2000 and body.endswith("나")
    body, cut = E.excerpt("가" * 1900 + "\n" + "나" * 500, 2000)
    assert cut and body == "가" * 1900                                    # 남은 99자는 넣지 않는다
    assert E.excerpt("짧은 글", 2000) == ("짧은 글", False)


def test_disclosure_receipts_skip_news_and_check_url(tmp_path):
    rec = record("주식소각결정")
    rec["sources"].append({"n": 2, "type": "news", "id": "n1", "title": "기사", "url": "https://example.com",
                           "timestamp": "2026-12-01T09:00:00+09:00"})
    path = tmp_path / "e.jsonl"
    path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    assert F.disclosure_receipts(path) == ["20261121000001"]
    rec["sources"][0]["url"] = "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20261121000002"
    path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        F.disclosure_receipts(path)


# --- 비교 집계 -----------------------------------------------------------------

def test_problem_categories_cover_official_and_body_reasons():
    rec = record("[기재정정]주식소각결정", "기업설명회(IR)개최")
    problems = S.check("주식 소각 1,000주 상승 연장을 공시했다 [1]. 안녕 [3]. 하나. 둘 [2]. 셋 [2]. 넷 [2].", rec)
    problems += B.body_check("임직원 5주 주식 소각 정정을 공시했다 [1]. 기업설명회 개최를 공시했다 [2].", rec, {})
    assert "기타" not in {C.category(p) for p in problems}, [p for p in problems if C.category(p) == "기타"]
    assert C.category("4문장 (3문장 초과)") == "3문장 초과"


def test_disclosure_text_and_number_detection():
    summary = "1,000주 소각을 공시했다 [1].\n최근 20거래일 뉴스: 기사 2026 (언론, 2026-12-01) [2]"
    assert C.disclosure_text(summary) == "1,000주 소각을 공시했다 [1]."
    assert C.has_number(C.disclosure_text(summary))
    assert not C.has_number("주식 소각을 공시했다 [1] [12].")


def test_numbers_beyond_disclosure_dates():
    rec = record("주식소각결정", "기업설명회(IR)개최")          # 공시일 2026-11-21, 2026-11-22
    text = "2026-11-21 보통주식 176,822주 소각을 공시했다 [1]. 2026-11-22 기업설명회 개최를 공시했다 [2]."
    assert C.beyond_dates(text, rec) == ["176822"]
    assert C.beyond_dates("2026-11-22 기업설명회 개최를 공시했다 [2].", rec) == []
    assert C.beyond_dates("2026-11-22 주식 소각을 공시했다 [1].", rec) == ["22"]    # 다른 공시의 날짜


def test_word_misses_reads_problem_lists():
    report = [{"attempts": [{"problems": [f"{B.BODY_WORD} ['일부터', '것을']: 2026년 11월 30일부터 ..."]}]}]
    assert C.word_misses(report) == {"일부터": 1, "것을": 1}


# --- 중간 저장 (12/8: 11/27 v2가 끝나기 전에 두 번 꺼져서 넣음) -------------------------------

def _no_sec(rows):
    """기록의 sec(실행 시간)은 매번 다르다."""
    return [{**row, "attempts": [{k: v for k, v in a.items() if k != "sec"} for a in row["attempts"]]} for row in rows]


def _records(n):
    return [record("주식소각결정", ticker=f"00000{i}") for i in range(1, n + 1)]


ANSWER = "주식 소각 결정을 공시했다 [1]."
STAMP = {"arm": "title", "date": "2026-12-04", "input_sha256": "a", "excerpts_sha256": "b", "code_commit": "c",
         "git_dirty": False, "max_new_tokens": 160}


def test_checkpointed_resume_gives_same_output_as_one_run(tmp_path):
    recs = _records(4)
    expected_out, expected_report = B.run_arm("title", recs, Fake(*[ANSWER] * 4))

    def dies_on_third(messages, n=[0]):
        n[0] += 1
        if n[0] == 3:
            raise RuntimeError("꺼짐")
        return ANSWER

    calls = []
    with pytest.raises(RuntimeError):
        B.run_arm_checkpointed("title", recs, dies_on_third, None, calls, tmp_path, "2026-12-04", STAMP, save_every=600)
    saved = (tmp_path / "2026-12-04.partial.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["i"] for line in saved] == [0, 1]          # Python 예외면 끝난 것까지 저장한다

    done = B.run_arm_checkpointed("title", recs, Fake(ANSWER, ANSWER), None, [], tmp_path, "2026-12-04", STAMP)
    assert [row["record"] for row in done] == expected_out
    assert _no_sec([row["report"] for row in done]) == _no_sec(expected_report)
    assert [row["segment"] for row in done] == [1, 1, 2, 2]


def test_checkpoint_saves_only_every_save_every_seconds(tmp_path):
    now = [0.0]
    path = tmp_path / "2026-12-04.partial.jsonl"
    lines_seen = []

    def slow(messages):                                # 레코드 하나에 400초, 넷째에서 Ctrl+C
        lines_seen.append(len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0)
        if len(lines_seen) == 4:
            raise KeyboardInterrupt
        now[0] += 400
        return ANSWER

    with pytest.raises(KeyboardInterrupt):
        B.run_arm_checkpointed("title", _records(5), slow, None, [], tmp_path, "2026-12-04", STAMP,
                               save_every=600, clock=lambda: now[0])
    assert lines_seen == [0, 0, 2, 2]                  # 800초에 처음 저장, 1,200초는 그 뒤 400초라 아직
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_partial_drops_broken_tail_and_refuses_other_runs(tmp_path):
    recs = _records(3)
    B.run_arm_checkpointed("title", recs[:2], Fake(ANSWER, ANSWER), None, [], tmp_path, "2026-12-04", STAMP)
    path = tmp_path / "2026-12-04.partial.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + '{"i": 2, "tick', encoding="utf-8")   # 쓰다 꺼짐
    assert [row["i"] for row in B._read_partial(path, recs, STAMP)] == [0, 1]
    assert path.read_text(encoding="utf-8").count("\n") == 2
    with pytest.raises(SystemExit):
        B._read_partial(path, recs, {**STAMP, "code_commit": "d"})
    with pytest.raises(SystemExit):
        B._read_partial(path, list(reversed(recs)), STAMP)
