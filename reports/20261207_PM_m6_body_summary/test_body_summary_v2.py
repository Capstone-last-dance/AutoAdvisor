"""본문판 v2 검사기 규칙. 모델 없이 가짜 생성기로 본다.

실행 (저장소 루트): python -m pytest reports/20261207_PM_m6_body_summary -q
"""
import pytest

import body_summary as B
import body_summary_v2 as V
from body_summary import S
from test_body_summary import Fake, bodies_for, record      # 같은 기록 모양을 쓴다 (공시일 2026-11-2n)


def kinds(problems):
    return [p.split(" '")[0].split(" [")[0] for p in problems]


# --- 예시 ---------------------------------------------------------------------

def test_system_example_output_passes_v2_check():
    rec = record("주식소각결정", "[기재정정]유형자산양수결정", "자기주식처분결과보고서")
    bodies = bodies_for(rec, "1. 소각할 주식의 종류와 수 | 보통주식 (주) | 1,000,000\n7. 소각 예정일 | 2024-05-20",
                        "정정사유 | 양수 예정일 변경", "")
    answer = ("보통주식 1,000,000주, 소각 예정일 2024-05-20인 주식 소각 결정을 공시했다 [1]. "
              "유형자산 양수 결정 공시를 정정했다 [2]. 자기주식 처분 결과를 보고했다 [3].")
    assert answer in V.SYSTEM_BODY_V2
    assert "결정했고" not in V.SYSTEM_BODY_V2          # 12/4 v2 첫 실행: 예시의 '결정했고'를 IR·계약에도 따라 씀
    assert V.body_check_v2(answer, rec, bodies) == []


# --- 날짜 ---------------------------------------------------------------------

def test_find_dates_and_same_date():
    found = V.find_dates("2026-11-18, 2026.11.18, 2026년 11월 18일, 11월 18일, 2026년 11월, 13월 5일")
    assert [d for d, _, _ in found] == [(2026, 11, 18), (2026, 11, 18), (2026, 11, 18), (None, 11, 18),
                                       (2026, 11, None)]
    assert V.same_date((None, 11, 18), (2026, 11, 18)) and V.same_date((2026, 11, None), (2026, 11, 18))
    assert not V.same_date((2026, 11, 18), (2026, 12, 18))
    text = "행사일 2026-11-18부터 59,880주"
    assert len(V.without_dates(text)) == len(text) and "2026" not in V.without_dates(text)


def test_period_start_written_without_label_is_rejected():
    """12/4 032350: 실적기간 시작일(11/1)을 공시일처럼 쓴 요약이 v1에서 통과했다."""
    rec = record("연결재무제표기준영업(잠정)실적(공정공시)")
    bodies = bodies_for(rec, "실적기간\n당기실적 | 2026-11-01 | ~ | 2026-11-30\n전기실적 | 2026-10-01 | ~ | 2026-10-31\n"
                             "구분(백만원, %) | 당기실적 (2026년11월) | 전기실적 (2026년10월)\n"
                             "4. 정보제공내역 | 정보제공일 미정")                  # 실제 발췌처럼 '년·월·일' 글자가 있다
    bad = "2026년 11월 1일 연결재무제표 기준 영업(잠정)실적(공정공시)을 공시했다 [1]."     # 12/4 v1 출력 그대로
    assert B.body_check(bad, rec, bodies) == []                       # v1은 통과시켰다
    problems = V.body_check_v2(bad, rec, bodies)
    assert kinds(problems) == [V.DATE_NO_LABEL] and "날짜 앞에 발췌의 항목명" in problems[0]
    good = "당기실적 기간 2026-11-01~2026-11-30의 연결재무제표 기준 영업(잠정)실적을 공시했다 [1]."
    assert V.body_check_v2(good, rec, bodies) == []


def test_continuation_line_takes_item_head_above():
    rec = record("단일판매ㆍ공급계약체결")
    bodies = bodies_for(rec, "4. 판매ㆍ공급지역 | 미국\n5. 계약기간 | 시작일 | 2026-11-20\n종료일 | 2030-07-01")
    good = "계약기간 2026-11-20부터 2030-07-01까지의 단일판매ㆍ공급계약 체결을 공시했다 [1]."
    assert V.body_check_v2(good, rec, bodies) == []
    bad = "2030-07-01까지 공급계약 체결을 공시했다 [1]."
    assert kinds(V.body_check_v2(bad, rec, bodies)) == [V.DATE_NO_LABEL]
    # 번호 줄은 그 위 다른 항목 머리를 빌리지 않는다
    lines = bodies[rec["sources"][0]["id"]].splitlines()
    assert "공급지역" not in V.labels_for(lines, 1, V._date_hits((2026, 11, 20)))
    assert {"종료일", "계약기간"} <= V.labels_for(lines, 2, V._date_hits((2030, 7, 1)))


def test_label_must_be_near_the_date():
    rec = record("단일판매ㆍ공급계약체결")
    bodies = bodies_for(rec, "5. 계약기간 | 시작일 | 2026-11-20\n종료일 | 2030-07-01\n6. 판매ㆍ공급지역 | 미국")
    far = "계약기간 동안 미국 판매ㆍ공급지역으로 단일판매ㆍ공급계약을 체결하고 미국에 공급하며 2026-11-20 체결을 공시했다 [1]."
    assert V.DATE_NO_LABEL in kinds(V.body_check_v2(far, rec, bodies))


def test_disclosure_date_is_rejected_with_its_own_reason():
    rec = record("기업설명회(IR)개최(안내공시)")                         # 공시일 2026-11-21
    with_decision = bodies_for(rec, "1. 일시 및 장소 | 일시 | 2026-11-25 | 13:15\n7. 결정일자 | 2026-11-21")
    text = "2026년 11월 21일 기업설명회 개최를 안내했다 [1]."
    problems = V.body_check_v2(text, rec, with_decision)
    assert kinds(problems) == [V.DATE_IS_DISCLOSURE] and "공시일은 쓰지 마라" in problems[0]
    no_decision = bodies_for(rec, "1. 일시 및 장소 | 일시 | 2026-11-25 | 13:15")
    assert kinds(V.body_check_v2(text, rec, no_decision)) == [V.DATE_IS_DISCLOSURE]
    assert V.body_check_v2("결정일자 2026-11-21에 기업설명회 개최를 안내했다 [1].", rec, with_decision) == []
    assert V.body_check_v2("일시 2026-11-25 13:15에 기업설명회 개최를 안내했다 [1].", rec, with_decision) == []


def test_date_missing_from_body_is_rejected():
    rec = record("기업설명회(IR)개최(안내공시)")
    bodies = bodies_for(rec, "1. 일시 및 장소 | 일시 | 2026-11-25 | 13:15")
    assert kinds(V.body_check_v2("일시 2026-12-25에 기업설명회 개최를 안내했다 [1].", rec, bodies)) == \
        [V.DATE_NOT_IN_BODY]


def test_value_row_uses_header_rows_above():
    rec = record("최대주주등소유주식변동신고서")
    bodies = bodies_for(rec, "변경일 | 변경원인 | 주식의 종류 | 변경전주식수 | 증감주식수 | 변경후주식수\n"
                             "2026-11-19 | 담보제공 | 보통주식 | 10,464,420 | -11,027 | 10,453,393")
    good = "변경일 2026-11-19에 담보제공으로 증감주식수 11,027주의 최대주주 소유주식 변동을 신고했다 [1]."
    assert V.body_check_v2(good, rec, bodies) == []
    assert kinds(V.body_check_v2("2026-11-19에 최대주주 소유주식 변동을 신고했다 [1].", rec, bodies)) == \
        [V.DATE_NO_LABEL]


def test_long_cell_label_is_the_text_just_before_the_value():
    line = ("13. 기타 투자판단에 참고할 사항 | 상기 2. 처분대상주식가격에 기재된 금액은 이사회 결의 전일 거래일인 "
            "2026년 11월 20일의 시장 종가(42,550원)입니다")
    date_labels = V.labels_for([line], 0, V._date_hits((2026, 11, 20)))
    number_labels = V.labels_for([line], 0, V._number_hits("42550"))
    assert {"거래일", "전일"} <= date_labels and "종가" not in date_labels
    assert {"시장", "종가"} <= number_labels


# --- 숫자 ---------------------------------------------------------------------

def test_number_needs_label_near_it():
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "1. 처분예정주식(주) | 보통주식 | 59,880\n2. 처분대상주식가격(원) | 보통주식 | 42,550")
    assert V.body_check_v2("처분예정주식 59,880주의 자기주식 처분 결정을 공시했다 [1].", rec, bodies) == []
    assert kinds(V.body_check_v2("59,880주의 자기주식 처분 결정을 공시했다 [1].", rec, bodies)) == \
        [V.NUMBER_NO_LABEL]
    problems = V.body_check_v2("처분예정주식 60,000주의 자기주식 처분 결정을 공시했다 [1].", rec, bodies)
    assert kinds(problems) == [V.NUMBER_NOT_IN_BODY]
    assert V.NUMBER_NOT_IN_BODY == B.BODY_NUMBER and V.WORD_V2 == B.BODY_WORD


def test_number_in_title_needs_no_label():
    rec = record("제3자배정유상증자결정")
    assert V.body_check_v2("제3자배정 유상증자 결정을 공시했다 [1].", rec, bodies_for(rec, "1. 신주의 종류와 수 | 1,000")) == []


def test_number_from_uncited_source_does_not_count():
    rec = record("주요사항보고서(자기주식처분결정)", "주식소각결정")
    bodies = bodies_for(rec, "1. 처분예정주식(주) | 보통주식 | 59,880", "1. 소각할 주식 | 보통주식 | 1,000")
    text = "처분예정주식 1,000주의 자기주식 처분 결정을 공시했다 [1]. 주식 소각 결정을 공시했다 [2]."
    assert kinds(V.body_check_v2(text, rec, bodies)) == [V.NUMBER_NOT_IN_BODY]


# --- 낱말 ---------------------------------------------------------------------

def test_grammar_forms_pass_but_new_claims_fail():
    titles, body = "기업설명회(IR)개최(안내공시)", "1. 일시 | 2026-11-30\n2. 장소 | 본사 대회의실"
    assert V.unsupported_words_v2("2026년 11월 30일부터 본사 대회의실에서 기업설명회를 개최한다는 것을 공시했다 [1].",
                                  titles, body) == []
    assert V.unsupported_words_v2("기업설명회 개최를 결정했다 [1].", titles, body) == ["결정했다"]
    assert V.unsupported_words_v2("공급계약 체결을 결정을 공시했다 [1].", "단일판매ㆍ공급계약체결", "") == ["결정을"]
    assert V.unsupported_words_v2("행사율 조정을 공시했다 [1].", "전환가액의조정", "조정 전 전환가액 | 1,000") == \
        ["행사율"]
    # 한 글자 말은 본문에서 찾지 않는다 (2,000자 어디에나 있다)
    assert V.unsupported_words_v2("새 방침을 공시했다 [1].", "주식소각결정", "새 방침") == ["새"]
    assert V.unsupported_words_v2("가 방침을 공시했다 [1].", "주식소각결정", "") == ["방침을"]


def test_word_forms_keep_two_character_stems():
    assert "예정" in V.word_forms("예정이다") and "개최" in V.word_forms("개최한") and "결정" in V.word_forms("결정을")
    assert all(len(f) >= 2 or f == w for w in ["것을", "이다"] for f in V.word_forms(w)[2:])


def test_claims_stay_out_of_function_words():
    for claim in ("결정했고", "결정했다", "있다", "없다"):
        assert claim not in V.FUNCTION_WORDS_V2


def test_official_structure_checks_stay():
    rec = record("[기재정정]주식소각결정")
    bodies = bodies_for(rec, "정정사유 | 소각 예정일 변경")
    problems = V.body_check_v2("주식 소각 결정을 공시했다 [1].", rec, bodies)
    assert problems and all(not p.startswith((B.OFFICIAL_WORD, B.OFFICIAL_NUMBER)) for p in problems)
    assert problems == [p for p in S.check("주식 소각 결정을 공시했다 [1].", rec)
                        if not p.startswith((B.OFFICIAL_WORD, B.OFFICIAL_NUMBER))]


# --- 프롬프트와 실행 -----------------------------------------------------------

def test_prompt_shows_disclosure_dates_and_correction_numbers():
    rec = record("주식소각결정", "[기재정정]유형자산양수결정")
    prompt = V.body_user_prompt_v2(rec, bodies_for(rec, "7. 소각 예정일 | 2024-05-20", ""))
    assert "[1] 공시일 2026-11-21 · 주식소각결정\n본문 발췌:\n7. 소각 예정일 | 2024-05-20" in prompt
    assert f"[2] 공시일 2026-11-22 · [기재정정]유형자산양수결정\n본문 발췌: {B.NO_BODY}" in prompt
    assert "정정 공시: [2]." in prompt
    assert "정정 공시" not in V.body_user_prompt_v2(record("주식소각결정"), {})


def test_body_v2_arm_uses_256_tokens_retries_with_hint_and_restores():
    official = S.SYSTEM, S.user_prompt, S.check, S.MAX_NEW_TOKENS
    rec = record("기업설명회(IR)개최(안내공시)")
    bodies = bodies_for(rec, "1. 일시 및 장소 | 일시 | 2026-11-25 | 13:15")
    bad = "2026년 11월 21일 기업설명회 개최를 안내했다 [1]."
    good = "일시 2026-11-25에 기업설명회 개최를 안내했다 [1]."
    limits = []

    class Recording(Fake):
        def __call__(self, messages):
            limits.append(S.MAX_NEW_TOKENS)
            return super().__call__(messages)

    fake = Recording(bad, good)
    out, report = V.run_arm_v2("body_v2", [rec], fake, bodies)
    assert report[0]["method"] == "llm_retry" and out[0]["summary"] == good
    assert limits == [V.MAX_NEW_TOKENS_V2] * 2
    assert fake.seen[0][0]["content"] == V.SYSTEM_BODY_V2
    assert "공시일은 쓰지 마라" in fake.seen[1][-1]["content"]
    assert (S.SYSTEM, S.user_prompt, S.check, S.MAX_NEW_TOKENS) == official

    with pytest.raises(RuntimeError):
        V.run_arm_v2("body_v2", [rec], lambda messages: (_ for _ in ()).throw(RuntimeError("gpu")), bodies)
    assert (S.SYSTEM, S.user_prompt, S.check, S.MAX_NEW_TOKENS) == official


def test_other_arms_use_v1_runner():
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "1. 처분예정주식(주) | 보통주식 | 59,880")
    answer = "보통주식 59,880주 자기주식 처분 결정을 공시했다 [1]."
    assert V.RUN_ARM_V1 is B.run_arm
    for arm in ("title", "body"):
        out, report = V.run_arm_v2(arm, [rec], Fake(answer, answer), bodies)
        expected_out, expected_report = B.run_arm(arm, [rec], Fake(answer, answer), bodies)
        assert out == expected_out and [r["method"] for r in report] == [r["method"] for r in expected_report]


def test_checkpointed_runner_uses_v2_arm(tmp_path, monkeypatch):
    """v2 실행은 B.run_arm을 run_arm_v2로 바꿔 끼운다. 중간 저장 경로도 그 함수를 불러야 한다."""
    monkeypatch.setattr(B, "run_arm", V.run_arm_v2)
    rec = record("주요사항보고서(자기주식처분결정)")
    bodies = bodies_for(rec, "1. 처분예정주식(주) | 보통주식 | 59,880")
    answer = "처분예정주식 59,880주인 자기주식 처분 결정을 공시했다 [1]."
    expected_out, expected_report = V.run_arm_v2("body_v2", [rec], Fake(answer), bodies)
    stamp = {"arm": "body_v2"}
    fake = Fake(answer)
    done = B.run_arm_checkpointed("body_v2", [rec], fake, bodies, [], tmp_path, "2026-12-04", stamp)
    assert fake.seen[0][0]["content"] == V.SYSTEM_BODY_V2
    assert [row["record"] for row in done] == expected_out
    assert [row["report"]["method"] for row in done] == [r["method"] for r in expected_report] == ["llm"]
    assert S.MAX_NEW_TOKENS == 160


def test_title_words_do_not_count_as_labels():
    """12/4 067310: 공시일(11/20)이 본문 'IR 자료게재 | 게재일시' 줄에도 있어, 제목의 'IR'이 항목명으로 통과했었다."""
    rec = record("기업설명회(IR)개최")                                    # 공시일 2026-11-21
    bodies = bodies_for(rec, "1. 일시 | 행사일 | 시간(현지시간)\n시작일 | 종료일 | 시작시간 | 종료시간\n"
                             "2026-11-23 | 2026-11-24 | 09:00 | 17:00\n8. 개최확정일 | 2026-11-21\n"
                             "10. IR 자료게재 | 게재일시 | 2026-11-21 17:00")
    assert kinds(V.body_check_v2("2026년 11월 21일 기업설명회(IR)를 공시했다 [1].", rec, bodies)) == \
        [V.DATE_IS_DISCLOSURE]
    assert V.body_check_v2("행사일 2026-11-23부터 2026-11-24까지 기업설명회(IR) 개최를 공시했다 [1].", rec, bodies) == []


def test_relational_single_characters_pass():
    assert V.unsupported_words_v2("자기주식 처분 결정 전 보유현황을 공시했다 [1].", "자기주식처분결정", "처분 전 보유현황") == []


def test_label_right_after_date_and_other_dates_in_between():
    rec = record("기업설명회(IR)개최")
    bodies = bodies_for(rec, "1. 일시 및 장소 | 일시 | 2026-11-25 | 13:15")
    assert V.body_check_v2("2026-11-25 일시에 기업설명회(IR) 개최를 공시했다 [1].", rec, bodies) == []   # '일시'는 날짜 아님
    assert [d for d, _, _ in V.find_dates("2026-11-25 일에")] == [(2026, 11, 25)]
    rec = record("주권매매거래정지기간변경")
    bodies = bodies_for(rec, "3.정지기간 | 가.변경전 | 2026년 04월 07일 10:02:00~\n나.변경후 | 2026년 04월 07일 10:02:00~")
    text = "2026년 04월 07일부터 2026년 04월 07일까지 주권매매거래 정지기간 변경을 공시했다 [1]."
    assert V.body_check_v2(text, rec, bodies) == []


def test_label_with_digit_inside_long_cell():
    rec = record("단일판매ㆍ공급계약체결")
    bodies = bodies_for(rec, "6. 주요 계약조건 | 계약금ㆍ선급금 유무 | 유\n"
                             "대금지급 조건 등 | - 선금 (40%) - 중도금1 (15%) - 중도금2 (25%) - 중도금3 (10%) - 잔금 (10%)")
    ok = "선금(40%), 중도금1(15%), 중도금2(25%)인 단일판매ㆍ공급계약 체결을 공시했다 [1]."
    assert V.body_check_v2(ok, rec, bodies) == []
    renamed = "선급금(40%), 중도금1(15%)인 단일판매ㆍ공급계약 체결을 공시했다 [1]."       # 12/4 490470: 선금 → 선급금
    assert kinds(V.body_check_v2(renamed, rec, bodies)) == [V.NUMBER_NO_LABEL]
    assert "'40'" in V.body_check_v2(renamed, rec, bodies)[0]


def test_compare_handles_three_arms(tmp_path):
    import compare as C

    rec = record("주식소각결정")
    row = {"ticker": rec["ticker"], "n_sources": 1, "n_news": 0, "method": "llm", "attempts": []}
    order = ["title", "body", "body_v2"]
    rows = C.build_rows([rec], {arm: ([rec], [row]) for arm in order}, {})
    C.write_csv(tmp_path / "x.csv", rows, {}, order)
    header = (tmp_path / "x.csv").read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert header[4:6] == ["제목판_방법", "제목판_요약"] and "본문판v2_위반" in header
    assert header[-4:] == ["판정_제목판", "판정_본문판v1", "판정_본문판v2", "메모"]
    page = C.render_html(rows, {}, "표", order, {arm: C.ARM_LABEL[arm] for arm in order})
    assert page.count("<th>") == 5 and page.count("<col class='b'>") == 3
    assert C.category(f"{V.DATE_IS_DISCLOSURE} '2026-11-21': 문장") == "날짜: 공시일을 씀"
    assert C.category(f"{V.NUMBER_NO_LABEL} '40': 문장") == "숫자: 항목명 없음"


def test_compare_reads_arm_without_run_meta(tmp_path):
    """11/27: 실행 기록은 모든 판이 끝난 뒤 쓰이므로, v2에서 꺼진 실행에는 제목판·v1 출력과 판별 보고서만 남았다."""
    import json
    import compare as C

    rec = record("주식소각결정")
    attempts = [{"raw": "x", "summary": "x", "problems": ["위반"], "sec": 3.0},
                {"raw": "y", "summary": "y", "problems": [], "sec": 5.0}]
    row = {"date": "2026-11-27", "ticker": rec["ticker"], "n_sources": 1, "n_news": 0,
           "attempts": attempts, "method": "llm_retry"}
    folder = tmp_path / "run" / "body"
    folder.mkdir(parents=True)
    (folder / "2026-11-27.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    (folder / "2026-11-27.report.json").write_text(json.dumps(
        {"date": "2026-11-27", "input": "in.jsonl", "max_new_tokens": 160, "seconds": 8.5, "arm": "body",
         "records": [row]}), encoding="utf-8")
    meta = C.meta_from_report(tmp_path / "run", "2026-11-27", "body")
    assert meta["from_report"] and meta["code_commit"] is None and meta["input"] == "in.jsonl"
    arm = meta["arms"]["body"]
    assert arm["seconds"] == 8.5 and arm["calls"] == [{"sec": 3.0}, {"sec": 5.0}] and len(arm["output_sha256"]) == 64
    stats = C.arm_stats([rec], [row], arm, [rec])
    assert (stats["calls"], stats["sec_per_call_median"], stats["llm_pass"]) == (2, 4.0, 1)
    assert stats["in_tokens_median"] is None and stats["out_tokens_at_limit"] is None
    assert stats["max_memory_allocated_gib"] is None and stats["max_memory_reserved_gib"] is None


def test_grammar_after_bare_numbers_and_compound_units():
    """12/4 v2 첫 실행에서 문법 형태로 걸린 말 ('13:15이며', '6,480억 원이다', '09:10부터', '게재되었고')."""
    body = "1. 일시 | 2026-11-20 | 13:15\n8. IR 자료 | 게재일시 | 2026-11-17\n시간 | 09:10 ~ 16:30\n당기순이익 | 6,480억"
    title = "기업설명회(IR)개최(안내공시)"
    assert V.unsupported_words_v2("일시 2026-11-20 13:15이며 시간 09:10부터 16:30까지이며 자료는 게재되었고 "
                                  "당기순이익 6,480억 원이다 [1].", title, body) == []
    assert V.unsupported_words_v2("기업설명회를 개최했으며 (10%) 이며 J.P. 모건이 참석한다 [1].", title,
                                  body + "\n주관 | J.P.Morgan") == ["모건이", "참석한다"]


def test_numbers_inside_terms_are_not_values():
    rec = record("기업설명회(IR)개최")
    bodies = bodies_for(rec, "4. 실시목적 | 2026년 3분기 경영실적 NDR\n5. 주요내용 | 1심 판결 설명")
    assert V.body_check_v2("3분기 경영실적 NDR 목적의 기업설명회(IR) 개최를 공시했다 [1].", rec, bodies) == []
    assert V.body_check_v2("1심 판결 설명을 위한 기업설명회(IR) 개최를 공시했다 [1].", rec, bodies) == []
    assert V._is_term("중도금1") and V._is_term("3분기") and not V._is_term("880주") and not V._is_term("2차") and not V._is_term("000이며")
    # 본문에 없는 용어는 숫자 검사를 받는다. 항목 번호('4. 실시목적')의 4는 값으로 치지 않는다
    assert kinds(V.body_check_v2("4분기 경영실적 기업설명회(IR) 개최를 공시했다 [1].", rec, bodies)) == \
        [V.NUMBER_NOT_IN_BODY]
    assert V.values_only("4. 실시목적 | (2) 3분기 | 1,000 | 12.5") == "   실시목적 |     3분기 | 1,000 | 12.5"


def test_number_followed_by_particle_is_one_value():
    """12/4 062040: 'USD 19,159,000이며'의 '000이며'를 용어로 봐 19159만 숫자로 남았었다."""
    rec = record("단일판매ㆍ공급계약체결")
    bodies = bodies_for(rec, "1. 계약금액 | 다. 상기 계약 금액은 USD 19,159,000 이며, 수주일자 환율 적용")
    assert V.body_check_v2("계약 금액 USD 19,159,000이며 단일판매ㆍ공급계약 체결을 공시했다 [1].", rec, bodies) == []
