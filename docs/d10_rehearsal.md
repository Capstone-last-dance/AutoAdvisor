# D-10 리허설 기록 (12/12~13, D 임소현)

명세서 6.12절 완료 기준 (1)~(4)를 새 가상환경에서 README만 따라 확인했다. 신호일은 정식 기록이 있는 2026-12-04이고, `--rehearsal`로 7단계 기록(`forward_log.csv`, 커밋, 태그, push)은 하지 않았다.

## 환경

| 항목 | 값 |
|---|---|
| 코드 | 공개 저장소를 새 폴더에 clone (main `39f0f62`, 대시보드는 #136 반영 뒤 `0e4e1a9`로 한 번 더 확인) |
| Python | 3.12.10, 새 `.venv` |
| 설치 | `pip install -r requirements-lock.txt` 성공, `pip check` 충돌 없음 (torch 2.15.0+cpu, streamlit 1.66.1, pandas 3.1.0, altair 6.3.0, lightgbm 4.7.0) |
| 데이터 | README "실행에 필요한 데이터" 표의 항목(`data/raw/`, `models/final/`)과 `.env`를 실행 PC의 같은 파일에서 복사 (파일 40,092개, 바이트 수 일치) |

설치는 pip 캐시에서 받아 내려받기 시간은 재지 못했다. 처음 설치하는 PC는 torch 때문에 더 오래 걸린다.

## 결과

| 기준 | 결과 | 근거 |
|---|---|---|
| (1) 설치·주간 실행·대시보드 | 통과 (README 보강 1건 필요) | 아래 실행 순서 |
| (2) 오류 단계 뒤는 실행 안 함, 종료 코드 1 | 통과 | 첫 시도에서 1단계가 실패하자 "1단계 M1 데이터 갱신 이후 단계는 실행하지 않았다"를 남기고 종료 코드 1. 테스트 `test_failure_stops_later_steps`, `test_failure_still_returns_one` |
| (3) 저장소에 키 값 없음 | 통과 | `.env`의 키 2개(8자 이상 값) 실제 값으로 추적 파일 1,173개와 전체 Git 이력(`git log --all -S`)을 검색해 0건 |
| (4) `validate`가 스키마 위반에 예외 | 통과 | 테스트 `test_invalid_frame_is_not_written`, `test_rejects` 등 |

전체 테스트: `python -m pytest` 1,231 통과, 2 건너뜀, 105 subtests 통과 (24분).

### 실행 순서와 시간

| 순서 | 명령 | 결과 | 시간 |
|---|---|---|---|
| 1 | `forward_ready --date 2026-12-04` | 종료 코드 2. 마감 지남(리허설이라 정상), KRX 원본·최종 모델·OpenDART 키 ✅, 경보·공시 항목은 `data/processed/index.parquet`가 없어 계산 안 됨 | 몇 초 |
| 2 | `run_weekly --date 2026-12-04 --rehearsal` (1차) | **1단계 실패**: `data/processed/sector.parquet` 없음. 이후 단계 실행 안 함, 종료 코드 1 | (PC 절전으로 측정 불가) |
| 3 | `build_openapi --snapshot 2026-11-02 --start 2010-01-04 --end 2026-12-04` | 성공 | 10분 24초 |
| 4 | `sector_kind --snapshot 2026-11-02` | 성공 (받아 둔 `kind/` 원본 사용, 인터넷 요청 없음) | 3초 |
| 5 | `run_weekly --date 2026-12-04 --rehearsal` (2차) | 1~7단계 완료, 스텁 없음, 종료 코드 0 | 18분 50초 |
| 6 | `streamlit run app/Home.py` | 6개 페이지 표시 (개요·이번 주 신호·주중 경보·근거·성과·forward test) | |

2차 단계별 시간: 1단계 8분 32초, 2단계 6분 56초, 3단계 1초, 4단계 1분 21초, 5·5b단계 1초 미만, 6단계 1분 45초, 7단계(리허설이라 기록 안 함) 0초.

### 정식 기록과 대조

| 파일 | 리허설 SHA-256 | 정식 | 결과 |
|---|---|---|---|
| `signals/2026-12-04.parquet` | `0a6601a81f38…` | 태그 `ft-20261204` | 바이트 동일 (457종목) |
| `positions/2026-12-04.parquet` | `dc3200d781d6…` | 태그 `ft-20261204` | 바이트 동일 (121행) |
| `evidence/2026-12-04.jsonl` | `c54a2bcca06c…` | deviation log 12/5 행의 공식 근거 SHA-256 | 바이트 동일 |

근거는 뉴스 0건이다. 12/4 뉴스 런은 15:30 뒤(12/5 20:47)에 받아 기본 규칙에서 빠지고, 대시보드의 보강본(`45727323…`)은 PM 승인으로 그 런을 더한 것이다 (deviation log 12/5).

## README에 반영한 것

1. 새로 clone한 PC는 주간 실행 전에 `build_openapi`와 `sector_kind`를 한 번 돌린다. `sector`는 1단계가 만들지 않고 옮기기만 해서, 이 순서 없이는 1단계가 멈춘다 ("실행에 필요한 데이터").
2. 11/06 사후 성과는 12/8에 기록했다 (PR #137).
3. 대시보드 접속은 12/8부터 공개다.
4. 배포 `requirements.txt` 패키지 목록의 altair는 PR #140에서 고친다.

## 남은 것

- forward test 화면의 "성과 기록" 칸이 `portfolio_return`만 세서, ER 평균만 있는 11/06 기록이 0건으로 보인다. 비중 없는 주는 `portfolio_return`이 원래 비어 있으므로 셈 기준을 고칠지 정한다 (D-09 파일).
- 정식 실행은 PC 절전을 끄고 돌린다. 1차 시도는 절전 때문에 시간이 의미 없었다.
