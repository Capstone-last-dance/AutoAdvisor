# C-04 실제 forward 보유 재생 점검 · 2026-12-13

## 범위와 입력

정식 태그 `ft-20261204`의 `positions/2026-12-04.parquet`을 현금 100%에서 시작해 C 공용 엔진으로 2026-12-11 종가까지 재생했다. 12/11은 다음 신호일이며, 이 호출에는 12/11 신호의 체결과 12/14 가격을 넣지 않았다. B의 `src.portfolio.weekly.replay_holdings`가 같은 기록에서 얻은 보유 종목 집합과 대조했다. 실행 코드는 main `0d00e4f`, 12/4 태그 커밋은 `285b41a60d0f674de60ba741f9f080c9520711f4`다.

A 공유 폴더 [`processed_data`](https://drive.google.com/drive/folders/1q8TuxEgvlMP8tYRJBXSrFsRIJegwNoGo)의 12/11판을 로컬 임시 폴더에 받아 SHA-256을 확인했다. 원본 파일과 `forward_log.csv`는 수정하지 않았다.

| 파일 | SHA-256 |
| --- | --- |
| `prices.parquet` | `de209c6586e27058dd874b264c945dcddc8653420ea1de70ece988581c755801` |
| `status.parquet` | `f2ea0771a7371a438b20bd402fcb6620cbcc07885b214dd5c4cd12f7c59901a8` |
| `index.parquet` | `1feddc84eb3ee210e5e3af41614f561f6a5bf3ae094a75b94d781c62c437793d` |
| `delisted.parquet` | `84f7d0502c2d97ea12ee2ba85eaa4e2d382847e18d6e418ed18a3263ef18e53b` |
| `delisted_reused.parquet` (기존 로컬본·공유 폴더와 동일) | `a73192de4525b05e626bd24bff5dc30e205546d6ed963bbaf5f9c1ff7ce80a25` |

가격·상태·지수는 12/4~12/11의 6거래일만 읽었다(가격·상태 각 16,624행). `delisted`는 이 기간에 해당하는 3행만 적용했고, 과거 `delisted_reused` 2행은 기간 밖이라 적용하지 않았다. PM의 `engine_alerts('2026-12-04', '2026-12-11')`를 사용했다. 구간 가격 표에 없는 종목코드 2개가 쿨다운 목록에 있어 엔진 입력 전에 그 2개만 제외했다. **12/4 기록 목표 120종목은 모두 구간 가격 표에 있었고 제외 대상과 겹치지 않았다.** 따라서 이 점검은 구간 보유 재생이며 전체 역사 가격표를 사용한 공식 사후 성과 실행은 아니다.

## 결과

| 항목 | 확인값 |
| --- | ---: |
| 12/4 기록 목표 종목 | 120 |
| 12/11 종가 실제 보유 종목 | 120 |
| B `replay_holdings`의 보유 집합과 차이 | 0종목 |
| 체결 직전 시작 NAV / 12/11 종가 NAV | 1.0000000000 / 0.9989369695 |
| 12/11 현금 비중 | 0.7003995461 |
| 종목 비중 + 현금 비중 | 1.0000000000 (부동소수점 오차 7e-16) |
| 음수 현금 / 미처리 청산 | 없음 / 0건 |

재생 경로가 12/11 이후 가격을 요구하지 않고, B와 C가 기록된 12/4 비중에서 같은 실제 보유 집합을 얻음을 확인했다. 위 구간 수익률 약 −0.1063%는 **중간 점검값**이다. 12/4 기록의 20거래일 사후 성과는 라벨 확정일 2027-01-07 장 마감 뒤, 12/11 기록은 2027-01-14 장 마감 뒤에만 계산한다. `forward_log.csv`의 빈 사후 열을 지금 채우지 않는다.

`tests/test_forward_outcomes.py`와 `tests/test_engine.py`는 30개 통과했다. `tests/portfolio/test_weekly.py`를 포함한 묶음에서는 24개가 `gymnasium` 미설치로 import 단계에서 실패했다(나머지 43개 통과). 현재 로컬 `.venv`에는 `gymnasium`·`stable_baselines3`·`torch`가 없으므로 B 주간 실행 테스트의 통과를 주장하지 않는다. 위 실데이터 보유 재생은 같은 환경에서 별도로 성공했다.
