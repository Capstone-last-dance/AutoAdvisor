# A02 12/4판으로 확정한 2026 라벨 보충 확인 (C)

[A02_processed 공유 폴더](https://drive.google.com/drive/folders/1q8TuxEgvlMP8tYRJBXSrFsRIJegwNoGo)의 2026-12-04 종가까지 갱신한 입력을 별도 스냅샷으로 받아 2026-12-07 KST에 C의 `build_labels`로 계산했다. 기존 [11/27판 예비 보고서](../20261206_C_2026_labels_preliminary/README.md)는 그대로 보관한다. 각 입력 SHA-256은 [`metrics.json`](metrics.json)에 있고 A의 `SHA256SUMS.txt`와 일치한다. 라벨의 초과수익 기준은 사전등록의 KOSPI200이다.

| 항목 | 11/27판 | 12/4판 |
| --- | ---: | ---: |
| 확정 신호일 | 1/2~10/23, 43일 | 1/2~10/30, 44일 |
| 신호 행 / 평가 가능 행 | 20,596 / 20,593 | 21,046 / 21,043 |
| 급락 점수 AUC | 0.55323 | 0.55381 |
| 급락 표시 lift | 1.37254 | 1.37942 |
| 순위 평균 IC / HAC t (maxlags=4) | 0.06742 / 2.11688 | 0.06617 / 2.11184 |

새로 확정한 **10/30 신호 450행**의 진입일은 11/02, h=20 종료일은 11/30이다. 이 중 급락 라벨은 21행, 플래그는 45행이다. 이전 43주 라벨 20,593행은 `(date, ticker, h)` 대응과 `ret`, `er`, `y_rank`, `y_crash` 값이 모두 일치했다(허용 오차 `1e-12`). 라벨 결측 3행도 그대로이며 모두 진입일 거래정지 때문이다.

A README에 따르면 과거 수정종가가 5종목에서 소급 조정됐다. 그중 배율이 큰 089150·080720은 이번 A-08 신호, B `nw_cap`·2026 후보 비중, 동일가중 코스피 구성종목에 없음을 확인했다. 새 `delisted` 행은 475250의 12/01 폐지 한 건이며 기존 행은 불변이다. 기존 11/27 종료 C-11·C-12 성과 보고서는 사용한 입력 지문과 함께 고정해 둔다.

이 결과는 **A-08 신호의 2026 예비 기술 통계**다. 2026 기준선 `base_prob`·B1~B3 진단 파일이 없어 G1·G3의 기준선 대비 공식 판정은 하지 않는다. C-05의 공식 판정 기간(2016~2025)과 `nw_cap`의 포트폴리오 성과도 변경하지 않는다.

재현에는 A-08 최종 신호와 A02 12/4판의 `prices`, `status`, `universe`, `index`, `delisted`, `delisted_reused` 파일이 필요하다. `delisted_reused`는 직전 판과 SHA가 같다. 저장소 루트에서 빈 출력 폴더를 지정한다.

```powershell
.\.venv\Scripts\python.exe reports\20261206_C_2026_labels_preliminary\reproduce.py `
  --input-root . `
  --data-dir data\interim\A02_processed_20261204 `
  --output .\tmp_2026_labels_1204_recheck `
  --run-date 2026-12-07
```

원시 라벨과 데이터 스냅샷은 Git에 넣지 않는다. 출력 `metrics.json`을 이 폴더의 기록과 대조하면 된다.
