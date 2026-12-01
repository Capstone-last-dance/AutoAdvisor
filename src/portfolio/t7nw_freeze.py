r"""nw_cap forward 고정 입력 만들기 (B, 한 번). 결과: reports/20261130_B_t7nw/ (git에 둔다, DEC-37처럼)

    .\.venv\Scripts\python.exe -X utf8 -m src.portfolio.t7nw_freeze

forward에서 E_RL(T7-80-RL 정책)을 이어 정하려면 2026 실행의 바구니 가격·장부를 이어야 한다. 그 값은 DEC-38 2026 실행
(explore/b09/t7rl_2026.py, 11/30)에서 나왔고 입력(A 2026 신호, PM M9 2026 경보)이 git 밖이라, 필요한 값만 고정한다.

입력 (로컬, git 밖. SHA-256을 manifest.json sources에 남긴다)
- explore/b09/runs/y2026/: positions/y_e1.parquet(E = 1 바구니 목표)·y_base.parquet(T7-80-RL, E 경로), nav_daily_cash0.csv
  (E = 1 바구니 일별 NAV, 현금 0), y2026_judgment.json(M9 run_id, FRED 파일 지문), fred/*.csv (11/26 내려받기)
- alerts/wf_{M9 run_id}.parquet, data/processed (11/27 종가판), reports/20261120_B_t7rl (고정 바구니 가격·FRED·CD 91일물·정책)
출력 (inputs/)
- basket_px_2026.csv: 2026-01-02~11-27 바구니 가격 = 2025 마지막 고정 가격 × E = 1 NAV (t7rl.chain_basket, 첫 체결 전은 그대로)
- basket_hold_20261127.csv: E = 1 바구니의 11/27 종가 보유 비중 (y_e1 목표를 같은 C 엔진·M9로 다시 돌림. forward 다리용)
- decisions_2026.csv: 2026 리밸런싱 결정일 24개의 E(y_base)와 그날 장부 비중
- cd91_2026.csv: 2026-01~11 CD 91일물 (2026 실행과 같은 값, 11월은 10월 값으로 채움)
확인 (다르면 멈춘다)
- 2026 E 경로: 고정 정책(폴드 2026)으로 위 바구니 가격·FRED·CD 91일물에서 다시 정한 24개 E가 y_base의 E와 같다
- 바구니 NAV: 다시 돌린 E = 1 바구니의 일별 NAV가 nav_daily_cash0.csv와 같다 (11/26까지. 11/27은 아래 주)
  11/27 하루는 2026 실행이 평가만 한 날(run_period 끝)이고 여기서는 그날 M9 청산까지 처리한 종가 보유(run_to_signal_close)라
  청산이 있으면 다를 수 있다. 차이를 manifest에 적는다.
가드: 2026 홀드아웃 신호일 자료라 사전등록 개봉일 이후에만 만든다 (assert_outcome_dates_allowed, t7rl.run_holdout과 같다).
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import io
from src.common.guards import assert_outcome_dates_allowed
from src.portfolio import t7nw, t7rl
from src.portfolio.buffer_wf_report import daily_nav, targets_by_date
from src.portfolio.engine_adapter import build_engine, engine_inputs
from src.portfolio.params import PREREG_PATH, load_prereg
from src.portfolio.rl_fold_report import m9_schedule

Y26 = io.ROOT / "explore" / "b09" / "runs" / "y2026"
NAV_TOL = 1e-9


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> dict:
    cfg = load_prereg(PREREG_PATH)
    h0, h1 = cfg["splits"]["holdout_signal_range"]
    today = datetime.now(timezone(timedelta(hours=9))).date()
    assert_outcome_dates_allowed([h0, h1], policy=t7rl.holdout_access_policy(cfg), allow_holdout=True, run_date=today)

    judg = json.loads((Y26 / "y2026_judgment.json").read_text(encoding="utf-8"))
    inp = judg["inputs"]
    m9_run = inp["m9"]
    sources = {p.relative_to(io.ROOT).as_posix(): _sha(p) for p in
               [Y26 / "positions" / "y_e1.parquet", Y26 / "positions" / "y_base.parquet", Y26 / "nav_daily_cash0.csv",
                Y26 / "y2026_judgment.json", io.ROOT / "alerts" / f"wf_{m9_run}.parquet",
                *(Y26 / "fred" / f"{k}.csv" for k in t7nw.FRED_SERIES)]}
    for k, rec in inp["fred"].items():
        if sources[rec["path"]] != rec["sha256"]:
            raise SystemExit(f"FRED {k} 파일이 2026 실행 때와 다르다")

    pos_e1 = pd.read_parquet(Y26 / "positions" / "y_e1.parquet")
    pos_base = pd.read_parquet(Y26 / "positions" / "y_base.parquet")
    run_dates = sorted(pd.to_datetime(pos_e1["date"]).dt.strftime("%Y-%m-%d").unique())
    first, last, n = inp["run_signal_dates"]["signals"]
    if (run_dates[0], run_dates[-1], len(run_dates)) != (first, last, n):
        raise SystemExit(f"y_e1 신호일이 2026 실행 기록과 다르다: {run_dates[0]}~{run_dates[-1]} {len(run_dates)}개")
    nav0 = pd.read_csv(Y26 / "nav_daily_cash0.csv", parse_dates=["date"]).set_index("date")["y_e1"].astype(float)
    nav0.index = pd.DatetimeIndex(nav0.index).as_unit("ns")
    if nav0.index[-1] != t7nw.BRIDGE_FROM:
        raise SystemExit(f"nav_daily_cash0.csv 끝이 {t7nw.BRIDGE_FROM.date()}가 아니다")

    px0, raw0, cd0 = t7rl.frozen_inputs()
    tables = {k: io.read_table(k) for k in ("prices", "status", "index", "delisted", "delisted_reused")}
    einputs = engine_inputs(*tables.values())
    cal = pd.DatetimeIndex(einputs.bm_close.index).as_unit("ns")
    px_all = t7rl.chain_basket(px0, nav0, cal[cal <= t7nw.BRIDGE_FROM])
    px26 = px_all[px_all.index > px0.index[-1]]

    # 2026 결정과 E 경로 확인
    reb = run_dates[0::t7rl.EVERY]
    e_base = (pos_base.assign(date=pd.to_datetime(pos_base["date"])).groupby("date")["exposure"].first()
              .reindex(pd.to_datetime(reb)))
    if e_base.isna().any():
        raise SystemExit("y_base에 리밸런싱 결정일 E가 없다")
    fred = {k: Y26 / "fred" / f"{k}.csv" for k in t7nw.FRED_SERIES}
    raw = {k: pd.concat([raw0[k], t7rl.read_fred_csv(fred[k])[lambda s: s.index > t7rl.FROZEN_END]]).sort_index()
           for k in t7rl.US_SERIES}
    us = t7rl.us_table(raw)
    cd_new = t7rl.cd91_from_fred_csv(fred[t7nw.CD91_SERIES])
    cd, filled = t7rl.extend_monthly(pd.concat([cd0, cd_new[cd_new.index > cd0.index.max()]]).sort_index(),
                                     t7nw.CD91_FROZEN_LAST)
    cd26 = cd[(cd.index > cd0.index.max()) & (cd.index <= t7nw.CD91_FROZEN_LAST)]
    rate, tax = t7rl.cost_rates(cfg)
    policy = t7rl.load_policy(t7rl.FINAL_FOLD)
    fm = t7rl.feature_matrix(px_all, us, reb)
    dec = t7rl.exposure_path(px_all, fm, lambda d: policy, t7rl.cash_daily(px_all.index, cd), rate, tax)
    e_diff = float(np.max(np.abs(dec["exposure"].to_numpy() - e_base.to_numpy())))
    if e_diff > 1e-12:
        raise SystemExit(f"정책으로 다시 정한 2026 E가 y_base와 다르다 (최대 차이 {e_diff})")

    # E = 1 바구니를 다시 돌려 11/27 종가 보유
    m9 = m9_schedule(m9_run, run_dates[0], str(t7nw.BRIDGE_FROM.date()))
    engine = build_engine(einputs, cfg, cooldowns=m9.cooldowns, event_liquidations=m9.liquidations, record_ledger=True)
    targets = targets_by_date(pos_e1)
    state = engine.initial_state()
    # forward와 같은 체결 함수(run_to_signal_close)로 잇는다. 보유 경로는 run_period와 같다 (C PR #22)
    ends = [*run_dates[1:], str(t7nw.BRIDGE_FROM.date())]
    for d, nxt in zip(run_dates, ends):
        res = engine.run_to_signal_close(state, targets[d], d, nxt)
        state = res.state
    hold = {str(k): float(v) for k, v in res.weights_obs.items() if v > 0.0}
    nav = daily_nav(engine.ledger)
    nav.index = pd.DatetimeIndex(nav.index).as_unit("ns")
    common = nav0.index[nav0.index < t7nw.BRIDGE_FROM]
    nav_diff = float(np.max(np.abs(nav.reindex(common).to_numpy() / nav0.reindex(common).to_numpy() - 1.0)))
    if not nav.index.equals(nav0.index) or nav_diff > NAV_TOL:
        raise SystemExit(f"다시 돌린 E = 1 바구니 NAV가 2026 실행과 다르다 (최대 상대 차이 {nav_diff})")
    last_diff = float(nav.iloc[-1] / nav0.iloc[-1] - 1.0)

    out = t7nw.RUN_DIR / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": px26.index.strftime("%Y-%m-%d"), "px": px26.to_numpy()}).to_csv(
        out / "basket_px_2026.csv", index=False, float_format="%.17g")
    pd.DataFrame(sorted(hold.items()), columns=["ticker", "weight"]).to_csv(
        out / "basket_hold_20261127.csv", index=False, float_format="%.17g")
    pd.DataFrame({"date": pd.to_datetime(reb).strftime("%Y-%m-%d"), "exposure": dec["exposure"].to_numpy(),
                  "book_weight": dec["book_weight"].to_numpy()}).to_csv(
        out / "decisions_2026.csv", index=False, float_format="%.17g")
    pd.DataFrame({"month": cd26.index.astype(str), "cd91_pct": cd26.to_numpy() * 100.0}).to_csv(
        out / "cd91_2026.csv", index=False, float_format="%.17g")

    # CSV로 다시 읽어도 같은지 (float 17자리)
    fz = t7nw.load_frozen(t7nw.RUN_DIR, verify=False)
    if not (np.array_equal(fz.px26.to_numpy(), px26.to_numpy()) and fz.hold == hold
            and np.allclose(fz.cd26.to_numpy(), cd26.to_numpy(), rtol=0, atol=1e-15)):
        raise SystemExit("CSV로 다시 읽은 값이 다르다")
    chk = t7nw.rl_path(pd.concat([px0, fz.px26]), us, pd.concat([cd0, fz.cd26]), fz.decisions,
                       [str(t7nw.BRIDGE_FROM.date())], policy, rate, tax)

    manifest = {
        "model": t7nw.MODEL_ID, "run_id": t7nw.RUN_ID, "frozen": today.isoformat(),
        "purpose": "nw_cap forward의 E_RL(T7-80-RL 폴드 2026 정책) 관측을 2026 실행에서 잇기 위한 고정 입력",
        "files": {f"inputs/{p.name}": _sha(p) for p in sorted(out.glob("*.csv"))},
        "sources": sources,
        "depends_on": {"reports/20261120_B_t7rl": "manifest.json (바구니 가격 2011~2025, FRED ~2025, CD 91일물 ~2025-12, 정책)"},
        "checks": {
            "e_2026_vs_y_base_max_abs_diff": e_diff, "decisions": len(reb),
            "basket_nav_vs_2026_run_max_rel_diff_to_1126": nav_diff, "basket_nav_20261127_rel_diff": last_diff,
            "hold_names": len(hold), "hold_stock_weight": float(sum(hold.values())),
            "cd91_filled_months": filled, "us_last_date": str(us.index[-1].date()),
            "e_rl_20261127_check": float(chk["exposure"].iloc[-1]),
        },
        "note": ("2026 실행: explore/b09/t7rl_2026.py (11/30, 성과 끝 11/27). 바구니 가격은 11/27 종가까지다. "
                 "forward는 11/27 종가 보유를 다리로 들고 forward 바구니 첫 체결일부터 그 NAV를 잇는다 (t7nw.assemble_px)."),
    }
    (t7nw.RUN_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    t7nw.load_frozen(t7nw.RUN_DIR, verify=True)
    print(json.dumps(manifest["checks"], ensure_ascii=False, indent=1))
    print(f"고정 입력: {t7nw.RUN_DIR.relative_to(io.ROOT).as_posix()}/ ({len(manifest['files'])}개 파일)")
    return manifest


if __name__ == "__main__":
    main()
    sys.exit(0)
