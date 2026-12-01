"""C-11 후보별 C 엔진 재생 및 실행 기록.

공식 2026 실행은 DEC-38 개봉 가드를 입력 파일보다 먼저 검사하고,
DEC-39의 평가 종료일·발표 모델·비교 기준을 적용한다.
2025 리허설은 같은 입력 경로로 과거 B positions를 재생하며
``--kospi``가 없으면 KOSPI200을 대조 지수로 표시한다.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest import metrics as m5
from src.backtest.c11_report import KST, benchmark_mix, check_open, replay_candidate, write_run_record
from src.events.alerts import AlertBook
from src.portfolio.engine_adapter import build_engine, engine_inputs
from src.portfolio.t7rl import cd91_from_fred_csv, read_cd91, E_C53

MARKET_TABLES = ("prices", "status", "index", "delisted", "delisted_reused")
OFFICIAL_CANDIDATES = frozenset({"y_base", "y_p32", "y_n120", "y_c53", "y_e1", "y_pre", "nw_cap"})


def _named_paths(values: list[str], label: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{label}는 이름=파일 경로 형식이어야 합니다: {value}")
        name, raw = value.split("=", 1)
        if not name or name in out:
            raise ValueError(f"{label} 이름이 비었거나 중복됐습니다: {name}")
        out[name] = Path(raw)
    return out


def _read_monthly(path: Path) -> pd.Series:
    columns = pd.read_csv(path, nrows=0).columns
    return read_cd91(path) if {"month", "cd91_pct"}.issubset(columns) else cd91_from_fred_csv(path)


def _read_close(path: Path) -> pd.Series:
    frame = pd.read_parquet(path)
    if {"date", "close"} - set(frame):
        raise ValueError(f"지수 파일에 date·close가 없습니다: {path}")
    if "index_code" in frame and frame["index_code"].nunique() != 1:
        raise ValueError(f"지수 파일에는 한 종류의 지수만 있어야 합니다: {path}")
    close = pd.Series(frame["close"].to_numpy(dtype=float),
                      index=pd.DatetimeIndex(pd.to_datetime(frame["date"])).as_unit("ns"))
    if close.index.has_duplicates or not close.index.is_monotonic_increasing:
        raise ValueError(f"지수 날짜가 중복됐거나 정렬되지 않았습니다: {path}")
    return close


def _compare_nav(daily: pd.DataFrame, reference: pd.DataFrame, column: str,
                 candidate: str, reference_path: Path) -> float:
    if column not in reference:
        raise ValueError(f"B NAV에 {column} 열이 없습니다: {reference_path}")
    ref = pd.Series(reference[column].to_numpy(dtype=float),
                    index=pd.DatetimeIndex(pd.to_datetime(reference["date"])).as_unit("ns"))
    days = pd.DatetimeIndex(pd.to_datetime(daily["date"])).as_unit("ns")
    actual = ref.reindex(days)
    if actual.isna().any() or len(ref.loc[(ref.index >= days[0]) & (ref.index <= days[-1])]) != len(days):
        raise ValueError(f"{candidate}: B NAV의 평가 날짜가 C 결과와 다릅니다")
    difference = float(np.max(np.abs(actual.to_numpy() - daily[column].to_numpy(dtype=float))))
    if difference > 1e-9:
        raise ValueError(f"{candidate}: B와 C의 {column} 일별 NAV 최대 차이 {difference:.3g} > 1e-9")
    return difference


def _check_2026_period(signal_dates: list[str], end_date: str) -> None:
    """DEC-39의 첫·마지막 체결 신호일과 평가 종료일을 고정한다."""
    if (not signal_dates or signal_dates[0] != "2026-01-02"
            or signal_dates[-1] != "2026-11-20" or end_date != "2026-11-27"):
        raise ValueError("DEC-39 구간은 2026-01-02~11/20 신호, 평가 종료 11/27입니다")


def run(args: argparse.Namespace) -> Path:
    run_at = datetime.now(KST)  # 개봉 가드와 결과 기록에 같은 시각을 쓴다.
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.mode == "2026":
        check_open(config, run_at=run_at, allow_holdout=args.allow_holdout)
    elif args.allow_holdout:
        raise ValueError("2025 리허설에 --allow-holdout을 쓰지 않습니다")

    positions_paths = _named_paths(args.positions, "후보 비중")
    no_m9 = set(args.no_m9)
    no_b_nav = set(args.no_b_nav)
    if no_m9 - positions_paths.keys():
        raise ValueError(f"--no-m9 후보가 positions에 없습니다: {sorted(no_m9 - positions_paths.keys())}")
    if no_b_nav - positions_paths.keys():
        raise ValueError(f"--no-b-nav 후보가 positions에 없습니다: {sorted(no_b_nav - positions_paths.keys())}")
    if args.mode == "2026" and no_b_nav:
        raise ValueError("2026 B 후보의 일별 NAV 대조는 생략할 수 없습니다")
    if args.mode == "2026" and not OFFICIAL_CANDIDATES.issubset(positions_paths):
        raise ValueError(f"2026 후보 파일이 부족합니다: {sorted(OFFICIAL_CANDIDATES - positions_paths.keys())}")
    if len(positions_paths) < 2:
        raise ValueError("비교할 후보 비중이 2개 이상 필요합니다")
    if args.mode == "2026" and (args.kospi is None or args.b_nav_cd91 is None
                                 or args.b_nav_cash0 is None or args.nwcap_nav is None):
        raise ValueError("2026 공식 실행에는 코스피 종합과 B 후보·nw_cap 일별 NAV가 필요합니다")
    market_dir = Path(args.market_dir)
    market = {name: market_dir / f"{name}.parquet" for name in MARKET_TABLES}
    paths = {**market, "alerts": Path(args.alerts), "cd91": Path(args.cd91),
             **{f"positions_{name}": path for name, path in positions_paths.items()}}
    if args.kospi:
        paths["kospi"] = Path(args.kospi)
    if args.b_nav_cd91:
        paths["b_nav_cd91"] = Path(args.b_nav_cd91)
    if args.b_nav_cash0:
        paths["b_nav_cash0"] = Path(args.b_nav_cash0)
    if args.nwcap_nav:
        paths["nwcap_nav"] = Path(args.nwcap_nav)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"평가 입력 파일이 없습니다: {missing}")
    monthly = _read_monthly(paths["cd91"])
    if args.mode == "2026" and pd.Period("2026-10", freq="M") not in monthly.index:
        raise ValueError("FRED CD 91일물 2026-10 월평균이 없습니다. 11월 연장 전에 확인하세요")

    inputs = engine_inputs(*(pd.read_parquet(market[name]) for name in MARKET_TABLES))
    positions = {name: pd.read_parquet(path) for name, path in positions_paths.items()}
    dates_by_name = {name: sorted(pd.to_datetime(p["date"]).dt.strftime("%Y-%m-%d").unique())
                     for name, p in positions.items()}
    first_dates = next(iter(dates_by_name.values()))
    if any(dates != first_dates for dates in dates_by_name.values()):
        raise ValueError("후보별 신호일 집합이 다릅니다")
    if args.mode == "2026":
        _check_2026_period(first_dates, args.end_date)
    alerts = pd.read_parquet(paths["alerts"])
    book = AlertBook(alerts, inputs.bm_close.index,
                     int(config["events"]["cooldown_trading_days"]),
                     config["calendar"]["signal_cutoff_time"])
    cooldowns, liquidations = book.engine_alerts(first_dates[0], args.end_date)
    kospi_path = paths.get("kospi", market["index"])
    kospi = _read_close(kospi_path)
    b_cd = pd.read_csv(paths["b_nav_cd91"]) if args.b_nav_cd91 else None
    b_raw = pd.read_csv(paths["b_nav_cash0"]) if args.b_nav_cash0 else None
    nwcap_reference = pd.read_csv(paths["nwcap_nav"]) if args.nwcap_nav else None
    reports: dict[str, dict] = {}
    daily: dict[str, pd.DataFrame] = {}
    first_fill = None
    for name, p in positions.items():
        engine = build_engine(inputs, config, record_ledger=True,
                              cooldowns=None if name in no_m9 else cooldowns,
                              event_liquidations=None if name in no_m9 else liquidations)
        result, nav = replay_candidate(p, engine, monthly, end_date=args.end_date, benchmark=kospi)
        result["m9_applied"] = name not in no_m9
        if first_fill is None:
            first_fill = result["first_fill"]
        elif result["first_fill"] != first_fill:
            raise ValueError("후보별 첫 체결일이 다릅니다")
        if name == "nw_cap" and nwcap_reference is not None:
            result["b_cd91_nav_max_abs_diff"] = _compare_nav(
                nav.rename(columns={"nav_cd91": "nw_cap"}), nwcap_reference,
                "nw_cap", name, paths["nwcap_nav"])
            result["b_cash0_nav_max_abs_diff"] = _compare_nav(
                nav.rename(columns={"nav_cash0": "nw_cap_cash0"}), nwcap_reference,
                "nw_cap_cash0", name, paths["nwcap_nav"])
        elif b_cd is not None and name not in no_b_nav:
            result["b_cd91_nav_max_abs_diff"] = _compare_nav(nav.rename(columns={"nav_cd91": name}),
                                                               b_cd, name, name, paths["b_nav_cd91"])
        if name != "nw_cap" and b_raw is not None and name not in no_b_nav:
            result["b_cash0_nav_max_abs_diff"] = _compare_nav(nav.rename(columns={"nav_cash0": name}),
                                                                b_raw, name, name, paths["b_nav_cash0"])
        reports[name] = result
        daily[name] = nav

    days = pd.DatetimeIndex(pd.to_datetime(daily[next(iter(daily))]["date"])).as_unit("ns")
    close = kospi.reindex(days)
    if close.isna().any():
        raise ValueError("코스피 종합의 평가 거래일이 빠져 있습니다")
    equity = {"k_100": 1.0, "k_mix": E_C53}
    if "y_base" in positions:
        base = positions["y_base"].copy()
        base["date"] = pd.to_datetime(base["date"]).dt.strftime("%Y-%m-%d")
        executed = set(first_dates[:-1] if reports["y_base"]["last_signal_unexecuted_at_end"] else first_dates)
        cash = base[(base["ticker"] == "CASH") & base["date"].isin(executed)]
        equity["k_wbase"] = 1.0 - float(cash["target_weight"].mean())
    if "nw_cap" in positions:
        nwcap = positions["nw_cap"].copy()
        nwcap["date"] = pd.to_datetime(nwcap["date"]).dt.strftime("%Y-%m-%d")
        executed = set(first_dates[:-1] if reports["nw_cap"]["last_signal_unexecuted_at_end"] else first_dates)
        cash = nwcap[(nwcap["ticker"] == "CASH") & nwcap["date"].isin(executed)]
        equity["k_wnwcap"] = 1.0 - float(cash["target_weight"].mean())
    benchmark_results = {}
    for name, weight in equity.items():
        nav, filled = benchmark_mix(close, monthly, weight)
        benchmark_results[name] = {"equity_weight": weight, "cagr": m5.cagr(nav, trading_days=len(nav)-1),
                                   "mdd": m5.max_drawdown(nav), "final_nav": float(nav.iloc[-1]),
                                   "cd91_filled_months": filled}
        daily[name] = pd.DataFrame({"date": days, "nav_cd91": nav.to_numpy(),
                                    "kospi_close": close.to_numpy()})
    benchmark_source = "KOSPI composite (provided file)" if args.kospi else "KOSPI200 (2025 rehearsal)"
    metrics = {"mode": args.mode, "benchmark_source": benchmark_source,
               "period": [first_fill, args.end_date], "candidates": reports,
               "benchmarks": benchmark_results,
               "b_cash0_daily_available": b_raw is not None,
               "b_cd91_daily_available": b_cd is not None}
    out = Path(args.out_dir)
    write_run_record(out, config_path=config_path, inputs=paths, metrics=metrics,
                     daily_nav=daily, run_at=run_at, allow_holdout=args.allow_holdout)
    print(json.dumps({"out": str(out), "run_at_kst": run_at.isoformat(),
                      "candidates": list(reports), "benchmarks": list(benchmark_results)},
                     ensure_ascii=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="C-11 후보별 C 엔진·CD 91일물 평가")
    parser.add_argument("--mode", choices=("2025", "2026"), required=True)
    parser.add_argument("--market-dir", required=True)
    parser.add_argument("--alerts", required=True)
    parser.add_argument("--cd91", required=True)
    parser.add_argument("--kospi", help="2026 공식 비교에는 코스피 종합 가격 파일이 필수")
    parser.add_argument("--positions", action="append", required=True, help="이름=positions.parquet, 후보별 반복")
    parser.add_argument("--no-m9", action="append", default=[], help="M9 미적용 비교판 이름, 후보별 반복")
    parser.add_argument("--no-b-nav", action="append", default=[], help="B 일별 NAV가 없는 비교판 이름, 후보별 반복")
    parser.add_argument("--b-nav-cd91", help="B 후보별 CD 보정 NAV 열이 있는 CSV")
    parser.add_argument("--b-nav-cash0", help="B 후보별 현금 0%% 일별 NAV 열이 있는 CSV")
    parser.add_argument("--nwcap-nav", help="B nw_cap·nw_cap_cash0 일별 NAV 열이 있는 CSV")
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config", default="configs/prereg.yaml")
    parser.add_argument("--allow-holdout", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
