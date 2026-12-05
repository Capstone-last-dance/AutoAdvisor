"""DEC-39의 2016~2025·2026·연결 성과를 C 장부로 집계한다."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest import metrics as m5
from src.backtest.c11_cli import MARKET_TABLES, _read_close, _read_monthly
from src.backtest.c11_report import KST, _monthly_for_nav, benchmark_mix, check_open, replay_candidate, write_run_record
from src.backtest.ew_kospi import replay_equal_weight_kospi
from src.events.alerts import AlertBook
from src.portfolio.engine_adapter import build_engine, engine_inputs


def _equal_nav(reference: pd.Series, actual: pd.Series, name: str) -> float:
    if not actual.index.equals(reference.index) or not np.isfinite(actual.to_numpy()).all():
        raise ValueError(f"{name}: B·C 일별 NAV 날짜 또는 값이 다릅니다")
    difference = float(np.max(np.abs(actual.to_numpy() - reference.to_numpy())))
    if difference > 1e-9:
        raise ValueError(f"{name}: B·C 일별 NAV 차이 {difference:.3g} > 1e-9")
    return difference


def _cash_returns(days: pd.DatetimeIndex, monthly: pd.Series) -> np.ndarray:
    rates, _ = _monthly_for_nav(monthly, pd.Series(np.ones(len(days)), index=days))
    return np.array([(1.0 + float(rates.loc[days[i - 1].to_period("M")])) **
                     ((days[i] - days[i - 1]).days / 365.0) - 1.0
                     for i in range(1, len(days))])


def _stats(parts: list[pd.Series], monthly: pd.Series, *, include_first_fill_cost: bool = False) -> tuple[dict, pd.Series]:
    level = 1.0
    scaled = []
    excess = []
    trading_days = 0
    for part in parts:
        values = part.astype(float)
        if not include_first_fill_cost:
            values = values / float(values.iloc[0])
        days = pd.DatetimeIndex(values.index).as_unit("ns")
        daily = values.pct_change().to_numpy()[1:] - _cash_returns(days, monthly)
        excess.append(daily)
        scaled.append(values * level)
        level = float(scaled[-1].iloc[-1])
        trading_days += len(values) - 1
    path = pd.concat(scaled)
    if path.index.has_duplicates:
        path = path.loc[~path.index.duplicated(keep="last")]
    e = np.concatenate(excess)
    return ({"start": str(path.index[0].date()), "end": str(path.index[-1].date()),
             "trading_days": trading_days, "cumulative_return": level - 1.0,
             "cagr": m5.cagr([1.0, level], trading_days=trading_days),
             "mdd": m5.max_drawdown(path),
             "sharpe_vs_cd91": float(e.mean() / e.std(ddof=1) * np.sqrt(252)),
             "final_nav": level}, path)


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    days = pd.DatetimeIndex(pd.to_datetime(frame["date"])).as_unit("ns")
    if days.has_duplicates or not days.is_monotonic_increasing:
        raise ValueError("일별 NAV 날짜가 중복됐거나 정렬되지 않았습니다")
    return pd.Series(frame[column].to_numpy(dtype=float), index=days)


def run(args: argparse.Namespace) -> Path:
    run_at = datetime.now(KST)
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    check_open(config, run_at=run_at, allow_holdout=True)
    market_dir = Path(args.market_dir)
    market_paths = {name: market_dir / f"{name}.parquet" for name in MARKET_TABLES}
    paths = {**market_paths, "alerts_2016_2025": Path(args.alerts_2016_2025),
             "positions_2016_2025": Path(args.positions_2016_2025),
             "b_nav_2016_2025": Path(args.b_nav_2016_2025),
             "b_nav_2026": Path(args.b_nav_2026), "ew_members": Path(args.ew_members),
             "c11_nav_2026": Path(args.c11_dir) / "daily_nav_nw_cap.csv",
             "c11_metrics_2026": Path(args.c11_dir) / "metrics.json",
             "cd91": Path(args.cd91), "kospi": Path(args.kospi)}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"C-12 입력이 없습니다: {missing}")
    monthly = _read_monthly(paths["cd91"])
    frames = {name: pd.read_parquet(path) for name, path in market_paths.items()}
    inputs = engine_inputs(*(frames[name] for name in MARKET_TABLES))
    kospi = _read_close(paths["kospi"])
    members = pd.read_parquet(paths["ew_members"])
    positions = pd.read_parquet(paths["positions_2016_2025"])
    signals = sorted(pd.to_datetime(positions["date"]).dt.strftime("%Y-%m-%d").unique())
    if len(signals) != 520 or signals[0] != "2016-01-08" or signals[-1] != "2025-12-26":
        raise ValueError("nw_cap 2016~2025 신호일 집합이 B 인계와 다릅니다")
    alert_book = AlertBook(pd.read_parquet(paths["alerts_2016_2025"]), inputs.bm_close.index,
                           int(config["events"]["cooldown_trading_days"]),
                           config["calendar"]["signal_cutoff_time"])
    cooldowns, liquidations = alert_book.engine_alerts(signals[0], "2025-12-30")
    engine = build_engine(inputs, config, record_ledger=True,
                          cooldowns=cooldowns, event_liquidations=liquidations)
    old_report, old_daily = replay_candidate(positions, engine, monthly,
                                             end_date="2025-12-30", benchmark=kospi)
    old_b = pd.read_csv(paths["b_nav_2016_2025"])
    new_b = pd.read_csv(paths["b_nav_2026"])
    new_daily = pd.read_csv(paths["c11_nav_2026"])
    old_nw = _series(old_daily, "nav_cd91")
    new_nw = _series(new_daily, "nav_cd91")
    diffs = {
        "nw_cap_2016_2025": _equal_nav(_series(old_b, "nw_cap"), old_nw, "nw_cap 2016~2025"),
        "nw_cap_cash0_2016_2025": _equal_nav(_series(old_b, "nw_cap_cash0"),
                                               _series(old_daily, "nav_cash0"), "현금 0% 2016~2025"),
        "nw_cap_2026": _equal_nav(_series(new_b, "nw_cap"), new_nw, "nw_cap 2026"),
    }
    calendar = inputs.bm_close.index
    old_ew = replay_equal_weight_kospi(frames["prices"], members, calendar,
                                       segment="2016_2025", end_date="2025-12-30")
    new_ew = replay_equal_weight_kospi(frames["prices"], members, calendar,
                                       segment="2026", end_date="2026-11-27")
    diffs["ew_kospi_2016_2025"] = _equal_nav(_series(old_b, "ew_kospi"), old_ew,
                                              "동일가중 코스피 2016~2025")
    diffs["ew_kospi_2026"] = _equal_nav(_series(new_b, "ew_kospi"), new_ew,
                                        "동일가중 코스피 2026")
    old_kospi = kospi.reindex(old_nw.index)
    new_kospi = kospi.reindex(new_nw.index)
    if old_kospi.isna().any() or new_kospi.isna().any():
        raise ValueError("코스피 종합에 평가일 종가가 없습니다")
    old_kospi = old_kospi / old_kospi.iloc[0]
    new_kospi = new_kospi / new_kospi.iloc[0]
    diffs["kospi_2016_2025"] = _equal_nav(_series(old_b, "kospi"), old_kospi, "코스피 종합 2016~2025")
    diffs["kospi_2026"] = _equal_nav(_series(new_b, "kospi"), new_kospi, "코스피 종합 2026")
    def stock_fraction(frame: pd.DataFrame) -> float:
        cash = frame.loc[frame["ticker"] == "CASH", "target_weight"]
        if len(cash) != frame["date"].nunique():
            raise ValueError("nw_cap의 신호일별 CASH 행이 부족합니다")
        return 1.0 - float(cash.mean())
    old_weight = stock_fraction(positions)
    # 공식 C-11의 동일 기간 평균 주식 비중을 그대로 인계한다.
    c11 = json.loads(paths["c11_metrics_2026"].read_text(encoding="utf-8"))
    new_weight = float(c11["metrics"]["benchmarks"]["k_wnwcap"]["equity_weight"])
    if c11["metrics"]["period"] != ["2026-01-05", "2026-11-27"]:
        raise ValueError("C-11 공식 평가 기간과 C-12가 다릅니다")
    old_mix, _ = benchmark_mix(kospi.reindex(old_nw.index), monthly, old_weight)
    new_mix, _ = benchmark_mix(kospi.reindex(new_nw.index), monthly, new_weight)
    segments = {"nw_cap": (old_nw, new_nw), "ew_kospi": (old_ew, new_ew),
                "kospi": (old_kospi, new_kospi), "kospi_cash_mix": (old_mix, new_mix)}
    result = {}
    chained = {}
    for name, (old, new) in segments.items():
        costed = name == "nw_cap"
        old_stats, _ = _stats([old], monthly, include_first_fill_cost=costed)
        new_stats, _ = _stats([new], monthly, include_first_fill_cost=costed)
        total_stats, path = _stats([old, new], monthly, include_first_fill_cost=costed)
        result[name] = {"2016_2025": old_stats, "2026": new_stats, "chained": total_stats}
        chained[name] = path
    result["nw_cap"]["2016_2025"]["annual_turnover"] = old_report["annual_turnover"]
    record = {"comparison_basis": "KOSPI composite, equal-weight KOSPI, KOSPI + CD91 at nw_cap mean equity",
              "first_fill_cost": "nw_cap NAV starts from pre-fill 1; segment first-fill costs are included in cumulative return and CAGR",
              "old_equity_weight": old_weight, "new_equity_weight": new_weight,
              "b_c_daily_nav_max_abs_diff": diffs, "strategies": result,
              "c11_2026_run_at_kst": c11["run_at_kst"],
              "c11_2026_git_commit": c11["git_commit"]}
    days = chained["nw_cap"].index
    daily = pd.DataFrame({"date": days, **{name: path.reindex(days).to_numpy()
                                              for name, path in chained.items()}})
    if daily.drop(columns="date").isna().any().any():
        raise ValueError("연결 NAV의 날짜가 전략별로 다릅니다")
    out = Path(args.out_dir)
    write_run_record(out, config_path=config_path, inputs=paths, metrics=record,
                     daily_nav={"chained": daily}, run_at=run_at, allow_holdout=True)
    print(f"C-12 결과: {out} / B NAV 최대 차이 {max(diffs.values()):.3g}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-dir", required=True)
    parser.add_argument("--alerts-2016-2025", required=True)
    parser.add_argument("--positions-2016-2025", required=True)
    parser.add_argument("--b-nav-2016-2025", required=True)
    parser.add_argument("--b-nav-2026", required=True)
    parser.add_argument("--ew-members", required=True)
    parser.add_argument("--c11-dir", required=True)
    parser.add_argument("--cd91", required=True)
    parser.add_argument("--kospi", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config", default="configs/prereg.yaml")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
