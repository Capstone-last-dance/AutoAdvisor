"""Weekly-cadence G6 replacement experiment (h=1, 5, 20 forecasts).

All three forecast horizons use the same weekly signal dates and weekly
rebalancing. This is a documented scope change from the preregistered G6
daily/5-day/20-day trading cadence; it is never labelled that original test.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import metrics as m5
from src.backtest.c10_report import _period_end, _read_composite, _replay
from src.models.ranker import train_ranker
from src.models.splits import label_end_dates, make_folds
from src.portfolio.engine_adapter import build_engine, engine_inputs
from src.portfolio.params import load_prereg


YEARS = tuple(range(2016, 2026))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_labels(folder: Path, h: int) -> pd.DataFrame:
    frames = []
    for year in range(2011, 2026):
        path = folder / f"labels_{year}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path)
        frames.append(frame.loc[frame["h"].eq(h)])
    labels = pd.concat(frames, ignore_index=True)
    labels["date"] = pd.to_datetime(labels["date"])
    if labels.duplicated(["date", "ticker", "h"]).any():
        raise ValueError("Duplicate label key")
    return labels


def read_end_dates(folder: Path, h: int) -> dict:
    path = folder / "end_dates.parquet"
    frame = pd.read_parquet(path)
    return label_end_dates(frame, h)


def train_weekly(features_path: Path, labels_dir: Path, calendar_path: Path,
                 out: Path, years: tuple[int, ...] = YEARS,
                 horizons: tuple[int, ...] = (1, 5, 20)) -> dict:
    features = pd.read_parquet(features_path)
    features["date"] = pd.to_datetime(features["date"])
    if features.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate feature key")
    if features["date"].max().year < 2026:
        raise ValueError("Expected a post-2025 boundary for purge")
    calendar = pd.read_parquet(calendar_path)
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(calendar["date"]).unique()))
    weekly = pd.DatetimeIndex(sorted(features["date"].unique()))
    if not weekly.isin(dates).all():
        raise ValueError("Weekly signal date missing from trading calendar")
    out.mkdir(parents=True, exist_ok=True)
    meta: dict = {
        "classification": "weekly-cadence G6 replacement; not preregistered G6 trading cadence",
        "signal_cadence": "all h weekly, same Friday/last-trading-day signal dates",
        "forecast_horizons_trading_days": [1, 5, 20],
        "years": list(years),
        "inputs_sha256": {str(features_path): sha256(features_path), str(calendar_path): sha256(calendar_path),
                           str(labels_dir / "end_dates.parquet"): sha256(labels_dir / "end_dates.parquet")},
        "folds": {},
    }
    progress_path = out / "training_progress.json"
    if progress_path.is_file():
        previous = json.loads(progress_path.read_text(encoding="utf-8"))
        if previous.get("inputs_sha256") != meta["inputs_sha256"]:
            raise ValueError("Saved training progress has different inputs")
        meta["folds"] = previous.get("folds", {})
    if set(horizons) - {1, 5, 20}:
        raise ValueError("Only h=1,5,20 are supported")
    for h in horizons:
        labels = read_labels(labels_dir, h)
        actual = read_end_dates(labels_dir, h)
        folds = make_folds(weekly, dates, h=h, test_years=years, actual_end_dates=actual)
        meta["folds"].setdefault(str(h), {})
        for fold in folds:
            target = out / f"predictions_h{h}_{fold.test_year}.parquet"
            if target.exists():
                pred = pd.read_parquet(target)
                expected = set(fold.test.strftime("%Y-%m-%d"))
                observed = set(pd.to_datetime(pred["date"]).dt.strftime("%Y-%m-%d"))
                if expected != observed or pred.duplicated(["date", "ticker"]).any():
                    raise ValueError(f"Existing fold does not match: {target}")
                recorded = meta["folds"][str(h)].get(str(fold.test_year), {})
                if recorded and recorded.get("predictions_sha256") != sha256(target):
                    raise ValueError(f"Saved fold checksum changed: {target}")
                meta["folds"][str(h)][str(fold.test_year)] = {
                    **recorded, "test_dates": len(fold.test), "test_rows": len(pred),
                    "predictions_sha256": sha256(target),
                }
                progress_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"h={h} fold={fold.test_year} resumed rows={len(pred)}", flush=True)
                continue
            started = time.perf_counter()
            result = train_ranker(h, features=features, labels=labels, folds=[fold], n_jobs=4)[0]
            pred = result.predictions[["date", "ticker", "rank_score", "rank"]].copy()
            pred.to_parquet(target, index=False)
            meta["folds"][str(h)][str(fold.test_year)] = {
                "train_dates": len(fold.train), "validation_dates": len(fold.val),
                "test_dates": len(fold.test), "test_rows": len(pred),
                "params": result.params, "val_rank_ic": result.val_ic,
                "predictions_sha256": sha256(target), "seconds": time.perf_counter() - started,
            }
            progress_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"h={h} fold={fold.test_year} rows={len(pred)} seconds={meta['folds'][str(h)][str(fold.test_year)]['seconds']:.1f}", flush=True)
    return meta


def _positions(predictions: pd.DataFrame, expected_dates: pd.DatetimeIndex) -> pd.DataFrame:
    x = predictions.copy()
    x["date"] = pd.to_datetime(x["date"])
    if x.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate prediction key")
    if not pd.DatetimeIndex(sorted(x["date"].unique())).equals(expected_dates):
        raise ValueError("Prediction dates differ from the shared weekly calendar")
    top = x.sort_values(["date", "rank_score", "ticker"], ascending=[True, False, True]).groupby("date", sort=False).head(20)
    if (top.groupby("date").size() != 20).any():
        raise ValueError("Every weekly signal needs 20 candidates")
    result = top[["date", "ticker"]].copy()
    result["target_weight"] = 0.05
    cash = pd.DataFrame({"date": expected_dates, "ticker": "CASH", "target_weight": 0.0})
    return pd.concat([result, cash], ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


def _annual_excess(nav: pd.Series, benchmark: pd.Series) -> float:
    days = nav.index
    if days[0] != benchmark.index[0] or not days.equals(benchmark.index):
        raise ValueError("NAV and benchmark calendars differ")
    n = len(days) - 1
    return m5.annual_excess_return(np.r_[1.0, nav.to_numpy()[1:]], benchmark.to_numpy(), trading_days=n)


def replay_weekly(predictions_dir: Path, h20_path: Path, market: Path, kospi: Path,
                  config: Path, features_path: Path, labels_dir: Path,
                  calendar_path: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(f"Will not overwrite results: {out}")
    training_inputs = {
        str(features_path): sha256(features_path),
        str(calendar_path): sha256(calendar_path),
        str(labels_dir / "end_dates.parquet"): sha256(labels_dir / "end_dates.parquet"),
    }
    progress = json.loads((predictions_dir / "training_progress.json").read_text(encoding="utf-8"))
    for path, expected in training_inputs.items():
        if progress["inputs_sha256"].get(path) != expected:
            raise ValueError(f"Training input checksum changed: {path}")
    cfg = load_prereg(config)
    table_names = ("prices", "status", "index", "delisted", "delisted_reused")
    inputs = engine_inputs(*(pd.read_parquet(market / f"{name}.parquet") for name in table_names))
    days = inputs.bm_close.index
    benchmark = _read_composite(kospi, days)
    source20 = pd.read_parquet(h20_path)
    weekly = pd.DatetimeIndex(sorted(pd.to_datetime(source20["date"]).unique()))
    weekly = weekly[(weekly.year >= 2016) & (weekly.year <= 2025)]
    if len(weekly) != 520:
        raise ValueError(f"Expected 520 weekly signals, got {len(weekly)}")
    dates = weekly.strftime("%Y-%m-%d").tolist()
    last = _period_end(days, dates[-1])
    free_cfg = copy.deepcopy(cfg)
    for key in ("sell_tax", "commission_per_side", "slippage_per_side"):
        free_cfg["costs"][key] = 0.0
    summary, series, positions_all = {}, [], []
    for h in (1, 5, 20):
        if h == 20:
            pred = source20
            source = "A-07 official v7 weekly predictions"
        else:
            files = [predictions_dir / f"predictions_h{h}_{year}.parquet" for year in YEARS]
            if any(not path.is_file() for path in files):
                raise FileNotFoundError(f"Incomplete h={h} predictions")
            pred = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
            source = "A-09 train_ranker, 10 walk-forward folds, weekly dates"
        positions = _positions(pred, weekly)
        positions["h"] = h
        positions_all.append(positions)
        for cost_label, run_cfg in (("gross", free_cfg), ("net", cfg)):
            engine = build_engine(inputs, run_cfg, record_ledger=True)
            replay = _replay(positions, dates, engine, last, benchmark=benchmark)
            bm = benchmark.reindex(replay.nav.index)
            if bm.isna().any():
                raise ValueError("Missing benchmark during replay")
            n = len(replay.nav) - 1
            nav_for_cagr = np.r_[1.0, replay.nav.to_numpy()[1:]]
            stats = {
                "source": source,
                "signal_count": len(dates), "weekly_active_samples": len(replay.excess),
                "first_fill": replay.nav.index[0].strftime("%Y-%m-%d"),
                "last_signal": dates[-1], "last_nav_day": last[1],
                "annual_excess": _annual_excess(replay.nav, bm),
                "cagr": m5.cagr(nav_for_cagr, trading_days=n),
                "mdd": m5.max_drawdown(replay.nav.to_numpy()),
                "ir": m5.information_ratio(replay.excess),
                "annual_turnover": m5.annual_turnover(
                    np.r_[replay.turnover, replay.last_turnover], trading_days=n),
                "final_nav": float(replay.nav.iloc[-1]),
            }
            summary[f"h{h}_{cost_label}"] = stats
            series.append(pd.DataFrame({"date": replay.nav.index, "h": h,
                                        "cost_mode": cost_label, "nav": replay.nav.to_numpy()}))
            print(f"replay h={h} {cost_label} annual_excess={stats['annual_excess']:+.5f}", flush=True)
    if any(not np.array_equal(series[0]["date"], frame["date"]) for frame in series):
        raise ValueError("Strategies have different NAV calendars")
    out.mkdir(parents=True)
    pd.DataFrame([{"h": h, "cost_mode": mode, **summary[f"h{h}_{mode}"]}
                  for h in (1, 5, 20) for mode in ("gross", "net")]).to_csv(
                      out / "summary.csv", index=False)
    pd.concat(series, ignore_index=True).to_csv(out / "nav.csv", index=False)
    pd.concat(positions_all, ignore_index=True).to_parquet(out / "positions.parquet", index=False)
    record = {
        "classification": "weekly-cadence replacement experiment; original G6 daily/5-day/20-day cadence not tested",
        "benchmark": "KOSPI composite price index; labels retain original KOSPI200 definition",
        "signal_and_rebalance": "weekly for h=1,5,20; top-20 equal weight; no buffer, M8 or M9",
        "costs": "gross zero; net prereg costs; common C execution engine",
        "cash_return": "zero per prereg M5; no target cash except rejected orders",
        "results": summary,
        "h1_net_excess_positive": summary["h1_net"]["annual_excess"] > 0,
        "h1_net_excess_hypothesis_met": summary["h1_net"]["annual_excess"] < 0,
        "inputs_sha256": {
            **{"A_v7_signals": sha256(h20_path), "KOSPI_composite": sha256(kospi),
               "prereg": sha256(config), "A_v7_features": training_inputs[str(features_path)],
               "trading_calendar": training_inputs[str(calendar_path)],
               "label_end_dates": training_inputs[str(labels_dir / "end_dates.parquet")]},
            **{f"market/{n}": sha256(market / f"{n}.parquet") for n in table_names},
            **{f"labels/{year}": sha256(labels_dir / f"labels_{year}.parquet")
               for year in range(2011, 2026)},
            **{f"trained/h{h}/{y}": sha256(predictions_dir / f"predictions_h{h}_{y}.parquet")
               for h in (1, 5) for y in YEARS},
        },
    }
    (out / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--labels-dir", type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="*", default=list(YEARS))
    parser.add_argument("--horizons", type=int, nargs="*", default=[1, 5, 20])
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--h20-signals", type=Path)
    parser.add_argument("--market", type=Path)
    parser.add_argument("--kospi", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--report-out", type=Path)
    args = parser.parse_args()
    if args.replay:
        if any(x is None for x in (args.h20_signals, args.market, args.kospi,
                                   args.config, args.features, args.labels_dir,
                                   args.calendar, args.report_out)):
            parser.error("--replay needs --h20-signals, --market, --kospi, --config, --features, --labels-dir, --calendar and --report-out")
        replay_weekly(args.out, args.h20_signals, args.market, args.kospi,
                      args.config, args.features, args.labels_dir, args.calendar,
                      args.report_out)
        return
    if any(x is None for x in (args.features, args.labels_dir, args.calendar)):
        parser.error("training needs --features, --labels-dir and --calendar")
    train_weekly(args.features, args.labels_dir, args.calendar, args.out,
                 tuple(args.years), tuple(args.horizons))


if __name__ == "__main__":
    main()
