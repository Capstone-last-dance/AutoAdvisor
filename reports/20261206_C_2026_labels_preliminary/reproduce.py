from __future__ import annotations

import hashlib
import json
import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.backtest.labels import LabelRules, build_labels
from src.common.guards import DataAccessPolicy


parser = argparse.ArgumentParser(description="2026 확정 라벨의 C 기술 지표 확인")
parser.add_argument("--input-root", type=Path, required=True,
                    help="A 신호와 공용 data/processed 파일이 있는 저장소 경로")
parser.add_argument("--data-dir", type=Path,
                    help="버전 고정된 공용 parquet 디렉터리 (기본: input-root/data/processed)")
parser.add_argument("--signals", type=Path,
                    help="A-08 최종 2026 신호 파일 (기본: input-root/data/interim/A08...)")
parser.add_argument("--output", type=Path, required=True,
                    help="결과를 쓸 빈 디렉터리")
parser.add_argument("--run-date", type=date.fromisoformat, default=date(2026, 12, 6))
args = parser.parse_args()
ROOT = args.input_root.resolve()
DATA = args.data_dir.resolve() if args.data_dir else ROOT / "data" / "processed"
SIGNALS = args.signals.resolve() if args.signals else ROOT / "data" / "interim" / "A08_final2026_signals_20261130" / "wf_20261130_A_final2026.parquet"
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
if any(OUT.iterdir()):
    raise ValueError("--output은 빈 디렉터리여야 합니다")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


config = yaml.safe_load((ROOT / "configs" / "prereg.yaml").read_text(encoding="utf-8"))
splits = config["splits"]
policy = DataAccessPolicy(
    date(2025, 12, 31),
    date.fromisoformat(splits["holdout_signal_range"][0]),
    date.fromisoformat(splits["holdout_signal_range"][1]),
    date.fromisoformat(splits["holdout_open_date"]),
)
rules = LabelRules(tuple(config["labels"]["horizons_days"]),
                   config["labels"]["main_horizon_days"],
                   config["labels"]["crash_excess_threshold"])
signals = pd.read_parquet(SIGNALS)
signal_days = sorted(pd.to_datetime(signals["date"]).dt.date.unique())
index = pd.read_parquet(DATA / "index.parquet")
index = index.loc[index["date"].ge("2025-12-29")].copy()
trading_days = sorted(pd.to_datetime(index.loc[index["index_code"].eq("KOSPI200"), "date"]).dt.date.unique())
last_day = trading_days[-1]
positions = {day: ix for ix, day in enumerate(trading_days)}
mature = [day for day in signal_days if day <= policy.holdout_end
          and positions[day] + 1 + rules.main_horizon_days < len(trading_days)]
print(f"Available signal days: {len(mature)}, latest: {mature[-1]}, market close: {last_day}", flush=True)
prices = pd.read_parquet(DATA / "prices.parquet", filters=[("date", ">=", pd.Timestamp("2025-12-29"))])
status = pd.read_parquet(DATA / "status.parquet", filters=[("date", ">=", pd.Timestamp("2025-12-29"))])
universe = pd.read_parquet(DATA / "universe.parquet")
universe = universe.loc[universe["date"].isin(pd.to_datetime(mature))].copy()
print(f"Inputs: prices={len(prices)} status={len(status)} universe={len(universe)}", flush=True)
result = build_labels(
    prices=prices, index=index, universe=universe, status=status,
    delisted=pd.read_parquet(DATA / "delisted.parquet"),
    delisted_reused=pd.read_parquet(DATA / "delisted_reused.parquet"),
    trading_days=trading_days, signal_dates=mature, rules=rules,
    policy=policy, allow_holdout=True, run_date=args.run_date,
)
labels = result.labels.loc[result.labels["h"].eq(20)].copy()
labels.to_parquet(OUT / "labels_h20.parquet", index=False)
joined = signals.loc[signals["date"].isin(pd.to_datetime(mature))].merge(
    labels[["date", "ticker", "er", "y_crash"]], on=["date", "ticker"],
    how="left", validate="one_to_one", indicator=True,
)
from src.backtest import metrics as m5

usable = joined.loc[joined["_merge"].eq("both") & joined["y_crash"].isin([0, 1])].copy()
rank = m5.rank_ic_with_hac(usable[["date", "rank_score", "er"]], maxlags=4)
metrics = {
    "status": "preliminary_descriptive_not_G1_G3_official",
    "run_date": args.run_date.isoformat(), "last_available_market_close": str(last_day),
    "signal_start": str(mature[0]), "signal_end": str(mature[-1]),
    "signal_days": len(mature), "signal_rows": len(joined),
    "usable_rows": len(usable), "missing_label_rows": int(len(joined) - len(usable)),
    "missing_counts": result.missing_counts,
    "crash_prevalence": float(usable["y_crash"].mean()),
    "model_auc": m5.roc_auc(usable["y_crash"], usable["crash_prob"]),
    "lift_at_10pct": m5.lift_at_10pct(usable["crash_flag"], usable["y_crash"]),
    "rank_ic": {"mean_ic": rank.mean_ic, "hac_t_statistic": rank.hac_t_statistic,
                "signal_days_used": rank.signal_days_used,
                "signal_days_undefined": rank.signal_days_undefined,
                "missing_pairs": rank.missing_pairs},
    "inputs_sha256": {name: sha256(path) for name, path in {
        "signals": SIGNALS, "prices": DATA / "prices.parquet",
        "status": DATA / "status.parquet", "universe": DATA / "universe.parquet",
        "index": DATA / "index.parquet", "delisted": DATA / "delisted.parquet",
        "delisted_reused": DATA / "delisted_reused.parquet",
        "prereg": ROOT / "configs" / "prereg.yaml",
    }.items()},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in metrics.items() if k != "inputs_sha256"}, ensure_ascii=False, indent=2), flush=True)
