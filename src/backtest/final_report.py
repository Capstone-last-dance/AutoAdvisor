"""Assemble the reviewed C evidence for the D-09 performance page.

G0-G7 are preregistered 2016-2025 results. The 2016-2026 NAV is a separate
exploratory presentation model comparison. The weekly-cadence G6 replacement
is a separate, explicitly labelled experiment, not the original G6 cadence.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from src.backtest.g4_kospi_report import ROOT, calculate as calculate_g4


SOURCES = {
    "g0": ROOT / "reports/20261118_B_buffer_wf/metrics.json",
    "g1g3": ROOT / "reports/20261123_C_g1g3_v7_final/metrics.json",
    "g2": ROOT / "reports/20261123_C_g2_v7_final/metrics.json",
    "g5g7": ROOT / "reports/20261118_C_g7_v7_check/metrics.json",
    "c10_metrics": ROOT / "reports/20261123_C_c10_v7_final/metrics.json",
    "c10_periods": ROOT / "reports/20261123_C_c10_v7_final/periods.csv",
    "c12_metrics": ROOT / "reports/20261201_C_c12_dec39_v2/metrics.json",
    "c12_nav": ROOT / "reports/20261201_C_c12_dec39_v2/daily_nav_chained.csv",
    "g6_weekly": ROOT / "reports/20261207_C_g6_weekly/metrics.json",
    "prereg": ROOT / "configs/prereg.yaml",
}


def _read(name: str) -> dict:
    return json.loads(SOURCES[name].read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g0, g1g3, g2 = _read("g0"), _read("g1g3"), _read("g2")
    g5g7, c12, g4 = _read("g5g7"), _read("c12_metrics"), calculate_g4()
    c10 = _read("c10_metrics")
    g6 = _read("g6_weekly")
    if not g6["classification"].startswith("weekly-cadence replacement experiment"):
        raise ValueError("G6 replacement experiment must be explicitly labelled")
    if set(g6["results"]) != {f"h{h}_{mode}" for h in (1, 5, 20) for mode in ("gross", "net")}:
        raise ValueError("G6 cost-before/after results are incomplete")
    violations = g0["g0"]["violations"]
    if len(violations) != 8 or not g0["criteria"]["g0_violations_zero"]:
        raise ValueError("G0 scope or judgment differs from the final B-07 handoff")
    if not all(v == 0 for v in violations.values()):
        raise ValueError("G0 has violations")
    if any((g1g3["G1"]["passed"], g1g3["G3"]["passed"], g2["G2"]["passed"],
            g5g7["g5_check"]["passed"], g5g7["g7"]["passed"],
            c10["g4_passed"], g4["passed"])):
        raise ValueError("A gate changed; update the report after reviewing its source")
    g4_official = c10["overall"]["buffer_full"]
    if g4_official["cagr"] != g4["buffer_cagr"]:
        raise ValueError("G4 portfolio CAGR differs between official and auxiliary benchmarks")

    rows = [
        ("G0", "목표 비중 위반", "0건 (8판·520주)", "0건", "달성", "M8 off 판은 R-06 예외; B-07 positions"),
        ("G1", "AUC 기준선 대비 개선", f"{g1g3['G1']['auc_gain'] * 100:+.3f}%p", "≥ +3%p", "미달", "lift 2.677은 ≥2.0 충족"),
        ("G2", "개인 행동 프록시 MDD 감소", f"{g2['G2']['mdd_reduction_relative'] * 100:.2f}%", "≥ 20%", "미달", f"HAC t={g2['G2']['hac_t']:.3f}; 기준 ≤−3"),
        ("G3", "순위 IC 기준선 대비 개선", f"{g1g3['G3']['ic_gain']:+.4f}", "≥ +0.01", "미달", "평균 IC 0.0684는 ≥0.03 충족"),
        ("G4", "코스피 200 대비 연 초과수익", f"{g4_official['annual_excess'] * 100:+.2f}%p", "≥ +3%p", "미달",
         f"IR {g4_official['ir']:.3f}; 코스피 종합 보조 비교 {g4['annual_excess'] * 100:+.2f}%p (IR {g4['ir']:.3f}); MDD·2배 비용도 미달"),
        ("G5", "RL − 버퍼 IR", f"{g5g7['g5_check']['ir_gain']:+.3f}", "≥ +0.10", "미달", f"대체 기준 회전율 비 {g5g7['g5_check']['turnover_ratio']:.3f} > 0.7"),
        ("G6", "h=1·5·20 주간 예측 기간 비교",
         "; ".join(f"h{h} {g6['results'][f'h{h}_net']['annual_excess'] * 100:+.2f}%p" for h in (1, 5, 20)),
         "보고 전용", "변경 실험", "세 기간 모두 주간 리밸런싱; 원 명세의 일별·5일·20일 간격 G6과 구분"),
        ("G7", "M8·M9 적용 MDD 상대 감소", f"{g5g7['g7']['mdd_reduction_relative'] * 100:+.2f}%", "≥ 25%", "미달", "CAGR 양보 3.29%p > 허용 2%p"),
    ]
    kpi = pd.DataFrame(rows, columns=["gate", "kpi", "value", "threshold", "verdict", "note"])
    daily = pd.read_csv(SOURCES["c12_nav"], parse_dates=["date"])
    if len(daily) != 2668 or daily["date"].duplicated().any() or not daily["date"].is_monotonic_increasing:
        raise ValueError("C-12 chained NAV calendar changed")
    names = {
        "nw_cap": "nw_cap (발표 모델·탐색)",
        "ew_kospi": "동일가중 코스피",
        "kospi": "코스피 종합",
        "kospi_cash_mix": "코스피 종합+현금 (같은 비중)",
    }
    if set(daily.columns) != {"date", *names}:
        raise ValueError("C-12 daily NAV series changed")
    nav = daily.melt(id_vars="date", value_vars=list(names), var_name="series", value_name="nav")
    nav["series"] = nav["series"].map(names)
    nav["date"] = nav["date"].dt.strftime("%Y-%m-%d")
    if nav["nav"].isna().any() or (nav["nav"] <= 0).any():
        raise ValueError("C-12 NAV has invalid values")
    source_periods = pd.read_csv(SOURCES["c10_periods"])
    periods = source_periods.loc[source_periods["portfolio"] == "buffer_full",
                                 ["period", "first_day", "last_day"]].rename(
                                     columns={"first_day": "start", "last_day": "end"}).copy()
    if periods["period"].tolist() != [f"P{i}" for i in range(1, 8)]:
        raise ValueError("P1-P7 preregistered periods are missing")
    periods["description"] = "2016~2025 사전등록 분석 구간; 버퍼 기준"
    record = {
        "classification": "C official gate evidence (2016-2025) and separate exploratory presentation NAV (2016-2026)",
        "project_success": False,
        "project_success_basis": "configs/prereg.yaml project_success=[G0,G1,G2]; G1 and G2 failed",
        "g6_status": "weekly_replacement_reported_original_cadence_unchecked",
        "g6_weekly_detail": g6,
        "kpi": kpi.to_dict(orient="records"),
        "g4_detail": {"official_kospi200": c10, "auxiliary_kospi_composite": g4},
        "presentation_performance": c12["metrics"]["strategies"],
        "inputs_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): _sha256(path)
                          for path in SOURCES.values()},
        "source_git_commits": {
            "c10": (ROOT / "reports/20261123_C_c10_v7_final/git_commit.txt").read_text(encoding="utf-8").strip(),
            "g1g3": (ROOT / "reports/20261123_C_g1g3_v7_final/git_commit.txt").read_text(encoding="utf-8").strip(),
            "g2": (ROOT / "reports/20261123_C_g2_v7_final/git_commit.txt").read_text(encoding="utf-8").strip(),
            "g7": (ROOT / "reports/20261118_C_g7_v7_check/git_commit.txt").read_text(encoding="utf-8").strip(),
            "c12": c12["git_commit"],
        },
    }
    return record, kpi, nav, periods


def write(out: Path) -> None:
    if out.exists() and any(p.name not in {".gitkeep", "README.md"} for p in out.iterdir()):
        raise FileExistsError(f"Will not overwrite final reports: {out}")
    record, kpi, nav, periods = assemble()
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    kpi.to_csv(out / "kpi.csv", index=False)
    nav.to_csv(out / "nav.csv", index=False)
    periods.to_csv(out / "periods.csv", index=False)
    shutil.copyfile(SOURCES["prereg"], out / "config.yaml")
    (out / "git_commit.txt").write_text(
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    write(ROOT / "reports/final")
