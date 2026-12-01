r"""nw_cap forward 기록 확인 (B, 읽기만). design_B 5.4절 nw_cap forward, PR #108.

신호일 t의 공식 forward 기록(팀 저장소 태그 ft-YYYYMMDD, 마감 후 기록이면 ft-late-YYYYMMDD)을 세 가지로 본다.
  1. 기록: positions 형식(9.3절), 날짜, 현금 행, 합 1, 보유 수 ≤ 120, 주식 합 ≤ E, 신호를 만든 코드 커밋에
     t7nw(#108)가 있는지, 마감(다음 거래일 09:00 KST) 전 정식 기록인지, 커밋 메시지의 이탈 메모.
  2. 다시 계산: 같은 코드(weekly.m4_step·m8_step → t7nw)와 같은 입력(기록의 signals, 팀 저장소 정식 태그의 지난
     기록, 11/20·11/27 사후 기록, B PC의 정제 데이터·FRED·M9 경보)으로 메모리에서 다시 만들어 종목·비중·E를 맞댄다.
     E_RL 입력을 못 구하면 E_M8로 대체하지 않고 실패로 알린다 (이 확인에서만 RECORD_WITHOUT_RL = False).
  3. 규칙: 유니버스·급락 표시·쿨다운 종목 없음, 종목 10%·업종 30% 한도, 리밸런싱 주 E = min(E_RL, E_M8)·사이 주
     주식 합 ≤ E_M8, 120/180 버퍼(유지 rank ≤ 180, 새 종목 rank ≤ 120, 같은 비중), t 종가 실제 보유에서 이어졌는지.

실행 (저장소 루트, B PC):
  .\.venv\Scripts\python.exe -X utf8 explore\b09\forward_check.py --date 2026-12-04
  --no-download   FRED를 새로 받지 않고 data/raw/fred 캐시만 쓴다
  --record-only   1번만 본다 (정제 데이터가 아직 t까지 없을 때)
  --file PATH     태그 대신 positions 파일을 본다 (--signals PATH, 없으면 signals/{t}.parquet)
  --remote NAME   팀 저장소 원격 이름 (기본 upstream)

준비: A가 공유한 t까지의 정제 데이터(data/processed)와 팀 저장소 main(alerts/ 일간 경보)을 받아 둔다.
읽기만 한다: 태그는 refs/b-check/ 아래로만 받고 로컬 태그·브랜치를 만들지 않는다. 표 파일을 쓰지 않는다.
FRED는 t7nw.fred_inputs와 같다 (--no-download가 아니면 캐시를 새로 받은 값으로 바꾼다).
결과 요약: explore/b09/runs/forward_check/{t}.json. 실패가 하나라도 있으면 종료 코드 1.
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
import re
import subprocess
import sys
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.common import io  # noqa: E402
from src.events.alerts import AlertsNotCollected  # noqa: E402
from src.pipeline import forward_test  # noqa: E402
from src.pipeline.run_weekly import StepContext  # noqa: E402
from src.portfolio import t7c53, t7nw, weekly  # noqa: E402
from src.portfolio.risk_layer import CASH  # noqa: E402

CHECK_REFS = "refs/b-check"  # 팀 저장소 ft-* 태그를 받아 두는 곳 (로컬 태그를 만들지 않는다)
TOL = 1e-9
OUT = REPO / "explore" / "b09" / "runs" / "forward_check"
KST = "Asia/Seoul"
log = logging.getLogger("forward_check")


# ---------------------------------------------------------------------------
# 결과 모으기
# ---------------------------------------------------------------------------

@dataclass
class Report:
    rows: list[dict] = field(default_factory=list)

    def add(self, group: str, name: str, ok: bool | None, detail: str = "") -> None:
        """ok: True 통과, False 실패, None 확인(판정 없이 보일 것)."""
        result = "통과" if ok is True else ("실패" if ok is False else "확인")
        self._put(group, name, result, detail)

    def skip(self, group: str, name: str, why: str) -> None:
        self._put(group, name, "건너뜀", why)

    def _put(self, group: str, name: str, result: str, detail: str) -> None:
        self.rows.append({"group": group, "name": name, "result": result, "detail": detail})
        print(f"[{result}] {group} · {name}" + (f": {detail}" if detail else ""), flush=True)

    @property
    def failed(self) -> int:
        return sum(r["result"] == "실패" for r in self.rows)


# ---------------------------------------------------------------------------
# git (읽기만)
# ---------------------------------------------------------------------------

def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True)


def git_text(*args: str) -> str:
    r = _git(*args)
    if r.returncode != 0:
        raise RuntimeError(f"git {args[0]} 실패: {r.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return r.stdout.decode("utf-8", "replace").strip()


def has_commit(ref: str) -> bool:
    return _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode == 0


def blob(ref: str, path: str) -> bytes | None:
    r = _git("cat-file", "blob", f"{ref}:{path}")
    return r.stdout if r.returncode == 0 else None


def fetch(remote: str) -> None:
    """팀 저장소 브랜치(코드 커밋 확인용)와 ft-* 태그(refs/b-check/ 아래)를 받는다."""
    git_text("fetch", "-q", "--no-tags", remote)  # 태그 자동 받기로 로컬 ft-* 태그가 생기지 않게
    git_text("fetch", "-q", "--prune", "--no-tags", remote, f"+refs/tags/ft-*:{CHECK_REFS}/ft-*")


def table_at(ref: str, table: str, date: str) -> pd.DataFrame | None:
    b = blob(ref, f"{table}/{date}.parquet")
    if b is None:
        return None
    df = io._normalize_dates(table, pd.read_parquet(BytesIO(b)))
    io.validate(table, df)
    return df


def published(t: str, table: str) -> dict[str, pd.DataFrame]:
    """forward_test.past_tables와 같은 규칙(정식 태그 ft-YYYYMMDD만, t 앞, 파일이 있는 기록, 날짜순).
    D 함수는 origin(B PC에서는 fork)의 태그를 읽어서, 여기서는 팀 저장소 태그(refs/b-check/)를 읽는다."""
    io._check_date_arg(t)
    out: dict[str, pd.DataFrame] = {}
    tags = git_text("for-each-ref", "--format=%(refname:strip=2)", CHECK_REFS).splitlines()
    for tag in sorted(tags):
        m = re.fullmatch(r"ft-(\d{4})(\d{2})(\d{2})", tag)
        if not m:
            continue
        d = f"{m[1]}-{m[2]}-{m[3]}"
        if d >= t:
            continue
        df = table_at(f"{CHECK_REFS}/{tag}", table, d)
        if df is None:
            continue
        if not (df["date"] == pd.Timestamp(d)).all():
            raise ValueError(f"{tag}의 {table}/{d}.parquet에 다른 날짜의 행이 있다")
        out[d] = df
    return out


# ---------------------------------------------------------------------------
# 1. 기록
# ---------------------------------------------------------------------------

@dataclass
class Record:
    source: str
    positions: pd.DataFrame
    signals: pd.DataFrame | None
    commit: str | None = None
    committed_at: pd.Timestamp | None = None
    message: str = ""
    late: bool = False


def load_record(t: str, file: str | None = None, signals_file: str | None = None) -> Record:
    if file:
        pos = io._normalize_dates("positions", pd.read_parquet(file))
        sp = Path(signals_file) if signals_file else REPO / "signals" / f"{t}.parquet"
        sig = io._normalize_dates("signals", pd.read_parquet(sp)) if sp.exists() else None
        return Record(f"파일 {file}", pos, sig)
    stamp = t.replace("-", "")
    for tag, late in ((f"ft-{stamp}", False), (f"ft-late-{stamp}", True)):
        ref = f"{CHECK_REFS}/{tag}"
        if not has_commit(ref):
            continue
        pos = blob(ref, f"positions/{t}.parquet")
        if pos is None:
            raise SystemExit(f"{tag}에 positions/{t}.parquet이 없다 (positions 없이 기록한 날)")
        sig = blob(ref, f"signals/{t}.parquet")
        head = git_text("log", "-1", "--format=%H%n%cI%n%B", ref).split("\n", 2)
        return Record(tag, io._normalize_dates("positions", pd.read_parquet(BytesIO(pos))),
                      None if sig is None else io._normalize_dates("signals", pd.read_parquet(BytesIO(sig))),
                      head[0], pd.Timestamp(head[1]), head[2] if len(head) > 2 else "", late)
    raise SystemExit(f"팀 저장소에 {t} 기록 태그(ft-{stamp}·ft-late-{stamp})가 아직 없다. D 기록이 올라온 뒤 다시 실행한다")


def check_record(t: str, rec: Record, rep: Report, remote: str = "upstream") -> None:
    g = "기록"
    pos = rec.positions
    try:
        io.validate("positions", pos)
        rep.add(g, "형식 (9.3절 positions)", True)
    except Exception as exc:  # noqa: BLE001 — 형식 오류를 결과로 남기고 다음 검사를 한다
        rep.add(g, "형식 (9.3절 positions)", False, f"{type(exc).__name__}: {exc}")
    dates = sorted({str(d.date()) for d in pd.to_datetime(pos["date"])})
    rep.add(g, "날짜", dates == [t], ", ".join(dates))
    cash = pos[pos["ticker"] == CASH]
    stocks = pos[pos["ticker"] != CASH]
    rep.add(g, "현금 행 1개", len(cash) == 1, f"{len(cash)}행")
    total = float(pos["target_weight"].sum())
    rep.add(g, "비중 합 = 1", abs(total - 1.0) <= TOL, f"{total:.12f}")
    rep.add(g, "비중 ≥ 0", bool((pos["target_weight"] >= -TOL).all()))
    rep.add(g, "constructor = buffer", set(pos["constructor"]) == {t7nw.CONSTRUCTOR}, ", ".join(map(str, set(pos["constructor"]))))
    one = pos["exposure"].nunique() == 1 and pos["regime_mc"].nunique() == 1
    ex = ", ".join(f"{float(x):.4f}" for x in sorted(pos["exposure"].unique())[:3])
    rg = ", ".join(str(int(x)) for x in sorted(pos["regime_mc"].unique()))
    rep.add(g, "exposure·regime_mc가 한 값", one, f"exposure {ex}, regime_mc {rg}")
    n, s, e = len(stocks), float(stocks["target_weight"].sum()), float(pos["exposure"].iloc[0])
    rep.add(g, f"보유 수 ≤ {t7nw.N}", n <= t7nw.N, f"{n}종목")
    rep.add(g, "주식 합 ≤ E", s <= e + TOL, f"주식 {s:.4%}, E {e:.4%}, 현금 {float(cash['target_weight'].sum()):.4%}")
    if rec.commit is None:
        rep.skip(g, "커밋 정보", "태그가 아니라 파일을 봤다")
        return
    m = re.search(r"신호를 만든 코드 커밋: ([0-9a-f]{7,40})", rec.message)
    if m is None:
        rep.add(g, "코드 커밋 표시", False, "커밋 메시지에 '신호를 만든 코드 커밋'이 없다")
    elif not has_commit(m[1]):
        rep.add(g, "코드 커밋에 t7nw (#108)", None, f"{m[1][:12]}을 로컬에서 찾지 못했다 (git fetch {remote} 뒤 다시)")
    else:
        has = _git("cat-file", "-e", f"{m[1]}:src/portfolio/t7nw.py").returncode == 0
        rep.add(g, "코드 커밋에 t7nw (#108)", has, m[1][:12] + ("" if has else " — nw_cap 전 코드로 돌렸다"))
    deadline = forward_test.commit_deadline(t)
    at = rec.committed_at.tz_convert(KST)
    when = f"{rec.source}, 커밋 {at:%m/%d %H:%M} KST, 마감 {deadline:%m/%d %H:%M} KST"
    if rec.late:
        rep.add(g, "마감 전 정식 기록", None, when + " — 마감 후 기록 (PM 승인·deviation log 확인)")
    else:
        rep.add(g, "마감 전 정식 기록", at <= deadline, when)
    if "기록 시 이탈 사항" in rec.message:
        memo = [x.strip() for x in rec.message.splitlines() if x.strip().startswith("- ")]
        rep.add(g, "이탈 메모", None, "; ".join(memo) or "있음")
    else:
        rep.add(g, "이탈 메모 없음", True)


# ---------------------------------------------------------------------------
# 2. 다시 계산 (같은 코드, 같은 입력, 쓰기 없음)
# ---------------------------------------------------------------------------

@dataclass
class _Ctx(StepContext):
    """t의 signals는 기록에서 읽고, 표 쓰기는 메모리에만 한다."""

    signals_t: pd.DataFrame | None = None
    written: dict = field(default_factory=dict)

    def read_table(self, name: str, **kwargs):
        if name == "signals" and kwargs.get("date") == self.date:
            return self.signals_t.copy()
        return io.read_table(name, **kwargs)

    def write_table(self, name: str, df: pd.DataFrame, **kwargs):
        key = kwargs.get("date") or kwargs.get("run_id")
        self.written[(name, key)] = df
        return Path(f"(메모리) {name}/{key}")


def recompute(t: str, signals: pd.DataFrame, download: bool = True, use_m9: bool = True) -> dict[str, Any]:
    saved = (weekly.RECORDED_POSITIONS_ENTRY, t7c53.PAST_SIGNALS_ENTRY, weekly.M9_COOLDOWN_ENTRY,
             weekly.M9_ENGINE_ENTRY, t7nw.RECORD_WITHOUT_RL, t7nw.rl_exposures)
    try:
        weekly.RECORDED_POSITIONS_ENTRY = lambda tt: published(tt, "positions")
        t7c53.PAST_SIGNALS_ENTRY = lambda tt, table: published(tt, table)
        if not use_m9:
            weekly.M9_COOLDOWN_ENTRY = weekly.M9_ENGINE_ENTRY = None
        t7nw.RECORD_WITHOUT_RL = False  # E_RL을 못 구하면 대체하지 않고 실패로 알린다
        if not download:
            t7nw.rl_exposures = functools.partial(saved[5], fred=lambda: t7nw.fred_inputs(t7nw.FRED_DIR, download=False))
        ctx = _Ctx(date=t, log=log, signals_t=signals)
        weekly.m4_step(ctx)
        weekly.m8_step(ctx)
    finally:
        (weekly.RECORDED_POSITIONS_ENTRY, t7c53.PAST_SIGNALS_ENTRY, weekly.M9_COOLDOWN_ENTRY,
         weekly.M9_ENGINE_ENTRY, t7nw.RECORD_WITHOUT_RL, t7nw.rl_exposures) = saved
    plan = ctx.memory.get(t7nw.PLAN_KEY)
    if plan is None:
        raise RuntimeError(f"{t}은 nw_cap 신호일이 아니다 (START {t7nw.START.date()} 전이거나 스텁)")
    return {"positions": ctx.written[("positions", t)], "plan": plan, "use_m9": use_m9,
            "deviations": list(ctx.memory.get(weekly.DEVIATIONS_KEY, []))}


def compare(rec_pos: pd.DataFrame, new_pos: pd.DataFrame, rep: Report) -> None:
    g = "다시 계산"
    a = rec_pos.set_index("ticker")["target_weight"].astype(float)
    b = new_pos.set_index("ticker")["target_weight"].astype(float)
    only_a, only_b = sorted(set(a.index) - set(b.index)), sorted(set(b.index) - set(a.index))
    same = not only_a and not only_b
    rep.add(g, "종목이 같다", same,
            f"{len(a) - 1}종목 + 현금" if same else f"기록에만 {len(only_a)}개 {only_a[:6]}, 다시 계산에만 {len(only_b)}개 {only_b[:6]}")
    common = a.index.intersection(b.index)
    diff = (a[common] - b[common]).abs()
    worst = diff.sort_values(ascending=False).head(3)
    rep.add(g, "비중이 같다", float(diff.max()) <= TOL if len(diff) else True,
            f"최대 차이 {float(diff.max()) if len(diff) else 0.0:.2e}" + ("" if float(diff.max()) <= TOL else
                                                                         f" ({', '.join(f'{k} {v:.2e}' for k, v in worst.items())})"))
    ea, eb = float(rec_pos["exposure"].iloc[0]), float(new_pos["exposure"].iloc[0])
    rep.add(g, "E가 같다", abs(ea - eb) <= 1e-12, f"기록 {ea:.4f}, 다시 계산 {eb:.4f}")
    ra, rb = int(rec_pos["regime_mc"].iloc[0]), int(new_pos["regime_mc"].iloc[0])
    rep.add(g, "regime_mc가 같다", ra == rb, f"기록 {ra}, 다시 계산 {rb}")


# ---------------------------------------------------------------------------
# 3. 규칙
# ---------------------------------------------------------------------------

def check_rules(t: str, rec: Record, out: dict[str, Any], rep: Report) -> dict[str, Any]:
    g = "규칙"
    _, buffer0, risk = weekly._load_params()
    plan, inputs, use_m9 = out["plan"], out["plan"].inputs, out["use_m9"]
    pos = rec.positions
    stocks = pos[pos["ticker"] != CASH].set_index("ticker")["target_weight"].astype(float)
    names = set(map(str, stocks.index))
    raw = rec.signals
    crash = set(raw.loc[raw["crash_flag"] == 1, "ticker"].astype(str))
    universe, cooldown = set(map(str, inputs.universe)), set(map(str, inputs.cooldown))
    rank = dict(zip(inputs.signals["ticker"].astype(str), inputs.signals["rank"].astype(int)))  # 4주 평균 순위
    held = set(map(str, plan.held))
    exit_rank = t7nw.N + t7nw.BAND

    rep.add(g, "유니버스 안", names <= universe, f"밖 {sorted(names - universe)[:5]}" if names - universe else f"U_t {len(universe)}종목")
    rep.add(g, "급락 표시 종목 없음", not (names & crash), f"표시 {len(crash)}종목" + (f", 보유 {sorted(names & crash)[:5]}" if names & crash else ""))
    if use_m9:
        rep.add(g, "M9 쿨다운 종목 없음", not (names & cooldown), f"쿨다운 {len(cooldown)}종목" + (f", 보유 {sorted(names & cooldown)[:5]}" if names & cooldown else ""))
    else:
        rep.skip(g, "M9 쿨다운 종목 없음", "M9 경보 없이 다시 계산했다")
    if len(stocks):
        rep.add(g, f"종목 한도 {risk.stock_cap:.0%}", float(stocks.max()) <= risk.stock_cap + TOL, f"최대 {float(stocks.max()):.4%}")
        sec = pd.Series({k: inputs.sectors.get(k, risk.unknown_sector_label) for k in stocks.index})
        by = stocks.groupby(sec).sum()
        rep.add(g, f"업종 한도 {risk.sector_cap:.0%}", float(by.max()) <= risk.sector_cap + TOL, f"최대 {by.idxmax()} {float(by.max()):.4%}")
    e, s = float(pos["exposure"].iloc[0]), float(stocks.sum())
    k = len(weekly.signal_dates_between(inputs.bm_close.index, t7nw.START, t))
    e_m8 = t7nw.m8_exposure(inputs.bm_close, t, risk)
    rep.add(g, "E_M8 = 4단계 값", abs(e_m8 - plan.e_m8) <= 1e-12, f"{e_m8:.4f}")
    week = f"{t7nw.START.date()}부터 {k}번째 신호일 (0부터)"
    if plan.rebalance:
        want = min(plan.e_rl, plan.e_m8)
        rep.add(g, f"리밸런싱 주 ({week}): E = min(E_RL, E_M8)", abs(e - want) <= 1e-12,
                f"E_RL {plan.e_rl:.4f}, E_M8 {plan.e_m8:.4f} → {want:.4f}, 기록 {e:.4f}")
        kept, added = names & held, names - held
        bad_keep = sorted(x for x in kept if rank.get(x, 10**9) > exit_rank)
        bad_add = sorted(x for x in added if rank.get(x, 10**9) > t7nw.N)
        rep.add(g, f"유지 종목 rank ≤ {exit_rank}", not bad_keep, f"{len(kept)}종목" + (f", 넘은 종목 {bad_keep[:5]}" if bad_keep else ""))
        rep.add(g, f"새 종목 rank ≤ {t7nw.N}", not bad_add, f"{len(added)}종목" + (f", 넘은 종목 {bad_add[:5]}" if bad_add else ""))
        allowed = {x for x, f in zip(raw["ticker"].astype(str), raw["crash_flag"]) if f == 0} - cooldown
        waiting = sorted((r, x) for x, r in rank.items() if r <= t7nw.N and x not in held and x in allowed and x not in names)
        if len(names) < t7nw.N:
            rep.add(g, "빈자리에 들어올 종목이 남지 않음", not waiting, f"{len(names)}종목" + (f", 남은 후보 {[x for _, x in waiting[:5]]}" if waiting else ""))
        else:
            worst_added = max((rank.get(x, 10**9) for x in added), default=0)
            rep.add(g, "새 종목이 순위대로 찼다", not waiting or waiting[0][0] > worst_added,
                    f"새 종목 최저 순위 {worst_added}" + (f", 빠진 더 높은 순위 {waiting[0]}" if waiting and waiting[0][0] <= worst_added else ""))
        if len(stocks):  # 한도는 E를 곱하기 전(주식 합 1) 비중에 건다 (risk_layer_weights Step 2·3 → Step 6)
            capped = set(by[by / e >= risk.sector_cap - 1e-12].index) if e > 0 else set()
            free = stocks[[sec[x] not in capped for x in stocks.index]]
            spread = float(free.max() - free.min()) if len(free) else 0.0
            rep.add(g, "같은 비중 (한도에 걸린 업종 빼고)", spread <= 1e-12, f"{float(free.min()):.4%} ~ {float(free.max()):.4%}" if len(free) else "-")
    else:
        rep.add(g, f"사이 주 ({week}): 주식 합 ≤ E_M8", s <= plan.e_m8 + TOL, f"주식 {s:.4%}, E_M8 {plan.e_m8:.4%}, 기록 E {e:.4f}")
        rep.add(g, "사이 주: 새로 산 종목 없음", names <= held, f"새 종목 {sorted(names - held)[:5]}" if names - held else "")
    reasons: dict[str, int] = {}
    for x in sorted(held - names):
        r = ("유니버스 밖" if x not in universe else "급락 표시" if x in crash else "쿨다운" if x in cooldown
             else f"rank > {exit_rank}" if plan.rebalance and rank.get(x, 10**9) > exit_rank else "설명 안 됨")
        reasons[r] = reasons.get(r, 0) + 1
    rep.add(g, "t 종가 보유에서 이어짐", "설명 안 됨" not in reasons,
            f"보유 {len(held)} → 유지 {len(names & held)}, 정리 {len(held - names)} {reasons}, 새로 {len(names - held)}")
    cfg, _, _ = weekly._load_params()
    start = t7c53.first_date(cfg)
    used = [d for d, df in published(t, "signals").items()
            if start <= pd.Timestamp(d) < pd.Timestamp(t) and not (df["model_version"] == "baseline").any()]
    rep.add(g, "4주 평균에 쓴 신호일", None, ", ".join([*used, t]) + f" ({len(used) + 1}개, 정식 태그 + t)")
    if out["deviations"]:
        rep.add(g, "다시 계산의 이탈", None, "; ".join(out["deviations"]))
    return {"rebalance": plan.rebalance, "week_index": k, "e_rl": plan.e_rl, "e_m8": plan.e_m8, "exposure": e,
            "stocks": len(names), "stock_weight": s, "held_at_close": len(held), "kept": len(names & held),
            "dropped": reasons, "added": len(names - held), "smoothing_dates": [*used, t]}


# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="nw_cap forward 기록 확인 (읽기만)")
    ap.add_argument("--date", required=True, help="신호일 YYYY-MM-DD")
    ap.add_argument("--remote", default="upstream", help="팀 저장소 원격 (기본 upstream)")
    ap.add_argument("--file", help="태그 대신 볼 positions 파일")
    ap.add_argument("--signals", help="--file과 함께 쓸 signals 파일 (기본 signals/{t}.parquet)")
    ap.add_argument("--no-download", action="store_true", help="FRED를 새로 받지 않는다")
    ap.add_argument("--record-only", action="store_true", help="기록 검사만 한다")
    a = ap.parse_args(argv)
    t = a.date
    io._check_date_arg(t)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not a.file:
        fetch(a.remote)
    rec = load_record(t, a.file, a.signals)
    print(f"== {t} 기록: {rec.source}" + (f" ({rec.commit[:12]})" if rec.commit else ""), flush=True)
    rep = Report()
    check_record(t, rec, rep, a.remote)
    summary: dict[str, Any] = {"date": t, "record": rec.source, "commit": rec.commit,
                               "committed_at": None if rec.committed_at is None else str(rec.committed_at)}
    if a.record_only:
        rep.skip("다시 계산", "전체", "--record-only")
    elif rec.signals is None:
        rep.skip("다시 계산", "전체", "기록에 signals가 없다")
    else:
        last = pd.to_datetime(io.read_table("index")["date"]).max()
        if last < pd.Timestamp(t):
            rep.skip("다시 계산", "전체", f"로컬 정제 데이터가 {last.date()}까지다. A의 {t}판을 받은 뒤 다시 실행한다")
        else:
            out = None
            try:
                try:
                    out = recompute(t, rec.signals, download=not a.no_download)
                except AlertsNotCollected as exc:
                    print(f"[주의] M9 일간 경보 파일이 없어 M9 없이 다시 계산한다 ({exc}). "
                          f"팀 main의 alerts/를 받으면(git pull {a.remote} main) M9까지 맞댄다", flush=True)
                    out = recompute(t, rec.signals, download=not a.no_download, use_m9=False)
            except t7nw.RlInputUnavailable as exc:
                rep.add("다시 계산", "E_RL 입력", False, f"{type(exc).__name__}: {exc} (B PC의 FRED·정책·고정 파일)")
            except Exception as exc:  # noqa: BLE001 — 다시 계산 실패를 결과로 남긴다
                rep.add("다시 계산", "실행", False, f"{type(exc).__name__}: {exc}")
            if out is not None:
                compare(rec.positions, out["positions"], rep)
                summary["rules"] = check_rules(t, rec, out, rep)
                summary["use_m9"] = out["use_m9"]
    summary["checks"] = rep.rows
    summary["failed"] = rep.failed
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{t}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    counts = pd.Series([r["result"] for r in rep.rows]).value_counts().to_dict()
    print(f"== 결과: {counts} → {'실패 있음' if rep.failed else '실패 없음'} (요약 {path.relative_to(REPO).as_posix()})", flush=True)
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
