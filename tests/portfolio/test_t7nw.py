"""B forward 모델 nw_cap (src/portfolio/t7nw.py): 공식 4·5단계가 백테스트 규칙과 같은지, E_RL 입력을 잇는 방식.

PPO·FRED·고정 파일은 쓰지 않는다 (E_RL은 대역, 정책은 가짜, FRED는 가짜 fetch).
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.pipeline.run_weekly import StepContext
from src.portfolio import t7c53, t7nw, t7rl, weekly
from src.portfolio.engine_adapter import build_engine, engine_inputs
from src.portfolio.params import BufferRuleParams
from src.portfolio.rl_data import build_snapshots
from tests.portfolio.fakes import market_tables
from tests.portfolio.test_t7rl import _Fixed
from tests.portfolio.test_weekly import PeriodAsForward

N_FORWARD = 8
SMALL_N, SMALL_BAND = 20, 15  # 합성 시장은 80종목이라 보유 수를 줄여 버퍼 규칙이 실제로 고르게 한다
E_RL = (0.9, 0.95, 0.35, 0.25)  # 리밸런싱 주마다 쓰는 대역 E_RL (E_M8보다 크기도 작기도 하게)
VOL_TARGET = 0.08  # 합성 시장 E_M8이 0.54~0.67로 움직이게 한다 (0.15면 모두 1이라 상한이 걸리지 않는다)


@dataclass
class RunCtx(StepContext):
    """io 대신 메모리 표를 읽고 쓴다."""

    tables: dict = field(default_factory=dict)
    written: dict = field(default_factory=dict)  # (name, date 또는 run_id) → df

    def read_table(self, name, **kwargs):
        df = self.tables[name]
        if name == "signals":
            return df.loc[pd.to_datetime(df["date"]) == pd.Timestamp(kwargs["date"])].reset_index(drop=True)
        return df

    def write_table(self, name, df, **kwargs):
        key = kwargs.get("date") or kwargs.get("run_id")
        self.written[(name, key)] = df
        return f"{name}/{key}.parquet"


@pytest.fixture(scope="module")
def setup(cfg, risk_params, market):
    risk_params = replace(risk_params, vol_target_annual=VOL_TARGET)
    tables, kept = market_tables(market, halt_share=0.1)
    dates = kept.signal_dates[-N_FORWARD - 1:-1]
    fcfg = copy.deepcopy(cfg)
    fcfg["splits"]["forward_test"]["positions_from"] = dates[0]
    fcfg["splits"]["forward_test"]["ml_signals_from"] = dates[0]
    sig = kept.signals.copy()
    sig["date"] = pd.to_datetime(sig["date"])
    sig["model_version"] = np.where(sig["date"] < pd.Timestamp(dates[0]), "baseline", "final_test")
    cooldown = lambda d: kept.cooldown.get(d, frozenset())  # noqa: E731
    base = BufferRuleParams.from_prereg(fcfg)
    buf = replace(base, enter_rank_max=SMALL_N, exit_rank_greater_than=SMALL_N + SMALL_BAND, max_holdings=SMALL_N)
    fwd = sig[sig["date"].isin(pd.to_datetime(dates))].reset_index(drop=True)
    snaps = build_snapshots(dates, t7rl.smooth_signals(fwd), kept.features, kept.universe, kept.sector, kept.bm_close,
                            cooldown, risk_params)
    einputs = engine_inputs(tables["prices"], tables["status"], tables["index"], tables["delisted"])
    e_rl = {d: E_RL[(k // 2) % len(E_RL)] for k, d in enumerate(dates) if k % 2 == 0}
    e_m8 = [float(s.exposure) for s in snaps]
    exposures = t7nw.cadence_exposures([e_rl[dates[k - k % 2]] for k in range(len(dates))], e_m8)
    ref = t7nw.build_positions_capped(snaps, build_engine(einputs, fcfg), buf, risk_params, exposures, e_m8)
    by_date = {d: g.reset_index(drop=True) for d, g in ref.groupby(ref["date"].dt.strftime("%Y-%m-%d"))}
    all_tables = {
        **tables,
        "delisted_reused": pd.DataFrame(columns=["ticker", "delist_date", "last_price"]).astype({"last_price": "float64"}),
        "signals": sig, "universe": kept.universe, "sector": kept.sector,
    }
    by_sig = {d.strftime("%Y-%m-%d"): g.reset_index(drop=True) for d, g in sig.groupby("date")}
    return SimpleNamespace(cfg=fcfg, risk=risk_params, dates=dates, cooldown=cooldown, tables=all_tables, ref=by_date,
                           signals=by_sig, snaps=snaps, einputs=einputs, e_rl=e_rl, e_m8=e_m8, exposures=exposures,
                           buf=buf, earlier=kept.signal_dates[-N_FORWARD - 2])


@pytest.fixture
def wired(setup, monkeypatch):
    """PM·D 함수와 E_RL 대역을 연결한 상태 (START = 첫 forward 신호일)."""
    monkeypatch.setattr(t7nw, "START", pd.Timestamp(setup.dates[0]))
    monkeypatch.setattr(t7nw, "N", SMALL_N)
    monkeypatch.setattr(t7nw, "BAND", SMALL_BAND)
    monkeypatch.setattr(weekly, "_load_params", lambda: (setup.cfg, BufferRuleParams.from_prereg(setup.cfg), setup.risk))
    monkeypatch.setattr(weekly, "M9_COOLDOWN_ENTRY", setup.cooldown)
    monkeypatch.setattr(weekly, "M9_ENGINE_ENTRY", lambda first, last: ({}, {}))
    real_build = weekly.build_engine

    def build(inputs, cfg, **kw):
        engine = real_build(inputs, cfg, **kw)
        return engine if hasattr(engine, "run_to_signal_close") else PeriodAsForward(engine)

    monkeypatch.setattr(weekly, "build_engine", build)
    monkeypatch.setattr(t7c53, "PAST_SIGNALS_ENTRY", lambda t, table: {d: s for d, s in setup.signals.items() if d < t})
    calls = []

    def fake_rl(cfg, risk, buffer0, t, reb_dates, basket, einputs, maps, **kw):
        calls.append((t, list(reb_dates), sorted(basket)))
        return {d: setup.e_rl[d] for d in reb_dates}, {"book_weight": {}, "us_lag_days": {}, "basket_px_last": t,
                                                       "forward_basket_first_fill": None}

    monkeypatch.setattr(t7nw, "rl_exposures", fake_rl)
    setup.rl_calls = calls
    return setup


def _run(setup, date, recorded, monkeypatch, tables=None):
    monkeypatch.setattr(weekly, "RECORDED_POSITIONS_ENTRY", lambda t: dict(recorded))
    ctx = RunCtx(date=date, tables=tables or setup.tables, log=logging.getLogger("test_t7nw"))
    weekly.m4_step(ctx)
    weekly.m8_step(ctx)
    return ctx


def test_forward_matches_the_backtest_rule(wired, monkeypatch):
    """매주 공식 4·5단계가 내는 positions = 같은 신호일의 백테스트 nw_cap 규칙 positions (보유 N, 격주,
    리밸런싱 주 E = min(E_RL, E_M8), 사이 주 상한 E_M8). 지난 보유는 그 전 주까지의 공식 기록을 엔진으로 재생한다."""
    s = wired
    for k, t in enumerate(s.dates):
        ctx = _run(s, t, {d: s.ref[d] for d in s.dates[:k]}, monkeypatch)
        got = ctx.written[("positions", t)].sort_values("ticker").reset_index(drop=True)
        want = s.ref[t].sort_values("ticker").reset_index(drop=True)
        assert got["ticker"].tolist() == want["ticker"].tolist(), t
        np.testing.assert_allclose(got["target_weight"], want["target_weight"], rtol=0, atol=1e-12)
        assert got["exposure"].iloc[0] == pytest.approx(want["exposure"].iloc[0], abs=1e-12)
        assert (got["constructor"] == "buffer").all() and got["regime_mc"].iloc[0] == want["regime_mc"].iloc[0]
        assert got["target_weight"].sum() == pytest.approx(1.0, abs=1e-9)
        plan = ctx.memory[t7nw.PLAN_KEY]
        assert plan.rebalance == (k % 2 == 0)
    # 리밸런싱 주에만 E_RL을 구한다. 사이 주 E는 직전 리밸런싱 주 기록에서 읽는다
    reb = s.dates[0::2]
    assert [c[0] for c in s.rl_calls] == reb
    assert s.rl_calls[-1] == (reb[-1], reb, s.dates[:s.dates.index(reb[-1])])  # 지난 forward 주는 바구니 입력으로 간다
    # 규칙이 실제로 갈리는지: E_RL이 묶은 주와 E_M8이 묶은 주가 모두 있다 (사이 주 상한은 아래 단위 테스트)
    idx = range(0, len(s.dates), 2)
    assert any(s.e_rl[s.dates[i]] < s.e_m8[i] for i in idx) and any(s.e_rl[s.dates[i]] > s.e_m8[i] for i in idx)


def test_hold_week_cap_scales_stocks_to_e_m8(setup):
    """사이 주: 실제 보유 합이 상한(E_M8)을 넘으면 상한으로 줄이고 exposure는 작은 쪽. 넘지 않으면 그대로."""
    s = setup
    t = s.dates[1]
    sig = t7rl.smooth_signals(pd.concat([s.signals[d] for d in s.dates[:2]], ignore_index=True))
    inputs = weekly.forward_inputs(t, sig.loc[sig["date"] == pd.Timestamp(t)].reset_index(drop=True),
                                   s.tables["universe"], s.tables["sector"], s.tables["index"], frozenset())
    ok = inputs.signals.loc[inputs.signals["crash_flag"] == 0, "ticker"].tolist()
    sectors = pd.Series({tk: inputs.sectors.get(tk) for tk in ok})
    held = {tk: 0.04 for tk in sectors.groupby(sectors).head(7).index[:20]}  # 업종마다 7종목(28%)까지, 20종목 × 4% = 80%
    assert sum(held.values()) == pytest.approx(0.8)
    pos = t7nw.nw_positions(inputs, held, False, 0.7, 0.6, s.buf, s.risk)
    stocks = pos.loc[pos["ticker"] != "CASH", "target_weight"]
    assert stocks.sum() == pytest.approx(0.6, abs=1e-12) and pos["exposure"].iloc[0] == pytest.approx(0.6)
    np.testing.assert_allclose(stocks.to_numpy(), 0.04 * 0.6 / 0.8, rtol=0, atol=1e-12)
    pos = t7nw.nw_positions(inputs, held, False, 0.7, 0.9, s.buf, s.risk)
    stocks = pos.loc[pos["ticker"] != "CASH", "target_weight"]
    assert stocks.sum() == pytest.approx(0.8, abs=1e-12) and pos["exposure"].iloc[0] == pytest.approx(0.7)


def test_hold_week_without_record_recomputes_e(wired, monkeypatch):
    """직전 리밸런싱 주 기록이 없으면 그 주 E를 다시 구한다 (min(E_RL, E_M8))."""
    s = wired
    t = s.dates[1]  # 사이 주
    ctx = _run(s, t, {}, monkeypatch)
    plan = ctx.memory[t7nw.PLAN_KEY]
    assert not plan.rebalance and plan.held == {}
    assert plan.exposure == pytest.approx(min(s.e_rl[s.dates[0]], s.e_m8[0]), abs=1e-12)
    assert s.rl_calls[-1][:2] == (t, [s.dates[0]])
    stocks = ctx.written[("positions", t)].query("ticker != 'CASH'")
    assert stocks.empty  # 기록이 없어 현금 100%에서 시작한 사이 주


def test_rl_failure_records_m8_and_deviation(wired, monkeypatch):
    s = wired

    def broken(*a, **k):
        raise t7nw.FredUnavailable("FRED VIXCLS 내려받기 실패 (URLError)")

    monkeypatch.setattr(t7nw, "rl_exposures", broken)
    ctx = _run(s, s.dates[0], {}, monkeypatch)
    assert ctx.written[("positions", s.dates[0])]["exposure"].iloc[0] == pytest.approx(s.e_m8[0], abs=1e-12)
    notes = ctx.memory[weekly.DEVIATIONS_KEY]
    assert any("E_RL 없이" in n and "FredUnavailable" in n for n in notes)

    def no_sb3():
        raise ImportError("No module named 'stable_baselines3'")

    monkeypatch.setattr(t7nw, "rl_exposures", lambda *a, **k: t7nw._rl_input("T7-80-RL 정책", no_sb3))
    ctx = _run(s, s.dates[0], {}, monkeypatch)  # 정책을 읽지 못한 것도 입력 문제라 E_M8로 대체한다
    assert ctx.written[("positions", s.dates[0])]["exposure"].iloc[0] == pytest.approx(s.e_m8[0], abs=1e-12)
    assert any("RlInputUnavailable←ImportError" in n for n in ctx.memory[weekly.DEVIATIONS_KEY])
    monkeypatch.setattr(t7nw, "rl_exposures", broken)
    monkeypatch.setattr(t7nw, "RECORD_WITHOUT_RL", False)
    with pytest.raises(t7nw.FredUnavailable):
        _run(s, s.dates[0], {}, monkeypatch)


def test_rl_code_errors_stop_instead_of_m8(wired, monkeypatch):
    """E_RL 계산 중 입력 문제가 아닌 오류(코드·데이터)는 E_M8로 대체하지 않고 멈춘다. 대체 기록은 태그 뒤
    다시 기록할 수 없어서, 고칠 수 있는 오류는 기록 전에 멈춰야 한다 (A #108 리뷰)."""
    s = wired

    def bug(*a, **k):
        raise KeyError("계산 버그")

    monkeypatch.setattr(t7nw, "rl_exposures", bug)
    monkeypatch.setattr(weekly, "RECORDED_POSITIONS_ENTRY", lambda t: {})
    assert t7nw.RECORD_WITHOUT_RL
    ctx = RunCtx(date=s.dates[0], tables=s.tables, log=logging.getLogger("test_t7nw"))
    with pytest.raises(KeyError, match="계산 버그"):
        weekly.m4_step(ctx)
    assert t7nw.PLAN_KEY not in ctx.memory and weekly.DEVIATIONS_KEY not in ctx.memory


def test_rl_input_wraps_only_reading_errors():
    """입력 읽기 한 단계에서 난 오류만 RlInputUnavailable로 바꾼다. FRED 오류는 그대로 (키를 숨긴 문장 유지)."""
    assert t7nw._rl_input("고정 파일", lambda: 3) == 3

    def no_policy():
        raise FileNotFoundError("best.zip")

    with pytest.raises(t7nw.RlInputUnavailable, match="정책") as e:
        t7nw._rl_input("T7-80-RL 정책", no_policy)
    assert isinstance(e.value.__cause__, FileNotFoundError)
    fred = t7nw.FredUnavailable("FRED VIXCLS 내려받기 실패 (URLError)")

    def down():
        raise fred

    with pytest.raises(t7nw.FredUnavailable) as e2:
        t7nw._rl_input("FRED", down)
    assert e2.value is fred and isinstance(fred, t7nw.RlInputUnavailable)


def test_stub_inputs_write_stub_positions(wired, monkeypatch):
    s = wired
    monkeypatch.setattr(weekly, "RECORDED_POSITIONS_ENTRY", lambda t: {})
    ctx = RunCtx(date=s.dates[0], tables=s.tables, log=logging.getLogger("test_t7nw"))
    ctx.stub_tables.add("signals")
    ctx.stubbed.append("3(M3a·M3b)")
    weekly.m4_step(ctx)
    weekly.m8_step(ctx)
    assert ctx.written[("positions", s.dates[0])].empty and t7nw.PLAN_KEY not in ctx.memory


def test_before_start_keeps_the_preregistered_rule(wired, monkeypatch):
    """START 전 신호일은 사전등록 버퍼 규칙 그대로다 (weekly 원래 경로, nw_cap을 부르지 않는다)."""
    s = wired
    monkeypatch.setattr(t7nw, "START", pd.Timestamp(s.dates[1]))
    ctx = _run(s, s.dates[0], {}, monkeypatch)
    assert t7nw.PLAN_KEY not in ctx.memory and weekly.MEMORY_KEY in ctx.memory
    assert s.rl_calls == []


def test_start_dates_and_c53_end():
    assert t7nw.START == pd.Timestamp("2026-12-04") and t7c53.END == t7nw.START
    assert t7nw.uses("2026-12-04") and not t7nw.uses("2026-11-27")
    b = t7nw.nw_buffer(BufferRuleParams(enter_rank_max=20, exit_rank_greater_than=40, max_holdings=20))
    assert (b.enter_rank_max, b.exit_rank_greater_than, b.max_holdings) == (120, 180, 120)
    # 사후 기록으로 보는 forward 기록은 START 전 두 신호일 (사용자 11/30)
    assert t7nw.SEED_DATES == ("2026-11-20", "2026-11-27")
    assert all(pd.Timestamp(d) < t7nw.START for d in t7nw.SEED_DATES)
    assert t7nw.seed_file("2026-11-27") == "forward/positions/2026-11-27.parquet"


def _seeded(s, monkeypatch, seed_fn):
    """START = 세 번째 신호일, 앞 두 신호일을 사후 기록 자리로 둔다."""
    monkeypatch.setattr(t7nw, "START", pd.Timestamp(s.dates[2]))
    monkeypatch.setattr(t7nw, "SEED_DATES", tuple(s.dates[:2]))
    monkeypatch.setattr(t7nw, "load_seed", seed_fn)
    return s.dates[2]


def test_seed_records_continue_the_holdings(wired, monkeypatch, caplog):
    """START 전 정식 기록이 없는 신호일(11/20·11/27 자리, 마감 후 기록)은 nw_cap 사후 기록으로 재생해 START 보유를 잇는다.
    사후 기록 = 백테스트 규칙 목표이므로 START 주 positions가 백테스트와 같다."""
    s = wired
    start = _seeded(s, monkeypatch, lambda *a, **k: {d: s.ref[d] for d in s.dates[:2]})
    ctx = _run(s, start, {}, monkeypatch)  # D 정식 기록 없음
    plan = ctx.memory[t7nw.PLAN_KEY]
    assert plan.rebalance and plan.held  # 현금에서 시작하지 않았다
    got = ctx.written[("positions", start)].sort_values("ticker").reset_index(drop=True)
    want = s.ref[start].sort_values("ticker").reset_index(drop=True)
    assert got["ticker"].tolist() == want["ticker"].tolist()
    np.testing.assert_allclose(got["target_weight"], want["target_weight"], rtol=0, atol=1e-12)
    # 정식 기록이 있으면 그것으로 재생하고, 사후 기록과 다르면 경고한다
    changed = s.ref[s.dates[0]].copy()
    stock = changed.index[changed["ticker"] != "CASH"][0]
    cash = changed.index[changed["ticker"] == "CASH"][0]
    changed.loc[cash, "target_weight"] += changed.loc[stock, "target_weight"]
    changed = changed.drop(index=stock).reset_index(drop=True)
    caplog.set_level(logging.WARNING)
    ctx = _run(s, start, {s.dates[0]: changed}, monkeypatch)
    assert "정식 기록이 nw_cap 사후 기록과 다르다" in caplog.text
    assert ctx.memory[t7nw.PLAN_KEY].held != plan.held


def test_seed_failure_stops(wired, monkeypatch):
    """사후 기록을 읽지 못하면 현금에서 시작한 기록으로 대체하지 않고 멈춘다 (승인된 대체 규칙이 없다, A #108 리뷰).
    저장소 파일이라 다시 받아 다시 실행하면 된다."""
    s = wired

    def broken(*a, **k):
        raise FileNotFoundError("사후 기록 없음")

    start = _seeded(s, monkeypatch, broken)
    monkeypatch.setattr(weekly, "RECORDED_POSITIONS_ENTRY", lambda t: {})
    ctx = RunCtx(date=start, tables=s.tables, log=logging.getLogger("test_t7nw"))
    with pytest.raises(RuntimeError, match="사후 기록") as e:
        weekly.m4_step(ctx)
    assert isinstance(e.value.__cause__, FileNotFoundError)
    assert t7nw.PLAN_KEY not in ctx.memory and weekly.DEVIATIONS_KEY not in ctx.memory


def test_load_seed_checks_sha_and_dates(setup, tmp_path, monkeypatch):
    """사후 기록은 manifest.json SHA-256과 맞을 때만 읽는다. 날짜가 다른 행이 있어도 멈춘다."""
    s = setup
    monkeypatch.setattr(t7nw, "SEED_DATES", tuple(s.dates[:2]))
    files = {}
    for d in s.dates[:2]:
        p = tmp_path / t7nw.seed_file(d)
        p.parent.mkdir(parents=True, exist_ok=True)
        s.ref[d].to_parquet(p, index=False)
        files[t7nw.seed_file(d)] = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    got = t7nw.load_seed(tmp_path)
    assert list(got) == list(s.dates[:2])
    pd.testing.assert_frame_equal(got[s.dates[0]], s.ref[s.dates[0]])
    p1 = tmp_path / t7nw.seed_file(s.dates[1])
    s.ref[s.dates[0]].to_parquet(p1, index=False)  # 다른 날짜의 기록으로 바뀜
    with pytest.raises(ValueError, match="바뀌었다"):
        t7nw.load_seed(tmp_path)
    files[t7nw.seed_file(s.dates[1])] = hashlib.sha256(p1.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    with pytest.raises(ValueError, match="날짜"):
        t7nw.load_seed(tmp_path)


def test_capped_builder_to_close_matches_run_period(setup):
    """신호일 사이를 run_to_signal_close로 이어도 run_period와 같은 목표다 (11/27 사후 기록을 만드는 방식)."""
    s = setup
    a = t7nw.build_positions_capped(s.snaps, build_engine(s.einputs, s.cfg), s.buf, s.risk, s.exposures, s.e_m8)
    b = t7nw.build_positions_capped(s.snaps, build_engine(s.einputs, s.cfg), s.buf, s.risk, s.exposures, s.e_m8,
                                    to_close=True)
    assert a["ticker"].tolist() == b["ticker"].tolist() and a["date"].equals(b["date"])
    np.testing.assert_allclose(a["target_weight"], b["target_weight"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a["exposure"], b["exposure"], rtol=0, atol=1e-12)


def test_c53_parallel_stops_at_end(setup, monkeypatch):
    monkeypatch.setattr(t7c53, "END", pd.Timestamp(setup.dates[0]))
    monkeypatch.setattr(weekly, "_load_params", lambda: (setup.cfg, BufferRuleParams.from_prereg(setup.cfg), setup.risk))
    ctx = RunCtx(date=setup.dates[0], tables=setup.tables, log=logging.getLogger("test_t7nw"))
    ctx.memory[t7c53.WRITTEN_KEY] = "지난 실행 값"
    t7c53.step(ctx)
    assert ctx.written == {} and t7c53.WRITTEN_KEY not in ctx.memory


def test_capped_builder_with_cap_one_is_t7rl(setup):
    """상한 1이면 t7rl.build_positions와 같다 (백테스트 규칙 함수 확인)."""
    s = setup
    a = t7nw.build_positions_capped(s.snaps, build_engine(s.einputs, s.cfg), s.buf, s.risk, s.exposures,
                                    [1.0] * len(s.snaps))
    b = t7rl.build_positions(s.snaps, build_engine(s.einputs, s.cfg), s.buf, s.risk, s.exposures)
    pd.testing.assert_frame_equal(a, b)
    assert t7nw.cadence_exposures([0.9, 0.1, 0.5, 0.2, 0.4], [0.5, 0.5, 0.6, 0.6, 0.3]) == [0.5, 0.5, 0.5, 0.5, 0.3]


def test_basket_run_matches_build_positions(wired):
    """forward E = 1 바구니 = 같은 입력의 t7rl.build_positions(E = 1). 끝날까지 원장 NAV가 있다."""
    s = wired
    dates = s.dates[:-1]
    end = s.dates[-1]

    def inputs_at(d):
        return weekly.forward_inputs(d, t7rl.smooth_signals(pd.concat([s.signals[x] for x in s.dates if x <= d],
                                                                      ignore_index=True))
                                     .loc[lambda f: f["date"] == pd.Timestamp(d)].reset_index(drop=True),
                                     s.tables["universe"], s.tables["sector"], s.tables["index"], s.cooldown(d))

    available = {d: inputs_at(d) for d in dates}
    engine = build_engine(s.einputs, s.cfg, record_ledger=True)
    nav, frames = t7nw.basket_run(dates, available, end, engine, s.buf, s.risk)
    ref = t7rl.build_positions(s.snaps[:-1], build_engine(s.einputs, s.cfg), s.buf, s.risk, [1.0] * len(dates))
    for d, want in ref.groupby(ref["date"].dt.strftime("%Y-%m-%d")):
        got = frames[d].sort_values("ticker").reset_index(drop=True)
        want = want.sort_values("ticker").reset_index(drop=True)
        assert got["ticker"].tolist() == want["ticker"].tolist(), d
        np.testing.assert_allclose(got["target_weight"], want["target_weight"], rtol=0, atol=1e-12)
    days = s.einputs.closes.index
    assert nav.index[0] == days[days > pd.Timestamp(dates[0])][0] and nav.index[-1] == pd.Timestamp(end)
    # 입력이 빠진 주는 들고 간다 (격주 번호는 그대로)
    nav2, frames2 = t7nw.basket_run(dates, {d: v for d, v in available.items() if d != dates[2]}, end,
                                    build_engine(s.einputs, s.cfg, record_ledger=True), s.buf, s.risk)
    assert dates[2] not in frames2 and nav2.index[-1] == pd.Timestamp(end)


def _frozen(days):
    px26 = pd.Series([10.0, 11.0], index=days[1:3])
    return t7nw.Frozen(px26, {"A": 0.5, "B": 0.3}, pd.DataFrame(), pd.Series(dtype=float))


def test_assemble_px_bridge_then_forward_nav(monkeypatch):
    days = pd.DatetimeIndex(["2025-12-30", "2026-01-02", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02",
                             "2026-12-03"])
    monkeypatch.setattr(t7nw, "BRIDGE_FROM", days[2])
    px_frozen = pd.Series([9.0], index=days[:1])
    closes = pd.DataFrame({"A": [1, 1, 2.0, 2.2, 2.4, 2.4, 2.4], "B": [1, 1, 4.0, 4.0, np.nan, 3.0, 3.0]}, index=days)
    fz = _frozen(days)
    # forward 바구니 없음: 다리만 (B는 정지일에 마지막 가격)
    px = t7nw.assemble_px(px_frozen, fz, closes, pd.Series(dtype=float), days, days[4])
    assert px.index.equals(days[:5])
    assert px[days[3]] == pytest.approx(11.0 * (0.5 * 1.1 + 0.3 * 1.0 + 0.2))
    assert px[days[4]] == pytest.approx(11.0 * (0.5 * 1.2 + 0.3 * 1.0 + 0.2))
    # forward 바구니: 첫 체결일(12/01)까지 다리, 그 뒤는 NAV 비율
    nav = pd.Series([0.99, 1.089, 1.188], index=days[4:])
    px = t7nw.assemble_px(px_frozen, fz, closes, nav, days, days[6])
    bridge_end = 11.0 * (0.5 * 1.2 + 0.3 * 1.0 + 0.2)
    assert px[days[4]] == pytest.approx(bridge_end)
    assert px[days[5]] == pytest.approx(bridge_end * 1.1) and px[days[6]] == pytest.approx(bridge_end * 1.2)
    # 11/27 이하 끝날은 2026 고정 가격만
    px = t7nw.assemble_px(px_frozen, fz, closes, pd.Series(dtype=float), days, days[2])
    assert px.tolist() == [9.0, 10.0, 11.0]
    with pytest.raises(ValueError, match="달력"):
        t7nw.assemble_px(px_frozen, fz, closes, pd.Series(dtype=float), days.delete(3), days[4])


def test_rl_path_keeps_2026_decisions_and_continues_the_book():
    days = pd.bdate_range("2025-01-01", periods=320)  # 특성 창(252일)이 차게 한다
    px = pd.Series(1.0, index=days)
    d26 = days[[260, 270, 280]]
    dec = pd.DataFrame({"date": d26, "exposure": [0.3, 0.7, 0.5], "book_weight": [t7rl.E_C53, 0.3, 0.7]})
    us = pd.DataFrame({"g_vix": 2.5, "g_vix_chg": 0.0}, index=days - pd.Timedelta(days=1))
    cd = pd.Series([0.0], index=pd.PeriodIndex(["2024-12"], freq="M"))
    models = tuple(_Fixed(lambda o: 10 if o[-1] < 0.6 else 2) for _ in t7rl.SEEDS)
    pol = t7rl.FoldPolicy(2026, models, np.zeros(10), np.ones(10))
    out = t7nw.rl_path(px, us, cd, dec, [days[290], days[300]], pol, 0.0, 0.0)
    # 2026 결정은 기록 E 그대로이고 정책을 부르지 않았다. forward 첫 결정의 장부 비중 = 마지막 기록 E
    assert out["exposure"].tolist()[:3] == [0.3, 0.7, 0.5] and len(models[0].seen) == 2
    assert out["book_weight"].iloc[3] == pytest.approx(0.5) and out["exposure"].iloc[3] == pytest.approx(1.0)
    assert out["book_weight"].iloc[4] == pytest.approx(1.0) and out["exposure"].iloc[4] == pytest.approx(0.2)
    bad = dec.assign(book_weight=[t7rl.E_C53, 0.3, 0.71])
    with pytest.raises(ValueError, match="장부 비중"):
        t7nw.rl_path(px, us, cd, bad, [days[290]], pol, 0.0, 0.0)
    with pytest.raises(ValueError, match="뒤가 아니다"):
        t7nw.rl_path(px, us, cd, dec, [days[275]], pol, 0.0, 0.0)


def test_fred_inputs_cache_and_key_never_in_messages(tmp_path, monkeypatch):
    csv = {k: f"observation_date,{k}\n2026-11-30,1.5\n2026-12-01,.\n".encode() for k in t7nw.FRED_SERIES}
    csv[t7nw.CD91_SERIES] = f"observation_date,{t7nw.CD91_SERIES}\n2026-10-01,2.8\n".encode()
    monkeypatch.setenv("FRED_API_KEY", "")
    monkeypatch.setattr(t7nw.io, "ROOT", tmp_path)  # 저장소 .env를 읽지 않게
    us, cd, rec = t7nw.fred_inputs(tmp_path / "fred", fetch=lambda url: csv[url.split("id=")[1]])
    assert us["VIXCLS"].index[-1] == pd.Timestamp("2026-11-30") and cd.iloc[-1] == pytest.approx(0.028)
    assert all(r["source"] == "download" for r in rec.values())

    def down(url):
        raise OSError(f"연결 실패 {url}")

    us2, _, rec2 = t7nw.fred_inputs(tmp_path / "fred", fetch=down)  # 지난 파일을 쓴다
    assert us2["VIXCLS"].equals(us["VIXCLS"]) and rec2["VIXCLS"]["source"].startswith("cache")
    with pytest.raises(t7nw.FredUnavailable):
        t7nw.fred_inputs(tmp_path / "empty", fetch=down)
    monkeypatch.setenv("FRED_API_KEY", "SECRET123")
    with pytest.raises(t7nw.FredUnavailable) as e:
        t7nw.fred_csv("VIXCLS", fetch=down)
    assert "SECRET123" not in str(e.value) and e.value.__cause__ is None
    api = t7nw.fred_csv("VIXCLS", fetch=lambda url: b'{"observations": [{"date": "2026-12-01", "value": "17.2"}]}')
    assert api == b"observation_date,VIXCLS\n2026-12-01,17.2\n"


def _fred_rows(rows_daily, rows_cd):
    """계열 → fredgraph.csv 바이트 (미국 4계열은 일별 행, CD 91일물은 월 행)."""
    def one(k, rows):
        return (f"observation_date,{k}\n" + "".join(f"{d},{v}\n" for d, v in rows)).encode()
    return {k: one(k, rows_cd if k == t7nw.CD91_SERIES else rows_daily) for k in t7nw.FRED_SERIES}


def test_fred_empty_or_short_response_keeps_cache(tmp_path, monkeypatch):
    """값이 있는 행이 없는 응답(observations: [], 머리글만, 모두 '.')은 실패로 보고 캐시를 그대로 쓴다.
    캐시보다 짧은 응답(값이 있는 마지막 날이 더 이름)으로도 덮지 않는다. 캐시에도 값이 없으면 멈춘다 (A #108 리뷰)."""
    monkeypatch.setenv("FRED_API_KEY", "")
    monkeypatch.setattr(t7nw.io, "ROOT", tmp_path)  # 저장소 .env를 읽지 않게
    cache = tmp_path / "fred"
    full = _fred_rows([("2026-11-27", "1.5"), ("2026-11-30", "1.6")], [("2026-09-01", "2.7"), ("2026-10-01", "2.8")])
    t7nw.fred_inputs(cache, fetch=lambda url: full[url.split("id=")[1]])
    before = {k: (cache / f"{k}.csv").read_bytes() for k in t7nw.FRED_SERIES}

    def now():
        return {k: (cache / f"{k}.csv").read_bytes() for k in t7nw.FRED_SERIES}

    for empty in (_fred_rows([], []), _fred_rows([("2026-12-01", ".")], [("2026-11-01", ".")])):
        with pytest.raises(t7nw.FredUnavailable, match="빈 응답"):
            t7nw.fred_csv("VIXCLS", fetch=lambda url: empty["VIXCLS"])
        us, _, rec = t7nw.fred_inputs(cache, fetch=lambda url: empty[url.split("id=")[1]])
        assert all(r["source"] == "cache (내려받기 실패)" for r in rec.values())
        assert now() == before and us["VIXCLS"].index[-1] == pd.Timestamp("2026-11-30")
    monkeypatch.setenv("FRED_API_KEY", "SECRET123")
    with pytest.raises(t7nw.FredUnavailable, match="빈 응답") as e:
        t7nw.fred_csv("VIXCLS", fetch=lambda url: b'{"observations": []}')
    assert "SECRET123" not in str(e.value)
    monkeypatch.setenv("FRED_API_KEY", "")
    short = _fred_rows([("2026-11-27", "1.5")], [("2026-09-01", "2.7")])
    _, _, rec = t7nw.fred_inputs(cache, fetch=lambda url: short[url.split("id=")[1]])
    assert all(r["source"] == "cache (내려받은 값이 캐시보다 짧다)" for r in rec.values()) and now() == before
    longer = _fred_rows([("2026-11-27", "1.5"), ("2026-11-30", "1.6"), ("2026-12-01", "1.7")],
                        [("2026-10-01", "2.8"), ("2026-11-01", "2.9")])
    us, cd, rec = t7nw.fred_inputs(cache, fetch=lambda url: longer[url.split("id=")[1]])
    assert all(r["source"] == "download" for r in rec.values()) and now() == longer
    assert us["VIXCLS"].index[-1] == pd.Timestamp("2026-12-01") and cd.iloc[-1] == pytest.approx(0.029)
    assert not list(cache.glob("*.tmp"))

    def down(url):
        raise OSError("연결 실패")

    broken = tmp_path / "fred_empty_cache"  # 예전 빈 응답으로 이미 비어 버린 캐시
    broken.mkdir()
    for k, b in _fred_rows([], []).items():
        (broken / f"{k}.csv").write_bytes(b)
    with pytest.raises(t7nw.FredUnavailable, match="쓸 값이 없다"):
        t7nw.fred_inputs(broken, fetch=down)


def test_us_lag_days():
    raw = {"VIXCLS": pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-12-02", "2026-12-03"]))}
    assert t7nw.us_lag_days(raw, pd.Timestamp("2026-12-04")) == 1
    assert t7nw.us_lag_days(raw, pd.Timestamp("2026-12-03")) == 1  # 같은 날 값은 쓰지 않는다
    with pytest.raises(t7nw.FredUnavailable):
        t7nw.us_lag_days(raw, pd.Timestamp("2026-12-02"))
