"""DEC-39 발표 비교용 동일가중 코스피 일별 NAV 재생."""

from __future__ import annotations

import numpy as np
import pandas as pd


def replay_equal_weight_kospi(
    prices: pd.DataFrame,
    members: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    segment: str,
    end_date: str,
) -> pd.Series:
    """B가 고정한 구성종목을 A 수정종가로 재생한다.

    각 신호일 다음 거래일 종가에 동일 비중으로 매수하고 다음 체결일
    종가까지 보유한다. 비용은 없으며 거래 공백은 마지막 수정종가로 평가한다.
    첫 체결일 종가의 NAV를 1로 둔다.
    """
    required = {"segment", "signal_date", "fill_date", "ticker"}
    if required - set(members) or {"date", "ticker", "close"} - set(prices):
        raise ValueError("동일가중 구성종목 또는 가격표 열이 부족합니다")
    group = members.loc[members["segment"] == segment].copy()
    if group.empty or group.duplicated(["signal_date", "ticker"]).any():
        raise ValueError(f"{segment}: 구성종목이 없거나 중복됐습니다")
    group["signal_date"] = pd.to_datetime(group["signal_date"])
    group["fill_date"] = pd.to_datetime(group["fill_date"])
    group["ticker"] = group["ticker"].astype(str)
    signal_fills = group.groupby("signal_date")["fill_date"].nunique()
    if (signal_fills != 1).any():
        raise ValueError("신호일별 체결일이 하나가 아닙니다")
    by_signal = list(group.groupby("signal_date", sort=True))
    days = pd.DatetimeIndex(pd.to_datetime(calendar)).as_unit("ns")
    days = days[days <= pd.Timestamp(end_date)]
    if days.empty or not days.is_monotonic_increasing or days.has_duplicates:
        raise ValueError("평가 거래일 달력이 올바르지 않습니다")
    fills = []
    for signal, part in by_signal:
        i = days.searchsorted(signal, side="right")
        if i >= len(days) or part["fill_date"].iloc[0] != days[i]:
            raise ValueError(f"{signal.date()}: 구성종목의 체결일이 다음 거래일이 아닙니다")
        fills.append(days[i])
    wanted = set(group["ticker"])
    px = prices.loc[prices["ticker"].astype(str).isin(wanted), ["date", "ticker", "close"]].copy()
    px["date"] = pd.to_datetime(px["date"])
    px["ticker"] = px["ticker"].astype(str)
    if px.duplicated(["date", "ticker"]).any():
        raise ValueError("수정종가의 날짜·종목 키가 중복됐습니다")
    close = px.pivot(index="date", columns="ticker", values="close").reindex(days).astype(float)
    close = close.where(close > 0).ffill()
    nav = 1.0
    out: dict[pd.Timestamp, float] = {}
    for j, (_, part) in enumerate(by_signal):
        start = fills[j]
        stop = fills[j + 1] if j + 1 < len(fills) else days[-1]
        tickers = part["ticker"].tolist()
        segment_close = close.loc[start:stop, tickers]
        if not np.isfinite(segment_close.iloc[0].to_numpy()).all():
            raise ValueError(f"{start.date()}: 구성종목에 체결 종가가 없습니다")
        relative = segment_close.div(segment_close.iloc[0]).mean(axis=1)
        for day, value in relative.items():
            out[day] = nav * float(value)
        nav = out[stop]
    result = pd.Series(out, dtype=float).sort_index()
    result.index = pd.DatetimeIndex(result.index).as_unit("ns")
    if not np.isfinite(result.to_numpy()).all() or len(result) != len(days[days >= fills[0]]):
        raise ValueError("동일가중 코스피 NAV가 평가 거래일을 모두 덮지 못했습니다")
    return result / result.iloc[0]
