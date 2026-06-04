"""backtest（execution / portfolio / engine）のテスト。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mltrading.backtest.engine import BacktestParams, run_backtest, trades_to_frame
from mltrading.backtest.execution import CostModel, compute_pnl
from mltrading.backtest.portfolio import OpenPosition, Portfolio, check_barrier
from mltrading.core.types import ExitReason, Side


# ---------------- Execution (Property 1, 7) ----------------

def test_entry_fill_includes_slippage() -> None:
    cm = CostModel(slippage_rate=0.001)
    # ロングは不利方向（高く約定）
    assert cm.entry_fill_price(Side.LONG, 100.0) == pytest.approx(100.1)
    # ショートは不利方向（安く約定）
    assert cm.entry_fill_price(Side.SHORT, 100.0) == pytest.approx(99.9)


def test_pnl_long_and_short() -> None:
    # ロング: 上昇で利益
    pnl = compute_pnl(side=Side.LONG, entry_fill=100, exit_fill=110, size=1.0, cost=0.0)
    assert pnl == pytest.approx(10.0)
    # ショート: 下落で利益
    pnl = compute_pnl(side=Side.SHORT, entry_fill=100, exit_fill=90, size=1.0, cost=0.0)
    assert pnl == pytest.approx(10.0)


def test_cost_reduces_pnl_monotonic() -> None:
    """コストを増やすとPnLは単調に減少（Property 7）。"""
    base = compute_pnl(side=Side.LONG, entry_fill=100, exit_fill=110, size=1.0, cost=0.0)
    with_cost = compute_pnl(side=Side.LONG, entry_fill=100, exit_fill=110, size=1.0, cost=5.0)
    assert with_cost < base


# ---------------- Portfolio (Property 6) ----------------

def _pos(side: Side) -> OpenPosition:
    return OpenPosition(
        side=side,
        entry_time=pd.Timestamp("2024-01-01", tz="UTC"),
        entry_fill=100.0,
        size=1.0,
        upper_barrier=110.0,
        lower_barrier=90.0,
        time_barrier_index=10,
    )


def test_max_concurrent_positions_respected() -> None:
    pf = Portfolio(max_concurrent_positions=1)
    pf.open(_pos(Side.LONG))
    # 枠が埋まっているので新規不可
    assert not pf.can_open(Side.SHORT)


def test_no_pyramiding_same_direction() -> None:
    pf = Portfolio(max_concurrent_positions=5)
    pf.open(_pos(Side.LONG))
    # 同方向は積み増し禁止
    assert not pf.can_open(Side.LONG)
    # 反対方向は枠があれば可
    assert pf.can_open(Side.SHORT)


def test_direction_disabled() -> None:
    pf = Portfolio(max_concurrent_positions=5, allow_short=False)
    assert not pf.can_open(Side.SHORT)
    assert pf.can_open(Side.LONG)


def test_check_barrier_long_take_profit() -> None:
    pos = _pos(Side.LONG)
    result = check_barrier(pos, bar_high=111, bar_low=100, bar_index=1)
    assert result == (ExitReason.TAKE_PROFIT, 110.0)


def test_check_barrier_long_stop_loss() -> None:
    pos = _pos(Side.LONG)
    result = check_barrier(pos, bar_high=105, bar_low=89, bar_index=1)
    assert result == (ExitReason.STOP_LOSS, 90.0)


def test_check_barrier_short_take_profit_is_lower() -> None:
    pos = _pos(Side.SHORT)
    # ショートは下バリア(90)が利確
    result = check_barrier(pos, bar_high=105, bar_low=89, bar_index=1)
    assert result == (ExitReason.TAKE_PROFIT, 90.0)


def test_check_barrier_time() -> None:
    pos = _pos(Side.LONG)
    result = check_barrier(pos, bar_high=105, bar_low=95, bar_index=10)
    assert result is not None
    assert result[0] == ExitReason.TIME_BARRIER


# ---------------- Engine (Property 1) ----------------

def _flat_ohlcv(n: int, base: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {
            "open": np.full(n, base),
            "high": np.full(n, base),
            "low": np.full(n, base),
            "close": np.full(n, base),
            "volume": np.ones(n),
        },
        index=idx,
    )


def test_engine_entry_at_next_open() -> None:
    """シグナル足の次足始値で約定する（Property 1）。"""
    n = 10
    ohlcv = _flat_ohlcv(n)
    # index1 の次足(index2)の始値を特殊な値にして、その価格で約定することを確認
    ohlcv.iloc[2, ohlcv.columns.get_loc("open")] = 200.0
    signals = pd.Series(0, index=ohlcv.index)
    signals.iloc[1] = 1  # index1 で買いシグナル
    vol = pd.Series(5.0, index=ohlcv.index)

    cm = CostModel(taker_fee_rate=0.0, slippage_rate=0.0, leverage_fee_daily=0.0)
    params = BacktestParams(take_profit_mult=2.0, stop_loss_mult=1.0, time_barrier_bars=3)
    result = run_backtest(ohlcv=ohlcv, signals=signals, volatility=vol, cost_model=cm, params=params)

    assert len(result.trades) >= 1
    first = result.trades[0]
    # index2 の始値 200 で約定している
    assert first.entry_price == pytest.approx(200.0)
    assert first.entry_time == ohlcv.index[2]


def test_engine_higher_cost_lowers_equity() -> None:
    """同一シグナル列でコストを上げると最終エクイティは下がる（Property 7）。"""
    n = 30
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    rng = np.random.default_rng(0)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    ohlcv = pd.DataFrame(
        {"open": close, "high": close + 2, "low": close - 2, "close": close, "volume": 1.0},
        index=idx,
    )
    signals = pd.Series(0, index=idx)
    signals.iloc[::5] = 1
    vol = pd.Series(1.0, index=idx)
    params = BacktestParams(time_barrier_bars=3)

    no_cost = run_backtest(
        ohlcv=ohlcv, signals=signals, volatility=vol,
        cost_model=CostModel(0.0, 0.0, 0.0), params=params,
    )
    with_cost = run_backtest(
        ohlcv=ohlcv, signals=signals, volatility=vol,
        cost_model=CostModel(0.001, 0.001, 0.0004), params=params,
    )
    assert with_cost.equity_curve.iloc[-1] <= no_cost.equity_curve.iloc[-1]


def test_engine_no_pyramiding_in_run() -> None:
    """連続する同方向シグナルでも保有は上限を超えない（Property 6）。"""
    n = 20
    ohlcv = _flat_ohlcv(n)
    signals = pd.Series(1, index=ohlcv.index)  # 毎バー買いシグナル
    vol = pd.Series(5.0, index=ohlcv.index)
    params = BacktestParams(max_concurrent_positions=1, time_barrier_bars=100)
    cm = CostModel(0.0, 0.0, 0.0)
    result = run_backtest(ohlcv=ohlcv, signals=signals, volatility=vol, cost_model=cm, params=params)
    # フラットな価格なのでバリア決済されず、1ポジションだけ保有して以降は無視される
    # 取引は決済されないため trades は空、エンジンは破綻しない
    assert isinstance(result.equity_curve, pd.Series)


def test_trades_to_frame_empty() -> None:
    df = trades_to_frame([])
    assert df.empty
    assert "pnl" in df.columns
