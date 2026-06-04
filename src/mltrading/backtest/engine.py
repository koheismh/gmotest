"""イベント駆動バックテストエンジン。

各バー t について:
  1. 保有ポジションのバリア到達判定（当該足の high/low で決済）。
  2. t 時点のシグナルを取得（確定情報のみ）。
  3. 新規エントリーは「次の足 t+1 の始値」で約定（Property 1）。

シグナルは {-1, 0, +1}（売り/見送り/買い）。エントリー時のバリアは
ラベラーと同一の barrier_levels で算出し、ボラティリティを用いる（Property 5）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mltrading.backtest.execution import CostModel, compute_pnl
from mltrading.backtest.portfolio import OpenPosition, Portfolio, check_barrier
from mltrading.core.logging import get_logger
from mltrading.core.types import BacktestResult, ExitReason, Side, Trade
from mltrading.labeling.triple_barrier import barrier_levels


@dataclass
class BacktestParams:
    take_profit_mult: float = 2.0
    stop_loss_mult: float = 1.0
    time_barrier_bars: int = 20
    max_concurrent_positions: int = 1
    allow_long: bool = True
    allow_short: bool = True
    position_size: float = 0.01
    initial_equity: float = 1_000_000.0
    bar_minutes: int = 1
    trailing_stop_atr_mult: float = 0.0  # 0 = 無効


def run_backtest(
    *,
    ohlcv: pd.DataFrame,
    signals: pd.Series,
    volatility: pd.Series,
    cost_model: CostModel,
    params: BacktestParams,
) -> BacktestResult:
    """バックテストを実行する。

    Parameters:
      ohlcv: OHLCV（index=open_time, UTC, 昇順）
      signals: 各バーのシグナル {-1,0,1}（index は ohlcv と整合）
      volatility: 各バーのボラティリティ（バリア幅算出用、ATR等）
      cost_model: コストモデル
      params: バックテストパラメータ
    """
    log = get_logger("backtest")
    idx = ohlcv.index
    n = len(idx)
    high = ohlcv["high"].to_numpy(dtype=float)
    low = ohlcv["low"].to_numpy(dtype=float)
    close = ohlcv["close"].to_numpy(dtype=float)
    open_ = ohlcv["open"].to_numpy(dtype=float)
    sig = signals.reindex(idx).fillna(0).to_numpy(dtype=int)
    vol = volatility.reindex(idx).to_numpy(dtype=float)

    portfolio = Portfolio(
        max_concurrent_positions=params.max_concurrent_positions,
        allow_long=params.allow_long,
        allow_short=params.allow_short,
    )
    trades: list[Trade] = []
    realized = 0.0
    equity_times: list[pd.Timestamp] = []
    equity_values: list[float] = []

    bar_days = params.bar_minutes / (60 * 24)

    for t in range(n):
        # 1) 保有ポジションのバリア決済判定（当該足）
        for pos in list(portfolio.positions):
            result = check_barrier(
                pos, bar_high=high[t], bar_low=low[t], bar_index=t
            )
            if result is None:
                continue
            reason, raw_price = result
            if reason == ExitReason.TIME_BARRIER:
                raw_price = close[t]
            exit_fill = cost_model.exit_fill_price(pos.side, raw_price)
            holding_days = (t - _bar_index_of(idx, pos.entry_time)) * bar_days
            cost = (
                cost_model.fee(pos.entry_fill, pos.size)
                + cost_model.fee(exit_fill, pos.size)
                + cost_model.holding_fee(pos.entry_fill, pos.size, holding_days)
            )
            pnl = compute_pnl(
                side=pos.side,
                entry_fill=pos.entry_fill,
                exit_fill=exit_fill,
                size=pos.size,
                cost=cost,
            )
            realized += pnl
            trades.append(
                Trade(
                    entry_time=pos.entry_time,
                    exit_time=idx[t],
                    side=pos.side,
                    entry_price=pos.entry_fill,
                    exit_price=exit_fill,
                    size=pos.size,
                    cost=cost,
                    pnl=pnl,
                    exit_reason=reason,
                )
            )
            portfolio.close(pos)

        # 2) シグナルに基づく新規エントリー（次足始値で約定）
        s = sig[t]
        if s != 0 and t + 1 < n and not np.isnan(vol[t]) and vol[t] > 0:
            side = Side.LONG if s > 0 else Side.SHORT
            if portfolio.can_open(side):
                next_open = open_[t + 1]
                entry_fill = cost_model.entry_fill_price(side, next_open)
                upper, lower = barrier_levels(
                    next_open, vol[t], params.take_profit_mult, params.stop_loss_mult
                )
                trailing_enabled = params.trailing_stop_atr_mult > 0
                trailing_distance = params.trailing_stop_atr_mult * vol[t] if trailing_enabled else 0.0
                portfolio.open(
                    OpenPosition(
                        side=side,
                        entry_time=idx[t + 1],
                        entry_fill=entry_fill,
                        size=params.position_size,
                        upper_barrier=upper,
                        lower_barrier=lower,
                        time_barrier_index=(t + 1) + params.time_barrier_bars,
                        trailing_stop_enabled=trailing_enabled,
                        trailing_stop_distance=trailing_distance,
                        highest_since_entry=entry_fill if side == Side.LONG else 0.0,
                        lowest_since_entry=entry_fill if side == Side.SHORT else float("inf"),
                    )
                )

        # 3) エクイティ更新（実現損益ベース）
        equity_times.append(idx[t])
        equity_values.append(params.initial_equity + realized)

    equity_curve = pd.Series(equity_values, index=pd.DatetimeIndex(equity_times), name="equity")
    log.info(
        "backtest complete",
        extra={
            "trades": len(trades),
            "final_equity": equity_values[-1] if equity_values else params.initial_equity,
            "open_positions_remaining": len(portfolio.positions),
        },
    )
    return BacktestResult(
        trades=trades,
        equity_curve=equity_curve,
        config_snapshot={
            "take_profit_mult": params.take_profit_mult,
            "stop_loss_mult": params.stop_loss_mult,
            "time_barrier_bars": params.time_barrier_bars,
            "max_concurrent_positions": params.max_concurrent_positions,
        },
    )


def _bar_index_of(idx: pd.DatetimeIndex, ts) -> int:
    """タイムスタンプの整数位置を返す（保有バー数算出用）。"""
    return int(idx.get_loc(ts))


def trades_to_frame(trades: list[Trade]) -> pd.DataFrame:
    """取引履歴を DataFrame に変換する（保存用）。"""
    if not trades:
        return pd.DataFrame(
            columns=[
                "entry_time", "exit_time", "side", "entry_price",
                "exit_price", "size", "cost", "pnl", "exit_reason",
            ]
        )
    return pd.DataFrame(
        [
            {
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "side": int(t.side.value),
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "size": t.size,
                "cost": t.cost,
                "pnl": t.pnl,
                "exit_reason": t.exit_reason.value,
            }
            for t in trades
        ]
    )
