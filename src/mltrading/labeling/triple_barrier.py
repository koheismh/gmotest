"""ボラティリティ連動トリプルバリア法によるラベリング。

各時点 t のエントリーについて、以下の3バリアのどれに先に到達するかでラベル付け:
  - 上バリア（利確）: close_t + tp_mult * vol_t
  - 下バリア（損切り）: close_t - sl_mult * vol_t
  - 時間バリア: t から time_barrier_bars 本後

ラベル: +1（上バリア先着）, -1（下バリア先着）, 0（時間切れ）。

重要（Property 5 / 要件4.6）:
  - バリア判定は「エントリー後の実価格推移」を見るため未来参照が正当。
  - ただし特徴量側に未来情報が混入しないよう、ラベルは別DataFrameとして返す。
  - バックテストの決済ロジックはこのバリア定義と一致させる（Property 5）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mltrading.core.logging import get_logger
from mltrading.core.types import ExitReason, Label
from mltrading.features.builtin.volatility import atr


@dataclass
class TripleBarrierConfig:
    """トリプルバリアのパラメータ。"""

    take_profit_mult: float = 2.0
    stop_loss_mult: float = 1.0
    time_barrier_bars: int = 20
    volatility_indicator: str = "atr"
    volatility_period: int = 14


def barrier_levels(
    entry_price: float, volatility: float, tp_mult: float, sl_mult: float
) -> tuple[float, float]:
    """上バリア・下バリアの価格を返す共有関数。

    ラベラーとバックテストエンジンの両方がこれを使うことで、バリア定義の
    一貫性を保証する（Property 5）。
    """
    upper = entry_price + tp_mult * volatility
    lower = entry_price - sl_mult * volatility
    return upper, lower


def compute_volatility(ohlcv: pd.DataFrame, cfg: TripleBarrierConfig) -> pd.Series:
    """設定に応じたボラティリティ系列を返す（価格の絶対値スケール）。"""
    if cfg.volatility_indicator == "atr":
        return atr(ohlcv, cfg.volatility_period)
    if cfg.volatility_indicator == "std":
        # リターン標準偏差を価格スケールに変換
        ret = ohlcv["close"].pct_change()
        vol_ret = ret.rolling(cfg.volatility_period, min_periods=cfg.volatility_period).std()
        return vol_ret * ohlcv["close"]
    raise ValueError(f"未対応のボラティリティ指標: {cfg.volatility_indicator}")


def label_triple_barrier(
    ohlcv: pd.DataFrame, cfg: TripleBarrierConfig
) -> pd.DataFrame:
    """トリプルバリア・ラベルを付与する。

    Returns:
      DataFrame（index=ohlcv.index）。列:
        label (int: -1/0/1), barrier_touched (str),
        holding_bars (int), ret_at_exit (float),
        entry_price, exit_price, upper_barrier, lower_barrier
    """
    log = get_logger("label")
    n = len(ohlcv)
    close = ohlcv["close"].to_numpy(dtype=float)
    high = ohlcv["high"].to_numpy(dtype=float)
    low = ohlcv["low"].to_numpy(dtype=float)
    vol = compute_volatility(ohlcv, cfg).to_numpy(dtype=float)

    labels = np.full(n, np.nan)
    touched = np.empty(n, dtype=object)
    holding = np.full(n, np.nan)
    ret_exit = np.full(n, np.nan)
    exit_price = np.full(n, np.nan)
    upper_arr = np.full(n, np.nan)
    lower_arr = np.full(n, np.nan)

    tp = cfg.take_profit_mult
    sl = cfg.stop_loss_mult
    horizon = cfg.time_barrier_bars

    for t in range(n):
        v = vol[t]
        if np.isnan(v) or v <= 0:
            continue
        entry = close[t]
        upper, lower = barrier_levels(entry, v, tp, sl)
        upper_arr[t] = upper
        lower_arr[t] = lower

        end = min(t + horizon, n - 1)
        if end <= t:
            continue

        result_label = Label.NEUTRAL.value
        result_reason = ExitReason.TIME_BARRIER.value
        result_idx = end
        result_price = close[end]

        # t+1 .. end の各足で、まず上/下バリアの到達を判定
        for k in range(t + 1, end + 1):
            hit_upper = high[k] >= upper
            hit_lower = low[k] <= lower
            if hit_upper and hit_lower:
                # 同一足で両方に触れた場合は保守的に損切り側を採用
                result_label = Label.SELL.value
                result_reason = ExitReason.STOP_LOSS.value
                result_idx = k
                result_price = lower
                break
            if hit_upper:
                result_label = Label.BUY.value
                result_reason = ExitReason.TAKE_PROFIT.value
                result_idx = k
                result_price = upper
                break
            if hit_lower:
                result_label = Label.SELL.value
                result_reason = ExitReason.STOP_LOSS.value
                result_idx = k
                result_price = lower
                break

        labels[t] = result_label
        touched[t] = result_reason
        holding[t] = result_idx - t
        exit_price[t] = result_price
        ret_exit[t] = (result_price - entry) / entry

    out = pd.DataFrame(
        {
            "label": labels,
            "barrier_touched": touched,
            "holding_bars": holding,
            "ret_at_exit": ret_exit,
            "entry_price": close,
            "exit_price": exit_price,
            "upper_barrier": upper_arr,
            "lower_barrier": lower_arr,
        },
        index=ohlcv.index,
    )
    valid = out["label"].notna()
    out.loc[valid, "label"] = out.loc[valid, "label"].astype(int)
    out.loc[valid, "holding_bars"] = out.loc[valid, "holding_bars"].astype(int)
    log.info(
        "labeling complete",
        extra={
            "labeled": int(valid.sum()),
            "buy": int((out["label"] == 1).sum()),
            "sell": int((out["label"] == -1).sum()),
            "neutral": int((out["label"] == 0).sum()),
        },
    )
    return out
