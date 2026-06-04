"""トレンド検出ラベラー。

「方向を予測する」のではなく「方向性があるかないか」を予測する。
ラベル:
  +1 = この時点からN本以内に、ATR×threshold 以上の一方向の動きがあった（トレンドあり）
   0 = 動きが小さかった（レンジ / トレンドなし）

エントリー方向は別途（EMAの向きなど）で決める。MLの役割は
「今エントリーすべきタイミングか否か」のフィルタのみ。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mltrading.core.logging import get_logger
from mltrading.features.builtin.volatility import atr


@dataclass
class TrendDetectionConfig:
    """トレンド検出ラベラーの設定。"""

    # 何本先まで見てトレンドを判定するか
    lookahead_bars: int = 60
    # ボラティリティ指標の期間
    volatility_period: int = 14
    # 「トレンドあり」と判定するための最小移動幅（ATR倍率）
    trend_threshold_mult: float = 2.0


def label_trend_detection(
    ohlcv: pd.DataFrame, cfg: TrendDetectionConfig
) -> pd.DataFrame:
    """各時点について「この後トレンドが発生するか」をラベル付けする。

    判定方法:
      - 時点 t の close から、t+1 ~ t+lookahead_bars の間の
        最大上昇幅（max_high - close_t）と最大下落幅（close_t - min_low）を計算
      - いずれかが ATR(t) × trend_threshold_mult 以上なら「トレンドあり」(+1)
      - どちらも未満なら「レンジ」(0)
      - 上昇の方が大きければ direction=+1、下落の方が大きければ direction=-1

    Returns:
      DataFrame（columns: label, direction, max_up, max_down）
    """
    log = get_logger("label-trend")
    n = len(ohlcv)
    close = ohlcv["close"].to_numpy(dtype=float)
    high = ohlcv["high"].to_numpy(dtype=float)
    low = ohlcv["low"].to_numpy(dtype=float)
    vol = atr(ohlcv, cfg.volatility_period).to_numpy(dtype=float)

    labels = np.full(n, np.nan)
    directions = np.full(n, np.nan)
    max_ups = np.full(n, np.nan)
    max_downs = np.full(n, np.nan)

    for t in range(n):
        v = vol[t]
        if np.isnan(v) or v <= 0:
            continue
        end = min(t + cfg.lookahead_bars, n - 1)
        if end <= t:
            continue

        # t+1 ~ end の区間で最大の上昇・下落幅を計算
        future_highs = high[t + 1:end + 1]
        future_lows = low[t + 1:end + 1]
        max_up = future_highs.max() - close[t]
        max_down = close[t] - future_lows.min()

        threshold = v * cfg.trend_threshold_mult
        max_ups[t] = max_up
        max_downs[t] = max_down

        if max_up >= threshold or max_down >= threshold:
            labels[t] = 1  # トレンドあり
            directions[t] = 1 if max_up >= max_down else -1
        else:
            labels[t] = 0  # レンジ

    out = pd.DataFrame(
        {
            "label": labels,
            "direction": directions,
            "max_up": max_ups,
            "max_down": max_downs,
        },
        index=ohlcv.index,
    )

    valid = out["label"].notna()
    trend_count = int((out["label"] == 1).sum())
    range_count = int((out["label"] == 0).sum())
    log.info(
        "trend detection labeling complete",
        extra={"trend": trend_count, "range": range_count, "total": int(valid.sum())},
    )
    return out
