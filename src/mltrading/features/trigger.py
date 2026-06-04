"""イベントトリガー: エントリーを検討すべき時点を検出する。

全時点で判断するのではなく、「市場に動きがある」時点のみを
ラベリング・学習・シグナル生成の対象とする。

トリガー条件（設定可能）:
  - ATR急拡大: 短期ATR / 長期ATR > atr_ratio_threshold
  - 出来高急増: 直近出来高 / 移動平均出来高 > volume_ratio_threshold

いずれか（or 条件）を満たした時点がトリガー発火。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from mltrading.features.builtin.volatility import atr


@dataclass
class TriggerConfig:
    """トリガー条件の設定。"""

    atr_short_period: int = 7
    atr_long_period: int = 28
    atr_ratio_threshold: float = 1.5
    volume_ma_period: int = 20
    volume_ratio_threshold: float = 2.0
    enabled: bool = True


def detect_triggers(ohlcv: pd.DataFrame, cfg: TriggerConfig) -> pd.Series:
    """トリガー発火時点を検出する。

    Returns:
        bool の Series（index=ohlcv.index）。True = この時点でエントリー検討すべき。
    """
    if not cfg.enabled:
        # トリガー無効 → 全時点を対象（従来と同じ動作）
        return pd.Series(True, index=ohlcv.index)

    # ATR急拡大
    atr_short = atr(ohlcv, cfg.atr_short_period)
    atr_long = atr(ohlcv, cfg.atr_long_period)
    atr_ratio = atr_short / atr_long.replace(0.0, pd.NA)
    atr_trigger = atr_ratio >= cfg.atr_ratio_threshold

    # 出来高急増
    vol = ohlcv["volume"]
    vol_ma = vol.rolling(window=cfg.volume_ma_period, min_periods=cfg.volume_ma_period).mean()
    vol_ratio = vol / vol_ma.replace(0.0, pd.NA)
    vol_trigger = vol_ratio >= cfg.volume_ratio_threshold

    # いずれかを満たせば発火
    triggered = (atr_trigger | vol_trigger).fillna(False)
    return triggered
