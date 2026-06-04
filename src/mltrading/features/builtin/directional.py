"""方向性指標（ADX / DI+/DI-）。

ADX（Average Directional Index）はトレンドの「強さ」を測る指標。
方向（上/下）は示さないが、値が高いほどトレンドが明確であることを示す。
ADX が低い = レンジ相場 → エントリーを控える判断材料になる。

DI+/DI- はトレンドの方向を示す補助指標。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mltrading.features.base import FeatureGenerator, feature_registry


def _smoothed(series: pd.Series, period: int) -> pd.Series:
    """Wilder 平滑（ATR と同じ方式）。"""
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


@feature_registry.register("adx")
class ADXFeature(FeatureGenerator):
    """ADX + DI+/DI-。params: {"period": 14}"""

    name = "adx"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        period = self.params.get("period", 14)

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # True Range
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)

        # +DM / -DM
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
            index=df.index,
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
            index=df.index,
        )

        # 平滑化
        atr = _smoothed(tr, period)
        plus_di = 100 * _smoothed(plus_dm, period) / atr
        minus_di = 100 * _smoothed(minus_dm, period) / atr

        # DX → ADX
        di_sum = plus_di + minus_di
        di_diff = (plus_di - minus_di).abs()
        dx = 100 * di_diff / di_sum.replace(0.0, pd.NA)
        adx = _smoothed(dx, period)

        out = pd.DataFrame(index=df.index)
        out[f"adx_{period}"] = adx.astype(float)
        out[f"plus_di_{period}"] = plus_di.astype(float)
        out[f"minus_di_{period}"] = minus_di.astype(float)
        return out
