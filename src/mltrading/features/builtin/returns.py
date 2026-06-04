"""リターン系特徴量（過去N本リターン / ATR比率 / EMA乖離率）。"""

from __future__ import annotations

import pandas as pd

from mltrading.features.base import FeatureGenerator, feature_registry
from mltrading.features.builtin.volatility import atr


@feature_registry.register("returns_lag")
class ReturnsLagFeature(FeatureGenerator):
    """過去N本のリターン（ラグ特徴量）。params: {"lags": [1, 3, 5, 10]}"""

    name = "returns_lag"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        lags = self.params.get("lags", [1, 3, 5, 10])
        out = pd.DataFrame(index=df.index)
        close = df["close"]
        for lag in lags:
            out[f"ret_{lag}"] = close.pct_change(periods=lag)
        return out


@feature_registry.register("atr_ratio")
class ATRRatioFeature(FeatureGenerator):
    """ATR比率（短期ATR / 長期ATR）。params: {"short": 7, "long": 28}"""

    name = "atr_ratio"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        short_p = self.params.get("short", 7)
        long_p = self.params.get("long", 28)
        atr_short = atr(df, short_p)
        atr_long = atr(df, long_p)
        out = pd.DataFrame(index=df.index)
        out[f"atr_ratio_{short_p}_{long_p}"] = (atr_short / atr_long.replace(0.0, pd.NA)).astype(float)
        return out


@feature_registry.register("ema_spread")
class EMASpreadFeature(FeatureGenerator):
    """EMA同士の乖離率。params: {"fast": 9, "slow": 50}"""

    name = "ema_spread"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        fast_p = self.params.get("fast", 9)
        slow_p = self.params.get("slow", 50)
        ema_fast = df["close"].ewm(span=fast_p, adjust=False, min_periods=fast_p).mean()
        ema_slow = df["close"].ewm(span=slow_p, adjust=False, min_periods=slow_p).mean()
        out = pd.DataFrame(index=df.index)
        out[f"ema_spread_{fast_p}_{slow_p}"] = ((ema_fast - ema_slow) / ema_slow).astype(float)
        return out
