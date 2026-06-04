"""トレンド系テクニカル特徴量（SMA / EMA / MACD）。"""

from __future__ import annotations

import pandas as pd

from mltrading.features.base import FeatureGenerator, feature_registry


@feature_registry.register("sma")
class SMAFeature(FeatureGenerator):
    """単純移動平均。params: {"periods": [int, ...]}"""

    name = "sma"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        periods = self.params.get("periods", [20])
        out = pd.DataFrame(index=df.index)
        for p in periods:
            out[f"sma_{p}"] = df["close"].rolling(window=p, min_periods=p).mean()
        return out


@feature_registry.register("ema")
class EMAFeature(FeatureGenerator):
    """指数移動平均。params: {"periods": [int, ...]}"""

    name = "ema"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        periods = self.params.get("periods", [9, 21])
        out = pd.DataFrame(index=df.index)
        for p in periods:
            out[f"ema_{p}"] = df["close"].ewm(span=p, adjust=False, min_periods=p).mean()
        return out


@feature_registry.register("macd")
class MACDFeature(FeatureGenerator):
    """MACD。params: {"fast": 12, "slow": 26, "signal": 9}"""

    name = "macd"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        fast = self.params.get("fast", 12)
        slow = self.params.get("slow", 26)
        signal = self.params.get("signal", 9)
        ema_fast = df["close"].ewm(span=fast, adjust=False, min_periods=fast).mean()
        ema_slow = df["close"].ewm(span=slow, adjust=False, min_periods=slow).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
        out = pd.DataFrame(index=df.index)
        out[f"macd_{fast}_{slow}"] = macd
        out[f"macd_signal_{signal}"] = macd_signal
        out[f"macd_hist_{fast}_{slow}_{signal}"] = macd - macd_signal
        return out
