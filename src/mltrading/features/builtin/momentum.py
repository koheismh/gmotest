"""モメンタム系テクニカル特徴量（RSI / Stochastic）。"""

from __future__ import annotations

import pandas as pd

from mltrading.features.base import FeatureGenerator, feature_registry


@feature_registry.register("rsi")
class RSIFeature(FeatureGenerator):
    """RSI（Wilder平滑）。params: {"period": 14}"""

    name = "rsi"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        period = self.params.get("period", 14)
        delta = df["close"].diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        # Wilder の平滑移動平均（ewm alpha=1/period）
        avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0.0, pd.NA)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        # avg_loss==0（連続上昇）の場合 RSI=100
        rsi = rsi.where(avg_loss != 0.0, 100.0)
        out = pd.DataFrame(index=df.index)
        out[f"rsi_{period}"] = rsi.astype(float)
        return out


@feature_registry.register("stoch")
class StochasticFeature(FeatureGenerator):
    """ストキャスティクス。params: {"k_period": 14, "d_period": 3}"""

    name = "stoch"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        k_period = self.params.get("k_period", 14)
        d_period = self.params.get("d_period", 3)
        low_min = df["low"].rolling(window=k_period, min_periods=k_period).min()
        high_max = df["high"].rolling(window=k_period, min_periods=k_period).max()
        denom = (high_max - low_min).replace(0.0, pd.NA)
        percent_k = 100.0 * (df["close"] - low_min) / denom
        percent_d = percent_k.rolling(window=d_period, min_periods=d_period).mean()
        out = pd.DataFrame(index=df.index)
        out[f"stoch_k_{k_period}"] = percent_k.astype(float)
        out[f"stoch_d_{k_period}_{d_period}"] = percent_d.astype(float)
        return out
