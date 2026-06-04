"""ボラティリティ系テクニカル特徴量（ATR / Bollinger Bands）。

ATR はラベリング（トリプルバリア）でも使うため、`atr` 関数を共有する。
"""

from __future__ import annotations

import pandas as pd

from mltrading.features.base import FeatureGenerator, feature_registry


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range を計算する。"""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR（Wilder平滑）。ラベリングとも共有する純関数。"""
    tr = true_range(df)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


@feature_registry.register("atr")
class ATRFeature(FeatureGenerator):
    """ATR。params: {"period": 14}"""

    name = "atr"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        period = self.params.get("period", 14)
        out = pd.DataFrame(index=df.index)
        out[f"atr_{period}"] = atr(df, period)
        return out


@feature_registry.register("bbands")
class BollingerBandsFeature(FeatureGenerator):
    """ボリンジャーバンド。params: {"period": 20, "num_std": 2.0}"""

    name = "bbands"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        period = self.params.get("period", 20)
        num_std = self.params.get("num_std", 2.0)
        mid = df["close"].rolling(window=period, min_periods=period).mean()
        std = df["close"].rolling(window=period, min_periods=period).std(ddof=0)
        out = pd.DataFrame(index=df.index)
        out[f"bb_mid_{period}"] = mid
        out[f"bb_upper_{period}"] = mid + num_std * std
        out[f"bb_lower_{period}"] = mid - num_std * std
        # %B（バンド内の相対位置）
        width = (2 * num_std * std).replace(0.0, pd.NA)
        out[f"bb_pctb_{period}"] = ((df["close"] - (mid - num_std * std)) / width).astype(float)
        return out
