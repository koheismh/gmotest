"""時間系特徴量（時間帯 / 曜日）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mltrading.features.base import FeatureGenerator, feature_registry


@feature_registry.register("time_of_day")
class TimeOfDayFeature(FeatureGenerator):
    """時間帯（0〜23のサイン/コサイン変換）。

    周期性を持つ値はサイン/コサインで表すことで、23時と0時が近い
    ことをモデルに伝えられる。
    """

    name = "time_of_day"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        hour = df.index.hour
        out = pd.DataFrame(index=df.index)
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        return out


@feature_registry.register("day_of_week")
class DayOfWeekFeature(FeatureGenerator):
    """曜日（0=月〜6=日のサイン/コサイン変換）。"""

    name = "day_of_week"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        dow = df.index.dayofweek
        out = pd.DataFrame(index=df.index)
        out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
        return out
