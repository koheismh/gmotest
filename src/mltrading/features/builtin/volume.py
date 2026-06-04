"""出来高系特徴量（出来高変化率 / OBV）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mltrading.features.base import FeatureGenerator, feature_registry


@feature_registry.register("volume_change")
class VolumeChangeFeature(FeatureGenerator):
    """出来高の変化率（対前N本平均比）。params: {"periods": [5, 20]}"""

    name = "volume_change"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        periods = self.params.get("periods", [5, 20])
        out = pd.DataFrame(index=df.index)
        vol = df["volume"]
        for p in periods:
            avg = vol.rolling(window=p, min_periods=p).mean()
            out[f"vol_ratio_{p}"] = (vol / avg.replace(0.0, pd.NA)).astype(float)
        return out
