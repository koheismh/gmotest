"""特徴量ジェネレータの抽象基底とレジストリ。

新しい特徴量はこのモジュールの `feature_registry` に登録（デコレータ）し、
設定ファイルの generators 名で参照する（要件3.3, プラグイン方式）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from mltrading.core.registry import Registry

# 特徴量ジェネレータのグローバルレジストリ
feature_registry: Registry[type["FeatureGenerator"]] = Registry("feature")


class FeatureGenerator(ABC):
    """特徴量ジェネレータの基底。

    実装は「確定済みOHLCVのみ」を参照し、未来情報を使わないこと
    （先読み防止, Property 2 の前提）。
    """

    #: レジストリ登録名（サブクラスで設定）
    name: str = ""

    def __init__(self, params: dict | None = None) -> None:
        self.params = params or {}

    @abstractmethod
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        """OHLCV から特徴量列を生成して返す。

        戻り値は入力と同じ DatetimeIndex を持ち、特徴量列のみを含む
        DataFrame であること（OHLCV列は含めない）。
        """
        raise NotImplementedError


def build_generator(name: str, params: dict | None = None) -> FeatureGenerator:
    """レジストリ名から特徴量ジェネレータを生成する。"""
    cls = feature_registry.get(name)
    return cls(params=params)
