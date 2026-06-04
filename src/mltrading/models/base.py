"""MLモデルアダプタの抽象基底とレジストリ。

3クラス分類 {-1, 0, +1} を共通インターフェースで扱う。新しいモデルは
`model_registry` に登録（デコレータ）し、設定の name で参照する（要件5.1）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from mltrading.core.registry import Registry

# モデルアダプタのグローバルレジストリ
model_registry: Registry[type["ModelAdapter"]] = Registry("model")

# 分類クラスの固定順序（-1, 0, +1）
CLASSES: tuple[int, ...] = (-1, 0, 1)


class ModelAdapter(ABC):
    """MLモデルの共通インターフェース。"""

    name: str = ""

    def __init__(self, params: dict | None = None) -> None:
        self.params = params or {}

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, *, seed: int) -> None:
        """学習する。y は {-1, 0, 1} のラベル。"""
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """各クラスの確率を返す。shape=(n, 3)、列順は CLASSES (-1,0,1)。"""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: Path) -> None:
        """モデルをディレクトリに保存する。"""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "ModelAdapter":
        """保存済みモデルを読み込む。"""
        raise NotImplementedError


def build_model(name: str, params: dict | None = None) -> ModelAdapter:
    """レジストリ名からモデルアダプタを生成する。"""
    cls = model_registry.get(name)
    return cls(params=params)
