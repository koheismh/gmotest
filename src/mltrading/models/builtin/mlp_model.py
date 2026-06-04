"""ニューラルネット（多層パーセプトロン）モデルアダプタ。

勾配ブースティングとは別系統の手法として scikit-learn の MLPClassifier を
共通インターフェースで提供する（要件5.2: 2系統以上を共通I/Fで扱う）。
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from mltrading.models.base import CLASSES, ModelAdapter, model_registry


@model_registry.register("mlp")
class MLPModel(ModelAdapter):
    """多層パーセプトロンによる3クラス分類。"""

    name = "mlp"

    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self._clf = None

    def fit(self, X: np.ndarray, y: np.ndarray, *, seed: int) -> None:
        from sklearn.neural_network import MLPClassifier

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        params = dict(self.params)
        hidden = tuple(params.pop("hidden_layer_sizes", (64, 32)))
        self._clf = MLPClassifier(
            hidden_layer_sizes=hidden,
            random_state=seed,
            max_iter=int(params.pop("max_iter", 200)),
            **params,
        )
        self._clf.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("モデルが学習されていません")
        X = np.asarray(X, dtype=float)
        raw = self._clf.predict_proba(X)
        # sklearn のクラス順を CLASSES (-1,0,1) に整列する
        cls_index = {int(c): i for i, c in enumerate(self._clf.classes_)}
        out = np.zeros((raw.shape[0], len(CLASSES)), dtype=float)
        for j, c in enumerate(CLASSES):
            if c in cls_index:
                out[:, j] = raw[:, cls_index[c]]
        return out

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self._clf is None:
            raise RuntimeError("保存対象のモデルがありません")
        with open(path / "model.pkl", "wb") as f:
            pickle.dump(self._clf, f)
        (path / "adapter.json").write_text(
            json.dumps({"name": self.name, "params": self.params}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "MLPModel":
        path = Path(path)
        meta = json.loads((path / "adapter.json").read_text(encoding="utf-8"))
        obj = cls(params=meta.get("params", {}))
        with open(path / "model.pkl", "rb") as f:
            obj._clf = pickle.load(f)
        return obj
