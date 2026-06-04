"""LightGBM ベースの3クラス分類モデルアダプタ。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mltrading.models.base import CLASSES, ModelAdapter, model_registry


@model_registry.register("lightgbm")
class LightGBMModel(ModelAdapter):
    """LightGBM 多クラス分類。

    内部では {-1,0,1} を {0,1,2} に写像して学習し、predict_proba では
    CLASSES (-1,0,1) の順で確率を返す。
    """

    name = "lightgbm"

    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self._booster = None

    def fit(self, X: np.ndarray, y: np.ndarray, *, seed: int) -> None:
        import lightgbm as lgb

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        y_mapped = np.array([CLASSES.index(int(v)) for v in y])

        params = {
            "objective": "multiclass",
            "num_class": len(CLASSES),
            "verbosity": -1,
            "seed": seed,
            "deterministic": True,
            "force_row_wise": True,
            **{k: v for k, v in self.params.items() if k != "n_estimators"},
        }
        n_estimators = int(self.params.get("n_estimators", 200))
        dtrain = lgb.Dataset(X, label=y_mapped)
        self._booster = lgb.train(params, dtrain, num_boost_round=n_estimators)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("モデルが学習されていません")
        X = np.asarray(X, dtype=float)
        proba = self._booster.predict(X)
        return np.atleast_2d(proba)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self._booster is None:
            raise RuntimeError("保存対象のモデルがありません")
        self._booster.save_model(str(path / "model.txt"))
        (path / "adapter.json").write_text(
            json.dumps({"name": self.name, "params": self.params}), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "LightGBMModel":
        import lightgbm as lgb

        path = Path(path)
        meta = json.loads((path / "adapter.json").read_text(encoding="utf-8"))
        obj = cls(params=meta.get("params", {}))
        obj._booster = lgb.Booster(model_file=str(path / "model.txt"))
        return obj
