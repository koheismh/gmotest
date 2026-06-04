"""前処理（スケーリング）。

データリーク防止（Property 3 / 要件5.4）の要:
  - スケーラは学習窓のみで fit する。
  - 検証/バックテストには transform のみを適用する。

このモジュールは fit/transform を明確に分離し、保存・読込も提供する。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Scaler:
    """標準化スケーラ（平均0・分散1）。`kind="none"` で恒等変換。"""

    def __init__(self, kind: str = "standard") -> None:
        if kind not in ("standard", "none"):
            raise ValueError(f"未対応のスケーラ: {kind}")
        self.kind = kind
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self._fitted = False

    def fit(self, X: np.ndarray) -> "Scaler":
        """学習窓のみで統計量を推定する。"""
        X = np.asarray(X, dtype=float)
        if self.kind == "none":
            self._fitted = True
            return self
        self.mean_ = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        # 分散ゼロ列は1に置換（ゼロ除算回避）
        std[std == 0] = 1.0
        self.std_ = std
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Scaler が fit されていません")
        X = np.asarray(X, dtype=float)
        if self.kind == "none":
            return X
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    # ---- 永続化 ----
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "kind": self.kind,
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "std": None if self.std_ is None else self.std_.tolist(),
            "fitted": self._fitted,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Scaler":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = cls(kind=payload["kind"])
        scaler.mean_ = None if payload["mean"] is None else np.array(payload["mean"])
        scaler.std_ = None if payload["std"] is None else np.array(payload["std"])
        scaler._fitted = payload["fitted"]
        return scaler
