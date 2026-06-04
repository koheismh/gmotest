"""ML評価指標（精度 / AUC / 適合率 / 再現率）。"""

from __future__ import annotations

import numpy as np

from mltrading.models.base import CLASSES


def ml_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """3クラス {-1,0,1} のML指標を算出する。

    proba は shape=(n, 3)、列順は CLASSES (-1,0,1)。
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

    y_true = np.asarray(y_true, dtype=int)
    if len(y_true) == 0:
        return {"accuracy": 0.0, "auc_ovr": 0.0, "precision_macro": 0.0, "recall_macro": 0.0}

    pred_idx = np.argmax(proba, axis=1)
    y_pred = np.array([CLASSES[i] for i in pred_idx])

    metrics: dict[str, float] = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision_macro"] = float(
        precision_score(y_true, y_pred, average="macro", zero_division=0)
    )
    metrics["recall_macro"] = float(
        recall_score(y_true, y_pred, average="macro", zero_division=0)
    )

    # AUC は複数クラスが存在する場合のみ算出
    present = np.unique(y_true)
    if len(present) >= 2:
        try:
            metrics["auc_ovr"] = float(
                roc_auc_score(
                    y_true, proba, multi_class="ovr", labels=list(CLASSES), average="macro"
                )
            )
        except ValueError:
            metrics["auc_ovr"] = 0.0
    else:
        metrics["auc_ovr"] = 0.0

    return metrics
