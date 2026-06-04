"""時系列ウォークフォワード分割。

learn 期間で学習し、その直後の test 期間で検証する窓を、step 幅で
スライドさせる。学習窓は常に検証窓より厳密に過去（Property 4, 要件6）。
ランダム分割は提供しない（要件6.2）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from mltrading.core.types import Fold


@dataclass
class WalkForwardConfig:
    train_period_days: int = 180
    test_period_days: int = 30
    step_days: int = 30


def walk_forward_split(
    index: pd.DatetimeIndex, cfg: WalkForwardConfig
) -> list[Fold]:
    """時系列インデックスをウォークフォワードのフォールド列に分割する。

    各フォールド:
      - train: [train_start, train_end)
      - test:  [train_end, train_end + test_period)
    で、train_end をstep幅で前進させる。
    """
    if len(index) == 0:
        return []
    index = index.sort_values()
    start = index.min()
    end = index.max()

    train_delta = timedelta(days=cfg.train_period_days)
    test_delta = timedelta(days=cfg.test_period_days)
    step_delta = timedelta(days=cfg.step_days)

    folds: list[Fold] = []
    train_start = start
    while True:
        train_end = train_start + train_delta
        test_end = train_end + test_delta
        if train_end > end:
            break

        train_mask = (index >= train_start) & (index < train_end)
        test_mask = (index >= train_end) & (index < test_end)
        train_idx = index[train_mask]
        test_idx = index[test_mask]

        if len(train_idx) > 0 and len(test_idx) > 0:
            folds.append(Fold(train_idx=train_idx, test_idx=test_idx))

        train_start = train_start + step_delta
        # これ以上スライドしても test 窓が取れないなら終了
        if train_start + train_delta >= end:
            break

    return folds
