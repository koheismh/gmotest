"""乱数シードの一元管理。

実験の再現性（Property 8, 要件5.3/11.4）のため、Python標準・NumPy・
（存在すれば）各MLライブラリのシードをまとめて固定する。
"""

from __future__ import annotations

import os
import random


def set_seed(seed: int) -> None:
    """利用可能なすべての乱数源にシードを設定する。

    注意: 依存ライブラリの import が初回に乱数状態を消費し得るため、
    ライブラリの import を先に済ませてから最後にシードを設定する。
    これにより初回/2回目以降で結果がぶれないことを保証する。
    """
    # --- 先にライブラリを import（初回 import の副作用を seed 前に消化） ---
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy は必須依存だが防御的に
        np = None

    try:
        import lightgbm  # noqa: F401  (シード自体は学習時 params で渡す)
    except ImportError:  # pragma: no cover
        pass

    # --- import 後にシードを設定 ---
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
