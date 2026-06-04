"""シグナル生成エンジン。

InferenceEngine をラップし、DataFeed から受け取った OHLCV で
15分足確定ごとにシグナルを生成する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mltrading.artifacts.inference import InferenceEngine, Prediction
from mltrading.core.logging import get_logger
from mltrading.core.types import Timeframe

from trading_system.config import BundleConfig

logger = get_logger("signal-engine")


@dataclass
class Signal:
    """生成されたシグナル。"""

    timestamp: datetime          # シグナル生成対象バーの open_time
    direction: int               # -1, 0, 1
    confidence: float            # 採用クラスの確率
    proba_long: float
    proba_short: float
    proba_neutral: float


class SignalEngine:
    """バンドルを使用してシグナルを生成する。"""

    def __init__(self, config: BundleConfig) -> None:
        bundle_path = Path(config.path)
        self._engine = InferenceEngine.from_path(
            bundle_path, signal_threshold=config.signal_threshold
        )
        self._threshold = config.signal_threshold
        logger.info(
            "推論エンジン初期化完了",
            extra={"bundle_path": str(bundle_path)},
        )

    def generate_signal(
        self,
        base_ohlcv: pd.DataFrame,
        context: dict[Timeframe, pd.DataFrame],
    ) -> Signal | None:
        """最新の確定バーに対してシグナルを生成する。

        Returns:
            Signal or None: 推論不可能な場合は None。
        """
        if base_ohlcv.empty:
            return None

        try:
            # 特徴量生成
            features = self._engine.build_features(base_ohlcv, context)
            if features.empty:
                logger.warning("特徴量が空です")
                return None

            # 最新行のみ推論
            latest_feat = features.iloc[[-1]]
            prediction = self._engine.predict_features(latest_feat)

            if prediction.signal.size == 0:
                logger.warning("推論結果が空です（NaN行の可能性）")
                return None

            direction = int(prediction.signal[0])
            proba = prediction.proba[0]

            # CLASSES = (-1, 0, 1)
            signal = Signal(
                timestamp=prediction.index[0].to_pydatetime(),
                direction=direction,
                confidence=float(proba[{-1: 0, 0: 1, 1: 2}[direction]]),
                proba_long=float(proba[2]),
                proba_short=float(proba[0]),
                proba_neutral=float(proba[1]),
            )

            logger.info(
                "シグナル生成",
                extra={
                    "timestamp": str(signal.timestamp),
                    "direction": signal.direction,
                    "confidence": f"{signal.confidence:.4f}",
                },
            )
            return signal

        except Exception as e:
            logger.error("シグナル生成エラー", extra={"error": str(e)})
            return None
