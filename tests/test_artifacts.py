"""artifacts（bundle / inference）のテスト（Property 10）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mltrading.artifacts.bundle import (
    BundleMetadata,
    load_bundle,
    save_bundle,
)
from mltrading.artifacts.inference import InferenceEngine
from mltrading.core.types import Timeframe
from mltrading.models.base import build_model
from mltrading.models.preprocessing import Scaler


def _train_simple_model():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (150, 3))
    score = X[:, 0] + X[:, 1]
    y = np.where(score > 0.5, 1, np.where(score < -0.5, -1, 0))
    scaler = Scaler("standard").fit(X)
    model = build_model("lightgbm", {"n_estimators": 30})
    model.fit(scaler.transform(X), y, seed=42)
    return model, scaler, X


def test_save_and_load_bundle(tmp_path) -> None:
    model, scaler, X = _train_simple_model()
    meta = BundleMetadata(
        bundle_id="test_001",
        symbol="BTC_JPY",
        timeframes=["1min", "15min"],
        features=["f0", "f1", "f2"],
        model_name="lightgbm",
        model_params={"n_estimators": 30},
    )
    save_bundle(
        tmp_path / "bundle",
        model=model,
        scaler=scaler,
        feature_config={"base_timeframe": "1min", "generators": []},
        labeling_config={"take_profit_mult": 2.0},
        metadata=meta,
    )
    loaded = load_bundle(tmp_path / "bundle")
    assert loaded.metadata["symbol"] == "BTC_JPY"
    assert loaded.metadata["schema_version"] == "1.0"

    # Property 10: 読み込んだモデル+スケーラの予測が元と一致
    pred_orig = model.predict_proba(scaler.transform(X[:5]))
    pred_loaded = loaded.model.predict_proba(loaded.scaler.transform(X[:5]))
    np.testing.assert_allclose(pred_orig, pred_loaded, rtol=1e-5)


def _ohlcv(start: str, periods: int, freq: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    close = 100 + np.cumsum(rng.normal(0, 1, periods))
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1.0},
        index=idx,
    )


def test_inference_engine_end_to_end(tmp_path) -> None:
    """バンドルから特徴量生成→前処理→予測まで一気通貫で動く。"""
    base = _ohlcv("2024-01-01 00:00", 200, "1min", seed=1)
    ctx = _ohlcv("2024-01-01 00:00", 15, "15min", seed=2)

    feature_config = {
        "base_timeframe": "1min",
        "context_timeframes": ["15min"],
        "generators": [{"name": "ema", "params": {"periods": [5]}}],
    }

    # 学習時の特徴量を構築
    from mltrading.features.pipeline import GeneratorSpec, build_mtf_features

    feats = build_mtf_features(
        base_ohlcv=base,
        base_timeframe=Timeframe("1min"),
        base_specs=[GeneratorSpec("ema", {"periods": [5]})],
        context={Timeframe("15min"): ctx},
        context_specs=[GeneratorSpec("ema", {"periods": [5]})],
    ).dropna()

    feature_config["feature_columns"] = list(feats.columns)

    rng = np.random.default_rng(3)
    y = rng.choice([-1, 0, 1], size=len(feats))
    scaler = Scaler("standard").fit(feats.to_numpy())
    model = build_model("lightgbm", {"n_estimators": 20})
    model.fit(scaler.transform(feats.to_numpy()), y, seed=42)

    meta = BundleMetadata(
        bundle_id="infer_test",
        symbol="BTC_JPY",
        timeframes=["1min", "15min"],
        features=list(feats.columns),
        model_name="lightgbm",
        model_params={"n_estimators": 20},
    )
    save_bundle(
        tmp_path / "b",
        model=model,
        scaler=scaler,
        feature_config=feature_config,
        labeling_config={},
        metadata=meta,
    )

    engine = InferenceEngine.from_path(tmp_path / "b", signal_threshold=0.4)
    built = engine.build_features(base, {Timeframe("15min"): ctx})
    pred = engine.predict_features(built)

    assert pred.proba.shape[1] == 3
    assert set(np.unique(pred.signal)).issubset({-1, 0, 1})
    assert len(pred.signal) == len(pred.index)
