"""models（前処理・LightGBM・MLP）のテスト。"""

from __future__ import annotations

import numpy as np
import pytest

from mltrading.models import builtin  # noqa: F401  (登録)
from mltrading.models.base import CLASSES, build_model, model_registry
from mltrading.models.preprocessing import Scaler


# ---------------- 前処理（リーク防止） ----------------

def test_scaler_fit_on_train_only() -> None:
    """スケーラは学習窓のみで fit され、検証へ transform 適用される（Property 3）。"""
    train = np.array([[0.0], [2.0], [4.0]])  # mean=2, std≈1.633
    test = np.array([[6.0], [8.0]])

    scaler = Scaler("standard")
    scaler.fit(train)
    train_mean = scaler.mean_[0]

    # 検証データを transform しても統計量は変わらない
    scaler.transform(test)
    assert scaler.mean_[0] == train_mean
    # 検証データは学習統計で変換される（独自の平均ではない）
    transformed = scaler.transform(test)
    expected = (test - train.mean()) / train.std()
    np.testing.assert_allclose(transformed, expected)


def test_scaler_none_is_identity() -> None:
    scaler = Scaler("none")
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(scaler.fit_transform(X), X)


def test_scaler_save_load(tmp_path) -> None:
    scaler = Scaler("standard").fit(np.array([[1.0], [2.0], [3.0]]))
    scaler.save(tmp_path / "scaler.json")
    loaded = Scaler.load(tmp_path / "scaler.json")
    X = np.array([[2.5]])
    np.testing.assert_allclose(scaler.transform(X), loaded.transform(X))


def test_scaler_zero_variance_column() -> None:
    scaler = Scaler("standard").fit(np.array([[5.0], [5.0], [5.0]]))
    out = scaler.transform(np.array([[5.0]]))
    assert np.isfinite(out).all()


# ---------------- モデル ----------------

def _xy(n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 4))
    # ラベルは特徴量に依存させる（学習可能にする）
    score = X[:, 0] + 0.5 * X[:, 1]
    y = np.where(score > 0.5, 1, np.where(score < -0.5, -1, 0))
    return X, y


def test_both_models_registered() -> None:
    assert "lightgbm" in model_registry
    assert "mlp" in model_registry


@pytest.mark.parametrize("name", ["lightgbm", "mlp"])
def test_model_fit_predict_proba_shape(name: str) -> None:
    X, y = _xy()
    model = build_model(name, {"n_estimators": 30} if name == "lightgbm" else {"max_iter": 50})
    model.fit(X, y, seed=42)
    proba = model.predict_proba(X[:10])
    assert proba.shape == (10, len(CLASSES))
    # 各行の確率和は約1
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(10), atol=1e-6)


@pytest.mark.parametrize("name", ["lightgbm", "mlp"])
def test_model_save_load_roundtrip(name: str, tmp_path) -> None:
    X, y = _xy()
    params = {"n_estimators": 30} if name == "lightgbm" else {"max_iter": 50}
    model = build_model(name, params)
    model.fit(X, y, seed=42)
    pred_before = model.predict_proba(X[:5])

    model.save(tmp_path / name)
    loaded = type(model).load(tmp_path / name)
    pred_after = loaded.predict_proba(X[:5])
    np.testing.assert_allclose(pred_before, pred_after, rtol=1e-5)


def test_lightgbm_reproducible_with_seed() -> None:
    X, y = _xy()
    m1 = build_model("lightgbm", {"n_estimators": 30})
    m1.fit(X, y, seed=7)
    m2 = build_model("lightgbm", {"n_estimators": 30})
    m2.fit(X, y, seed=7)
    np.testing.assert_allclose(m1.predict_proba(X[:5]), m2.predict_proba(X[:5]))
