"""features の builtin 指標とレジストリのテスト。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mltrading.features import builtin  # noqa: F401  (登録)
from mltrading.features.base import build_generator, feature_registry
from mltrading.features.builtin.volatility import atr, true_range


def _ohlcv(n: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    open_ = close - rng.normal(0, 0.2, n)
    vol = np.abs(rng.normal(1, 0.1, n))
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )


def test_registry_has_builtin_features() -> None:
    for name in ["sma", "ema", "macd", "rsi", "stoch", "atr", "bbands"]:
        assert name in feature_registry


def test_sma_values() -> None:
    df = _ohlcv(10)
    gen = build_generator("sma", {"periods": [3]})
    out = gen.generate(df)
    # 手計算: 3本のSMA
    expected = df["close"].rolling(3).mean().iloc[3]
    assert out["sma_3"].iloc[3] == pytest.approx(expected)
    # 最初の2本は NaN（min_periods）
    assert out["sma_3"].iloc[:2].isna().all()


def test_rsi_range() -> None:
    df = _ohlcv(100)
    out = build_generator("rsi", {"period": 14}).generate(df)
    valid = out["rsi_14"].dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_rsi_all_gains_is_100() -> None:
    idx = pd.date_range("2024-01-01", periods=20, freq="1min", tz="UTC")
    close = pd.Series(range(100, 120), index=idx, dtype=float)
    df = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1.0},
        index=idx,
    )
    out = build_generator("rsi", {"period": 14}).generate(df)
    assert out["rsi_14"].dropna().iloc[-1] == pytest.approx(100.0)


def test_atr_matches_true_range_mean_relation() -> None:
    df = _ohlcv(50)
    a = atr(df, 14)
    tr = true_range(df)
    # ATR は TR の Wilder 平滑なので、TR の範囲内に収まるはず
    assert a.dropna().min() >= tr.dropna().min() - 1e-9
    assert a.dropna().max() <= tr.dropna().max() + 1e-9


def test_feature_only_uses_past() -> None:
    """特徴量は確定済みデータのみ参照する（末尾の値を変えても過去の値は不変）。"""
    df = _ohlcv(50)
    out1 = build_generator("ema", {"periods": [10]}).generate(df)
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("close")] = 99999.0  # 最後の足だけ改変
    out2 = build_generator("ema", {"periods": [10]}).generate(df2)
    # 最後の足以外は完全一致（先読みしていない）
    pd.testing.assert_series_equal(out1["ema_10"].iloc[:-1], out2["ema_10"].iloc[:-1])
