"""validation.walk_forward のテスト（Property 4: 時間順序）。"""

from __future__ import annotations

import pandas as pd

from mltrading.validation.walk_forward import WalkForwardConfig, walk_forward_split


def _index(days: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=days * 24, freq="1h", tz="UTC")


def test_folds_have_train_before_test() -> None:
    """全フォールドで max(train) < min(test)（Property 4）。"""
    idx = _index(365)
    cfg = WalkForwardConfig(train_period_days=180, test_period_days=30, step_days=30)
    folds = walk_forward_split(idx, cfg)
    assert len(folds) > 0
    for fold in folds:
        assert fold.train_idx.max() < fold.test_idx.min()


def test_train_and_test_no_overlap() -> None:
    idx = _index(365)
    cfg = WalkForwardConfig(train_period_days=120, test_period_days=30, step_days=30)
    folds = walk_forward_split(idx, cfg)
    for fold in folds:
        overlap = set(fold.train_idx).intersection(set(fold.test_idx))
        assert len(overlap) == 0


def test_folds_slide_forward() -> None:
    idx = _index(365)
    cfg = WalkForwardConfig(train_period_days=90, test_period_days=30, step_days=30)
    folds = walk_forward_split(idx, cfg)
    # フォールドのテスト開始は単調増加
    test_starts = [f.test_idx.min() for f in folds]
    assert test_starts == sorted(test_starts)
    assert len(set(test_starts)) == len(test_starts)


def test_empty_index_returns_no_folds() -> None:
    idx = pd.DatetimeIndex([], tz="UTC")
    folds = walk_forward_split(idx, WalkForwardConfig())
    assert folds == []


def test_short_history_returns_no_folds() -> None:
    # 学習期間に満たない短い履歴
    idx = _index(10)
    cfg = WalkForwardConfig(train_period_days=180, test_period_days=30, step_days=30)
    folds = walk_forward_split(idx, cfg)
    assert folds == []


def test_test_window_immediately_follows_train() -> None:
    idx = _index(300)
    cfg = WalkForwardConfig(train_period_days=100, test_period_days=20, step_days=20)
    folds = walk_forward_split(idx, cfg)
    for fold in folds:
        gap = fold.test_idx.min() - fold.train_idx.max()
        # テスト窓は学習窓の直後（1時間刻みなので最大でも1ステップ程度）
        assert gap <= pd.Timedelta(hours=1)
