"""labeling.triple_barrier のテスト（合成価格で +1/-1/0 を検証）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mltrading.core.types import ExitReason, Label
from mltrading.labeling.triple_barrier import (
    TripleBarrierConfig,
    label_triple_barrier,
)


def _make_df(closes, highs=None, lows=None):
    n = len(closes)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    closes = np.array(closes, dtype=float)
    highs = np.array(highs, dtype=float) if highs is not None else closes
    lows = np.array(lows, dtype=float) if lows is not None else closes
    return pd.DataFrame(
        {
            "open": closes,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.ones(n),
        },
        index=idx,
    )


def _fixed_vol_cfg() -> TripleBarrierConfig:
    # std ベースだと計算が読みづらいので、ATRを使いつつ固定的に振る舞わせる。
    return TripleBarrierConfig(
        take_profit_mult=1.0,
        stop_loss_mult=1.0,
        time_barrier_bars=5,
        volatility_indicator="atr",
        volatility_period=2,
    )


def test_label_buy_when_price_rises_to_upper() -> None:
    # 価格が上昇して上バリアに先着するケース
    closes = [100, 100, 100, 100, 100, 100, 100, 100]
    highs = [100, 100.5, 101, 110, 110, 110, 110, 110]  # index3で急騰
    lows = [99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5]
    df = _make_df(closes, highs, lows)
    out = label_triple_barrier(df, _fixed_vol_cfg())
    # index2 のエントリー（vol確定後）で上バリアに到達 → BUY
    row = out.iloc[2]
    assert row["label"] == Label.BUY.value
    assert row["barrier_touched"] == ExitReason.TAKE_PROFIT.value


def test_label_sell_when_price_falls_to_lower() -> None:
    closes = [100, 100, 100, 100, 100, 100, 100, 100]
    highs = [100.5, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5]
    lows = [99.5, 99.5, 99.5, 90, 90, 90, 90, 90]  # index3で急落
    df = _make_df(closes, highs, lows)
    out = label_triple_barrier(df, _fixed_vol_cfg())
    row = out.iloc[2]
    assert row["label"] == Label.SELL.value
    assert row["barrier_touched"] == ExitReason.STOP_LOSS.value


def test_label_neutral_when_flat() -> None:
    # ほぼ変化なし → 時間バリアで中立
    closes = [100, 100.1, 99.9, 100.05, 99.95, 100.0, 100.1, 99.9, 100.0, 100.0]
    df = _make_df(closes)
    cfg = TripleBarrierConfig(
        take_profit_mult=5.0,  # 遠いバリア
        stop_loss_mult=5.0,
        time_barrier_bars=3,
        volatility_indicator="atr",
        volatility_period=2,
    )
    out = label_triple_barrier(df, cfg)
    row = out.iloc[3]
    assert row["label"] == Label.NEUTRAL.value
    assert row["barrier_touched"] == ExitReason.TIME_BARRIER.value


def test_holding_bars_and_exit_price() -> None:
    closes = [100, 100, 100, 100, 100, 100, 100, 100]
    highs = [100.2, 100.2, 100.2, 100.2, 105, 105, 105, 105]  # index4で到達
    lows = [99.99, 99.99, 99.99, 99.99, 99.99, 99.99, 99.99, 99.99]
    df = _make_df(closes, highs, lows)
    cfg = TripleBarrierConfig(
        take_profit_mult=1.0, stop_loss_mult=1.0, time_barrier_bars=10,
        volatility_indicator="atr", volatility_period=2,
    )
    out = label_triple_barrier(df, cfg)
    row = out.iloc[2]  # entry at index2, hits upper at index4
    assert row["label"] == Label.BUY.value
    assert row["holding_bars"] == 2
    # 決済価格は上バリア値（entry + tp*vol）
    assert row["exit_price"] == row["upper_barrier"]


def test_both_barriers_same_bar_is_conservative_sell() -> None:
    # 同一足で上下両方に触れる → 損切り側を採用（保守的）
    closes = [100, 100, 100, 100, 100]
    highs = [100, 100, 100, 200, 100]   # index3で大きな上ヒゲ
    lows = [99.9, 99.9, 99.9, 1, 99.9]  # index3で大きな下ヒゲ
    df = _make_df(closes, highs, lows)
    cfg = TripleBarrierConfig(
        take_profit_mult=1.0, stop_loss_mult=1.0, time_barrier_bars=5,
        volatility_indicator="atr", volatility_period=2,
    )
    out = label_triple_barrier(df, cfg)
    row = out.iloc[2]
    assert row["label"] == Label.SELL.value
    assert row["barrier_touched"] == ExitReason.STOP_LOSS.value


def test_labels_are_separate_from_features() -> None:
    """ラベルDataFrameはOHLCVと別物（特徴量に未来が混入しない構造）。"""
    df = _make_df([100, 101, 102, 103, 104, 105, 106])
    out = label_triple_barrier(df, _fixed_vol_cfg())
    # 返り値はラベル系の列のみで、OHLCV列をそのまま晒さない
    assert "label" in out.columns
    assert set(["open", "high", "volume"]).isdisjoint(out.columns)
