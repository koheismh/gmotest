"""MTF結合パイプラインのテスト（Property 2: 先読み防止）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mltrading.core.types import Timeframe
from mltrading.features.pipeline import GeneratorSpec, build_mtf_features


def _ohlcv(start: str, periods: int, freq: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    close = 100 + np.cumsum(rng.normal(0, 1, periods))
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.abs(rng.normal(1, 0.1, periods)),
        },
        index=idx,
    )


def test_mtf_join_no_lookahead() -> None:
    """15分足の値が確定前に1分足へ漏れないこと。

    1分足の時刻 τ には「τ より前に確定した」15分足の値のみが付くこと。
    15分足 open_time=00:00 のバーは 00:15 に確定する。
    したがって 00:00〜00:14 の1分足には、それより前（00:00確定=23:45開始足など）の
    値が付き、00:00開始の15分足の値が付くのは 00:15 以降。
    """
    base = _ohlcv("2024-01-01 00:00", periods=60, freq="1min", seed=1)
    ctx = _ohlcv("2024-01-01 00:00", periods=4, freq="15min", seed=2)

    feats = build_mtf_features(
        base_ohlcv=base,
        base_timeframe=Timeframe("1min"),
        base_specs=[GeneratorSpec("ema", {"periods": [3]})],
        context={Timeframe("15min"): ctx},
        context_specs=[GeneratorSpec("ema", {"periods": [2]})],
    )

    col = "ema_2_15min"
    assert col in feats.columns

    # 00:00開始の15分足は 00:15 に確定。00:00〜00:14 にはこの足の値は付かない。
    # ctx の ema_2 は2本目(00:15開始足)から値を持つので、最初に非NaNになるのは
    # 00:15開始足の確定時刻 00:30 以降。
    val_at_0014 = feats.loc["2024-01-01 00:14", col]
    val_at_0030 = feats.loc["2024-01-01 00:30", col]

    # 00:30 時点では 00:15開始足(00:30確定)の ema_2 が利用可能
    ctx_ema = ctx["close"].ewm(span=2, adjust=False, min_periods=2).mean()
    expected_0030 = ctx_ema.loc["2024-01-01 00:15"]
    assert val_at_0030 == expected_0030

    # 00:14 時点で参照できるのは 00:00確定足以前 → ctx[00:00]開始足は未確定なので
    # ema_2(min_periods=2) は値を持たず NaN
    assert pd.isna(val_at_0014)


def test_mtf_value_changes_only_at_confirmation_boundary() -> None:
    """context足の値は確定時刻の境界でのみ切り替わる。"""
    base = _ohlcv("2024-01-01 00:00", periods=45, freq="1min", seed=3)
    ctx = _ohlcv("2024-01-01 00:00", periods=3, freq="15min", seed=4)

    feats = build_mtf_features(
        base_ohlcv=base,
        base_timeframe=Timeframe("1min"),
        base_specs=[],
        context={Timeframe("15min"): ctx},
        context_specs=[GeneratorSpec("sma", {"periods": [1]})],
    )
    col = "sma_1_15min"
    # 00:15開始足(00:30確定)の close
    expected = ctx["close"].loc["2024-01-01 00:15"]
    # 00:29 ではまだ前の足の値、00:30 で切り替わる
    assert feats.loc["2024-01-01 00:30", col] == expected
    assert feats.loc["2024-01-01 00:29", col] != expected or pd.isna(
        feats.loc["2024-01-01 00:29", col]
    )
