"""マルチタイムフレーム特徴量パイプライン。

base足（例: 1min）に対し、context足（例: 15min）の特徴量を
as-of backward join で結合する。重要なのは「上位足は確定後にのみ
下位足から参照可能」という制約（Property 2, 要件3.2）。

実装方針:
  - 各時間足で特徴量を生成（確定済みOHLCVのみ参照）。
  - context足の特徴量には「バー確定時刻 = open_time + 時間足の長さ」を
    付与し、その確定時刻を結合キーとして base足へ as-of(backward) 結合する。
  - これにより、base足の時刻 τ には「τ 以前に確定した」context足の値のみが
    結合され、先読みが起きない。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from mltrading.core.logging import get_logger
from mltrading.core.types import OHLCV_INDEX_NAME, Timeframe
from mltrading.features.base import build_generator
from mltrading.features import builtin as _builtin  # noqa: F401  (登録のため)


@dataclass
class GeneratorSpec:
    """特徴量ジェネレータの指定。"""

    name: str
    params: dict


def generate_for_timeframe(
    ohlcv: pd.DataFrame, specs: list[GeneratorSpec]
) -> pd.DataFrame:
    """1つの時間足のOHLCVに対し、指定ジェネレータ群の特徴量を生成して結合する。"""
    if not specs:
        return pd.DataFrame(index=ohlcv.index)
    frames = []
    for spec in specs:
        gen = build_generator(spec.name, spec.params)
        frames.append(gen.generate(ohlcv))
    out = pd.concat(frames, axis=1)
    return out


def _bar_close_time(index: pd.DatetimeIndex, timeframe: Timeframe) -> pd.DatetimeIndex:
    """バーの確定時刻（= open_time + 時間足の長さ）。"""
    return index + pd.Timedelta(minutes=timeframe.minutes)


def build_mtf_features(
    *,
    base_ohlcv: pd.DataFrame,
    base_timeframe: Timeframe,
    base_specs: list[GeneratorSpec],
    context: dict[Timeframe, pd.DataFrame],
    context_specs: list[GeneratorSpec],
) -> pd.DataFrame:
    """マルチタイムフレーム特徴量を構築する。

    Parameters:
      base_ohlcv: base足のOHLCV（index=open_time, UTC）
      base_timeframe: base足の時間足
      base_specs: base足に適用する特徴量ジェネレータ
      context: {context時間足: そのOHLCV}
      context_specs: context足に適用する特徴量ジェネレータ

    Returns:
      base足のindexを持つ特徴量DataFrame。context特徴量は接尾辞付き。
    """
    log = get_logger("build-features")

    # base足の特徴量
    base_feats = generate_for_timeframe(base_ohlcv, base_specs)
    base_feats = base_feats.sort_index()

    result = base_feats
    base_keyed = pd.DataFrame(index=base_feats.index)
    base_keyed["_join_time"] = base_feats.index

    for ctx_tf, ctx_ohlcv in context.items():
        ctx_feats = generate_for_timeframe(ctx_ohlcv, context_specs)
        ctx_feats = ctx_feats.sort_index()
        # context足の確定時刻を結合キーにする（先読み防止の肝）
        close_time = _bar_close_time(ctx_feats.index, ctx_tf)
        ctx_keyed = ctx_feats.copy()
        ctx_keyed["_avail_time"] = close_time
        ctx_keyed = ctx_keyed.sort_values("_avail_time")
        # 列名に時間足の接尾辞を付与
        rename = {
            c: f"{c}_{ctx_tf.value}" for c in ctx_feats.columns if c != "_avail_time"
        }
        ctx_keyed = ctx_keyed.rename(columns=rename)

        merged = pd.merge_asof(
            base_keyed.sort_values("_join_time"),
            ctx_keyed,
            left_on="_join_time",
            right_on="_avail_time",
            direction="backward",
        )
        merged.index = base_keyed.index
        ctx_cols = [c for c in merged.columns if c not in ("_join_time", "_avail_time")]
        result = result.join(merged[ctx_cols])
        log.info(
            "merged context timeframe",
            extra={"context_timeframe": ctx_tf.value, "columns": len(ctx_cols)},
        )

    result.index.name = OHLCV_INDEX_NAME
    return result.sort_index()
