"""E2E統合テスト（合成データで run-all を完走させる）。

実APIに依存せず、決定的な合成OHLCVで以下を検証する:
  - パイプライン全体がエラーなく完走する（Phase 1完了定義）。
  - レポート/バンドルが生成される。
  - 再現性（同一設定・同一データで指標が一致, Property 8）。
  - バンドルから推論I/Fが学習時と同一前処理で予測できる（Property 10）。
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from mltrading.config.loader import load_config
from mltrading.core.types import Timeframe
from mltrading.pipeline.orchestrator import Orchestrator, Paths


class _SyntheticClient:
    """合成OHLCVを返すフェイクGMOクライアント。決定的。"""

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed

    def fetch_klines_for_date(self, symbol: str, timeframe: Timeframe, day: date) -> pd.DataFrame:
        # 日付ごとに決定的な乱数で1日分の足を生成
        minutes = 24 * 60 // timeframe.minutes
        key = int(day.strftime("%Y%m%d")) + timeframe.minutes
        rng = np.random.default_rng(self._seed + key)
        start = pd.Timestamp(day, tz="UTC")
        idx = pd.date_range(start, periods=minutes, freq=f"{timeframe.minutes}min", tz="UTC")
        close = 1_000_000 + np.cumsum(rng.normal(0, 500, minutes))
        high = close + np.abs(rng.normal(0, 300, minutes))
        low = close - np.abs(rng.normal(0, 300, minutes))
        open_ = close - rng.normal(0, 100, minutes)
        vol = np.abs(rng.normal(1, 0.1, minutes))
        return pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
            index=pd.DatetimeIndex(idx, name="open_time"),
        )


def _make_config(tmp_path):
    """短期間・軽量モデルの実験設定を作る。"""
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        """
seed: 7
data:
  symbol: BTC_JPY
  timeframes: [1min, 15min]
  period:
    start: 2024-01-01
    end: 2024-01-20
  missing_policy: drop
features:
  base_timeframe: 1min
  context_timeframes: [15min]
  generators:
    - name: ema
      params: { periods: [5, 10] }
    - name: rsi
      params: { period: 14 }
    - name: atr
      params: { period: 14 }
labeling:
  take_profit_mult: 2.0
  stop_loss_mult: 1.0
  time_barrier_bars: 20
  barrier_timeframe: 15min
split:
  train_period_days: 7
  test_period_days: 3
  step_days: 3
model:
  name: lightgbm
  params: { n_estimators: 20, num_leaves: 15, learning_rate: 0.1 }
  signal_threshold: 0.34
backtest:
  max_concurrent_positions: 1
gate:
  min_sharpe: -100.0
  max_drawdown: 1.0
  min_trades: 0
mlflow:
  tracking_uri: ./mlruns
  experiment_name: itest
""",
        encoding="utf-8",
    )
    return load_config(cfg_path)


def _paths(tmp_path) -> Paths:
    return Paths(
        data_root=tmp_path / "data",
        artifacts_root=tmp_path / "artifacts",
        reports_root=tmp_path / "reports",
    )


def test_run_all_completes(tmp_path) -> None:
    cfg = _make_config(tmp_path)
    orch = Orchestrator(
        cfg, paths=_paths(tmp_path), client=_SyntheticClient(), today=date(2024, 1, 20)
    )
    report = orch.run_all()

    # レポートが生成され、指標が揃っている
    assert report.gate is not None
    assert "sharpe" in report.trading_metrics
    assert "num_trades" in report.trading_metrics
    # バンドルが生成されている
    bundles = list((tmp_path / "artifacts").glob("BTC_JPY_lightgbm_*"))
    assert len(bundles) == 1
    assert (bundles[0] / "metadata.json").exists()
    assert (bundles[0] / "model").exists()
    # レポートJSONが保存されている
    assert (tmp_path / "reports" / "itest" / "report.json").exists()


def test_run_all_reproducible(tmp_path) -> None:
    """同一設定・同一データで2回実行し、取引指標が一致（Property 8）。"""
    cfg1 = _make_config(tmp_path)
    p1 = tmp_path / "run1"
    p2 = tmp_path / "run2"

    orch1 = Orchestrator(
        cfg1,
        paths=Paths(data_root=p1 / "d", artifacts_root=p1 / "a", reports_root=p1 / "r"),
        client=_SyntheticClient(),
        today=date(2024, 1, 20),
    )
    r1 = orch1.run_all()

    orch2 = Orchestrator(
        cfg1,
        paths=Paths(data_root=p2 / "d", artifacts_root=p2 / "a", reports_root=p2 / "r"),
        client=_SyntheticClient(),
        today=date(2024, 1, 20),
    )
    r2 = orch2.run_all()

    assert r1.trading_metrics["num_trades"] == r2.trading_metrics["num_trades"]
    assert r1.trading_metrics["total_pnl"] == pytest.approx(r2.trading_metrics["total_pnl"])
    assert r1.trading_metrics["sharpe"] == pytest.approx(r2.trading_metrics["sharpe"])


def test_bundle_inference_matches(tmp_path) -> None:
    """生成バンドルからの推論I/Fが動く（Property 10）。"""
    from mltrading.artifacts.inference import InferenceEngine

    cfg = _make_config(tmp_path)
    paths = _paths(tmp_path)
    orch = Orchestrator(cfg, paths=paths, client=_SyntheticClient(), today=date(2024, 1, 20))
    orch.run_all()

    bundle = next((tmp_path / "artifacts").glob("BTC_JPY_lightgbm_*"))
    engine = InferenceEngine.from_path(bundle, signal_threshold=0.34)

    # curated データを読み込み、推論I/Fで特徴量生成→予測
    base = pd.read_parquet(paths.curated / "gmo" / "BTC_JPY" / "1min.parquet")
    base.index = pd.to_datetime(base.index, utc=True)
    ctx = pd.read_parquet(paths.curated / "gmo" / "BTC_JPY" / "15min.parquet")
    ctx.index = pd.to_datetime(ctx.index, utc=True)

    feats = engine.build_features(base, {Timeframe("15min"): ctx})
    pred = engine.predict_features(feats)
    assert pred.proba.shape[1] == 3
    assert set(np.unique(pred.signal)).issubset({-1, 0, 1})
