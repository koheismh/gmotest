"""パイプラインオーケストレーション。

設定を受け取り、各ステージ（fetch → clean → features → label → train →
backtest → evaluate → gate）を実行する。中間成果物は Parquet 等で永続化し、
依存ステージ未実行時は明確なエラーで停止する（要件10.5）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mltrading.artifacts.bundle import BundleMetadata, save_bundle
from mltrading.backtest.engine import BacktestParams, run_backtest, trades_to_frame
from mltrading.backtest.execution import CostModel
from mltrading.config.schema import Config
from mltrading.core.logging import get_logger
from mltrading.core.seed import set_seed
from mltrading.core.types import Timeframe
from mltrading.data.cleaner import clean_ohlcv
from mltrading.data.fetcher import DataFetcher, resolve_period
from mltrading.data.gmo_client import GmoPublicClient, utc_now
from mltrading.data.store import OhlcvStore
from mltrading.evaluation.gate import GateThresholds, evaluate_gate
from mltrading.evaluation.metrics_ml import ml_metrics
from mltrading.evaluation.metrics_trading import trading_metrics
from mltrading.evaluation.report import EvaluationReport
from mltrading.features.pipeline import GeneratorSpec, build_mtf_features
from mltrading.features.trigger import TriggerConfig as _TriggerCfg, detect_triggers
from mltrading.labeling.triple_barrier import (
    TripleBarrierConfig,
    compute_volatility,
    label_triple_barrier,
)
from mltrading.labeling.trend_detection import (
    TrendDetectionConfig,
    label_trend_detection,
)
from mltrading.models.base import CLASSES, build_model
from mltrading.models import builtin as _model_builtin  # noqa: F401  (登録)
from mltrading.models.preprocessing import Scaler
from mltrading.validation.walk_forward import WalkForwardConfig, walk_forward_split


@dataclass
class Paths:
    """生成物のルートパス。"""

    data_root: Path = Path("data")
    artifacts_root: Path = Path("artifacts")
    reports_root: Path = Path("reports")

    @property
    def raw(self) -> Path:
        return self.data_root / "raw"

    @property
    def curated(self) -> Path:
        return self.data_root / "curated"

    @property
    def features(self) -> Path:
        return self.data_root / "features"

    @property
    def labeled(self) -> Path:
        return self.data_root / "labeled"


class StageError(RuntimeError):
    """依存ステージ未実行など、パイプラインの順序エラー。"""


class Orchestrator:
    """設定駆動のパイプライン実行。"""

    def __init__(
        self,
        config: Config,
        *,
        paths: Paths | None = None,
        client: GmoPublicClient | None = None,
        today: date | None = None,
    ) -> None:
        self.cfg = config
        self.paths = paths or Paths()
        self._client = client
        self._today = today or utc_now().date()
        self._log = get_logger("pipeline")
        set_seed(config.seed)

    # ---- 内部ヘルパ ----
    def _specs(self) -> list[GeneratorSpec]:
        return [GeneratorSpec(g.name, g.params) for g in self.cfg.features.generators]

    def _curated_path(self, timeframe: Timeframe) -> Path:
        d = self.cfg.data
        return self.paths.curated / d.exchange / d.symbol / f"{timeframe.value}.parquet"

    def _features_path(self) -> Path:
        d = self.cfg.data
        return self.paths.features / d.exchange / d.symbol / "features.parquet"

    def _labeled_path(self) -> Path:
        d = self.cfg.data
        return self.paths.labeled / d.exchange / d.symbol / "labeled.parquet"

    # ---- ステージ 1: fetch ----
    def fetch_data(self) -> dict[str, int]:
        if self._client is None:
            raise StageError("fetch_data には GmoPublicClient が必要です")
        store = OhlcvStore(root=self.paths.raw)
        fetcher = DataFetcher(self._client, store, exchange=self.cfg.data.exchange)
        start, end = resolve_period(
            lookback_days=self.cfg.data.period.lookback_days,
            start=self.cfg.data.period.start,
            end=self.cfg.data.period.end,
            today=self._today,
        )
        result: dict[str, int] = {}
        for tf in self.cfg.data.timeframes:
            report = fetcher.fetch_range(
                symbol=self.cfg.data.symbol, timeframe=tf, start=start, end=end
            )
            result[tf.value] = report.rows_added
        return result

    # ---- ステージ 2: clean ----
    def clean_data(self) -> dict[str, dict]:
        store = OhlcvStore(root=self.paths.raw)
        summaries: dict[str, dict] = {}
        for tf in self.cfg.data.timeframes:
            raw = store.load(
                exchange=self.cfg.data.exchange, symbol=self.cfg.data.symbol, timeframe=tf
            )
            if raw.empty:
                raise StageError(
                    f"raw データが見つかりません（timeframe={tf.value}）。先に fetch-data を実行してください"
                )
            clean, summary = clean_ohlcv(raw, timeframe=tf, missing_policy=self.cfg.data.missing_policy)
            out = self._curated_path(tf)
            out.parent.mkdir(parents=True, exist_ok=True)
            clean.to_parquet(out)
            summaries[tf.value] = summary.to_dict()
        return summaries

    def _load_curated(self, timeframe: Timeframe) -> pd.DataFrame:
        path = self._curated_path(timeframe)
        if not path.exists():
            raise StageError(
                f"curated データが見つかりません（{path}）。先に clean-data を実行してください"
            )
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index, utc=True)
        return df

    # ---- ステージ 3: features ----
    def build_features(self) -> Path:
        base_tf = self.cfg.features.base_timeframe
        base = self._load_curated(base_tf)
        context = {tf: self._load_curated(tf) for tf in self.cfg.features.context_timeframes}
        feats = build_mtf_features(
            base_ohlcv=base,
            base_timeframe=base_tf,
            base_specs=self._specs(),
            context=context,
            context_specs=self._specs(),
        )
        out = self._features_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(out)
        return out

    # ---- ステージ 4: label ----
    def label(self) -> Path:
        base_tf = self.cfg.features.base_timeframe
        base = self._load_curated(base_tf)

        if self.cfg.labeling.method == "trend_detection":
            td_cfg = TrendDetectionConfig(
                lookahead_bars=self.cfg.labeling.lookahead_bars,
                volatility_period=self.cfg.labeling.volatility.period,
                trend_threshold_mult=self.cfg.labeling.trend_threshold_mult,
            )
            labels = label_trend_detection(base, td_cfg)
        else:
            lab_cfg = TripleBarrierConfig(
                take_profit_mult=self.cfg.labeling.take_profit_mult,
                stop_loss_mult=self.cfg.labeling.stop_loss_mult,
                time_barrier_bars=self.cfg.labeling.time_barrier_bars,
                volatility_indicator=self.cfg.labeling.volatility.indicator,
                volatility_period=self.cfg.labeling.volatility.period,
            )
            labels = label_triple_barrier(base, lab_cfg)

        out = self._labeled_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        labels.to_parquet(out)
        return out

    def _load_dataset(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """特徴量・ラベル・base OHLCV を読み込み、共通indexで揃える。"""
        fpath = self._features_path()
        lpath = self._labeled_path()
        if not fpath.exists():
            raise StageError("特徴量が見つかりません。先に build-features を実行してください")
        if not lpath.exists():
            raise StageError("ラベルが見つかりません。先に label を実行してください")
        feats = pd.read_parquet(fpath)
        feats.index = pd.to_datetime(feats.index, utc=True)
        labels = pd.read_parquet(lpath)
        labels.index = pd.to_datetime(labels.index, utc=True)
        base = self._load_curated(self.cfg.features.base_timeframe)
        return feats, labels, base

    def _trigger_mask(self, base: pd.DataFrame) -> pd.Series:
        """トリガー発火時点のマスクを返す。"""
        tcfg = _TriggerCfg(
            atr_short_period=self.cfg.trigger.atr_short_period,
            atr_long_period=self.cfg.trigger.atr_long_period,
            atr_ratio_threshold=self.cfg.trigger.atr_ratio_threshold,
            volume_ma_period=self.cfg.trigger.volume_ma_period,
            volume_ratio_threshold=self.cfg.trigger.volume_ratio_threshold,
            enabled=self.cfg.trigger.enabled,
        )
        return detect_triggers(base, tcfg)

    # ---- ステージ 5: train（ウォークフォワード、OOS予測を返す） ----
    def _get_model_configs(self) -> list[dict]:
        """アンサンブル設定があればそれを返し、なければ単一パラメータのリストを返す。"""
        if self.cfg.model.ensemble:
            return list(self.cfg.model.ensemble)
        return [self.cfg.model.params]

    def train(self) -> dict:
        feats, labels, _base = self._load_dataset()
        feature_cols = list(feats.columns)

        # トリガー発火時点のみを対象にする
        trigger_mask = self._trigger_mask(_base)
        triggered_idx = trigger_mask[trigger_mask].index

        # 特徴量・ラベルが揃う行のみ使用（トリガー発火時点に限定）
        joined = feats.join(labels[["label"]], how="inner").dropna(subset=feature_cols + ["label"])
        joined = joined.loc[joined.index.isin(triggered_idx)]
        joined = joined.sort_index()
        if joined.empty:
            raise StageError("学習可能なデータがありません（トリガー発火時点が少なすぎるか、特徴量/ラベルが空）")

        # trend_detection は 2クラス {0, 1}
        is_trend_mode = self.cfg.labeling.method == "trend_detection"
        active_classes = (0, 1) if is_trend_mode else CLASSES

        self._log.info(
            "trigger filter applied",
            extra={"total_bars": len(feats), "triggered": len(triggered_idx), "usable": len(joined), "classes": list(active_classes)},
        )

        X_all = joined[feature_cols]
        y_all = joined["label"].astype(int)

        wf = WalkForwardConfig(
            train_period_days=self.cfg.split.train_period_days,
            test_period_days=self.cfg.split.test_period_days,
            step_days=self.cfg.split.step_days,
        )
        folds = walk_forward_split(joined.index, wf)
        model_configs = self._get_model_configs()
        n_models = len(model_configs)
        self._log.info(
            "training",
            extra={"n_folds": len(folds), "n_models": n_models, "ensemble": n_models > 1},
        )

        oos_proba: list[pd.DataFrame] = []
        for fold in folds:
            X_tr = X_all.loc[fold.train_idx].to_numpy(dtype=float)
            y_tr = y_all.loc[fold.train_idx].to_numpy(dtype=int)
            X_te = X_all.loc[fold.test_idx]

            scaler = Scaler(self.cfg.model.preprocessing.scaler).fit(X_tr)
            X_tr_scaled = scaler.transform(X_tr)
            X_te_scaled = scaler.transform(X_te.to_numpy(dtype=float))

            # アンサンブル: 複数モデルの確率を平均
            n_classes = len(active_classes)
            fold_proba = np.zeros((len(X_te), n_classes), dtype=float)
            for i, params in enumerate(model_configs):
                model = build_model(self.cfg.model.name, params)
                model.fit(X_tr_scaled, y_tr, seed=self.cfg.seed + i)
                raw_proba = model.predict_proba(X_te_scaled)
                # 2クラスモードでモデルが3列を返す場合、active_classesに対応する列だけ使う
                if raw_proba.shape[1] != n_classes:
                    # CLASSES=(-1,0,1)の中からactive_classesに該当する列を抽出
                    col_indices = [list(CLASSES).index(c) for c in active_classes if c in CLASSES]
                    if len(col_indices) == n_classes:
                        raw_proba = raw_proba[:, col_indices]
                    else:
                        raw_proba = raw_proba[:, :n_classes]
                fold_proba += raw_proba
            fold_proba /= n_models

            oos_proba.append(
                pd.DataFrame(fold_proba, index=X_te.index, columns=[f"p_{c}" for c in active_classes])
            )

        # 最終モデル: 全データで学習しバンドル保存（代表モデル=最初のパラメータ）
        final_scaler = Scaler(self.cfg.model.preprocessing.scaler).fit(X_all.to_numpy(dtype=float))
        final_model = build_model(self.cfg.model.name, model_configs[0])
        final_model.fit(final_scaler.transform(X_all.to_numpy(dtype=float)), y_all.to_numpy(dtype=int), seed=self.cfg.seed)

        oos = pd.concat(oos_proba).sort_index() if oos_proba else pd.DataFrame(
            columns=[f"p_{c}" for c in active_classes]
        )

        bundle_dir = self._save_bundle(final_model, final_scaler, feature_cols)
        return {
            "n_folds": len(folds),
            "oos_predictions": oos,
            "oos_labels": y_all.reindex(oos.index),
            "feature_columns": feature_cols,
            "bundle_dir": str(bundle_dir),
        }

    def _save_bundle(self, model, scaler, feature_cols: list[str]) -> Path:
        bundle_id = f"{self.cfg.data.symbol}_{self.cfg.model.name}_{self._today:%Y%m%d}"
        bundle_dir = self.paths.artifacts_root / bundle_id
        feature_config = {
            "base_timeframe": self.cfg.features.base_timeframe.value,
            "context_timeframes": [t.value for t in self.cfg.features.context_timeframes],
            "generators": [{"name": g.name, "params": g.params} for g in self.cfg.features.generators],
            "feature_columns": feature_cols,
        }
        labeling_config = {
            "take_profit_mult": self.cfg.labeling.take_profit_mult,
            "stop_loss_mult": self.cfg.labeling.stop_loss_mult,
            "time_barrier_bars": self.cfg.labeling.time_barrier_bars,
            "volatility": {
                "indicator": self.cfg.labeling.volatility.indicator,
                "period": self.cfg.labeling.volatility.period,
            },
        }
        start, end = resolve_period(
            lookback_days=self.cfg.data.period.lookback_days,
            start=self.cfg.data.period.start,
            end=self.cfg.data.period.end,
            today=self._today,
        )
        meta = BundleMetadata(
            bundle_id=bundle_id,
            symbol=self.cfg.data.symbol,
            timeframes=[t.value for t in self.cfg.data.timeframes],
            features=feature_cols,
            model_name=self.cfg.model.name,
            model_params=self.cfg.model.params,
            train_start=str(start),
            train_end=str(end),
        )
        return save_bundle(
            bundle_dir,
            model=model,
            scaler=scaler,
            feature_config=feature_config,
            labeling_config=labeling_config,
            metadata=meta,
        )

    # ---- ステージ 6: backtest ----
    def backtest(self, train_result: dict) -> dict:
        oos: pd.DataFrame = train_result["oos_predictions"]
        base = self._load_curated(self.cfg.features.base_timeframe)
        signals = self._proba_to_signal(oos)

        # トリガー発火時点のみシグナルを有効にする
        trigger_mask = self._trigger_mask(base)
        signals = signals.where(trigger_mask.reindex(signals.index, fill_value=False), other=0)

        # エントリー禁止時間帯フィルタ
        blocked = self.cfg.backtest.blocked_hours_utc
        if blocked:
            hour_mask = ~signals.index.hour.isin(blocked)
            signals = signals.where(hour_mask, other=0)

        lab_cfg = TripleBarrierConfig(
            take_profit_mult=self.cfg.labeling.take_profit_mult,
            stop_loss_mult=self.cfg.labeling.stop_loss_mult,
            time_barrier_bars=self.cfg.labeling.time_barrier_bars,
            volatility_indicator=self.cfg.labeling.volatility.indicator,
            volatility_period=self.cfg.labeling.volatility.period,
        )
        vol = compute_volatility(base, lab_cfg)

        cost = CostModel(
            taker_fee_rate=self.cfg.backtest.taker_fee_rate,
            slippage_rate=self.cfg.backtest.slippage_rate,
            leverage_fee_daily=self.cfg.backtest.leverage_fee_daily,
        )
        params = BacktestParams(
            take_profit_mult=self.cfg.labeling.take_profit_mult,
            stop_loss_mult=self.cfg.labeling.stop_loss_mult,
            time_barrier_bars=self.cfg.labeling.time_barrier_bars,
            max_concurrent_positions=self.cfg.backtest.max_concurrent_positions,
            allow_long=self.cfg.backtest.allow_long,
            allow_short=self.cfg.backtest.allow_short,
            initial_equity=self.cfg.backtest.initial_equity,
            bar_minutes=self.cfg.features.base_timeframe.minutes,
            position_size=self.cfg.backtest.position_size,
            trailing_stop_atr_mult=self.cfg.backtest.trailing_stop_atr_mult,
        )
        # OOS期間に限定してバックテスト
        if not oos.empty:
            base = base.loc[(base.index >= oos.index.min()) & (base.index <= oos.index.max())]
            vol = vol.reindex(base.index)
        result = run_backtest(
            ohlcv=base, signals=signals.reindex(base.index).fillna(0).astype(int),
            volatility=vol, cost_model=cost, params=params,
        )
        return {"result": result, "trades": trades_to_frame(result.trades)}

    def _proba_to_signal(self, oos: pd.DataFrame) -> pd.Series:
        if oos.empty:
            return pd.Series(dtype=int)

        if self.cfg.labeling.method == "trend_detection":
            return self._trend_proba_to_signal(oos)

        threshold = self.cfg.model.signal_threshold
        p_long = oos[f"p_{1}"]
        p_short = oos[f"p_{-1}"]
        sig = pd.Series(0, index=oos.index, dtype=int)
        sig[(p_long >= threshold) & (p_long >= p_short)] = 1
        sig[(p_short >= threshold) & (p_short > p_long)] = -1
        return sig

    def _trend_proba_to_signal(self, oos: pd.DataFrame) -> pd.Series:
        """トレンド検出モード: モデルが「トレンドあり」と判定 → EMA方向でlong/short。"""
        threshold = self.cfg.model.signal_threshold
        base = self._load_curated(self.cfg.features.base_timeframe)

        # EMAの向き（短期EMA > 長期EMA → 上昇トレンド）
        ema_fast = base["close"].ewm(span=9, adjust=False, min_periods=9).mean()
        ema_slow = base["close"].ewm(span=50, adjust=False, min_periods=50).mean()
        ema_direction = (ema_fast - ema_slow).reindex(oos.index)

        # モデルの「トレンドあり」確率
        p_trend = oos["p_1"] if "p_1" in oos.columns else oos.iloc[:, -1]
        sig = pd.Series(0, index=oos.index, dtype=int)

        trend_mask = p_trend >= threshold
        sig[trend_mask & (ema_direction > 0)] = 1   # ロング
        sig[trend_mask & (ema_direction <= 0)] = -1  # ショート
        return sig

    # ---- ステージ 7: evaluate + gate ----
    def evaluate(self, train_result: dict, backtest_result: dict) -> EvaluationReport:
        oos: pd.DataFrame = train_result["oos_predictions"]
        y: pd.Series = train_result["oos_labels"]

        ml: dict[str, float] = {}
        if not oos.empty and y is not None and len(y.dropna()) > 0:
            valid = y.dropna()
            proba = oos.loc[valid.index].to_numpy(dtype=float)
            ml = ml_metrics(valid.to_numpy(dtype=int), proba)

        result = backtest_result["result"]
        trades = backtest_result["trades"]
        tm = trading_metrics(
            trades, result.equity_curve, bar_minutes=self.cfg.features.base_timeframe.minutes
        )

        gate = evaluate_gate(
            tm,
            GateThresholds(
                min_sharpe=self.cfg.gate.min_sharpe,
                max_drawdown=self.cfg.gate.max_drawdown,
                min_trades=self.cfg.gate.min_trades,
            ),
        )
        report = EvaluationReport(
            ml_metrics=ml,
            trading_metrics=tm,
            gate=gate,
            config_snapshot={"symbol": self.cfg.data.symbol, "model": self.cfg.model.name},
        )
        return report

    # ---- run-all ----
    def run_all(self, *, skip_fetch: bool = False) -> EvaluationReport:
        if not skip_fetch:
            self.fetch_data()
        self.clean_data()
        self.build_features()
        self.label()
        train_result = self.train()
        bt = self.backtest(train_result)
        report = self.evaluate(train_result, bt)
        out = self.paths.reports_root / f"{self.cfg.mlflow.experiment_name}" / "report.json"
        report.save(out)
        self._log.info("run-all complete", extra={"gate_passed": report.gate.passed if report.gate else None})
        return report
