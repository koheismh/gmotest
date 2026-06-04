"""設定ファイルのスキーマ定義（Pydantic）。

すべての実験は単一の設定ファイルで制御する。未知キーは禁止（extra=forbid）し、
範囲・列挙を検証することで、不正な設定を実行前に弾く（要件10.2/10.3, Property 9）。
"""

from __future__ import annotations

from datetime import date

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator, BeforeValidator

from mltrading.core.types import Timeframe


def _validate_timeframe(v: object) -> Timeframe:
    """Pydantic 用の Timeframe バリデータ。"""
    if isinstance(v, Timeframe):
        return v
    return Timeframe(str(v))


# Pydantic が YAML 文字列を Timeframe に変換するための注釈型
TF = Annotated[Timeframe, BeforeValidator(_validate_timeframe)]


class _Strict(BaseModel):
    """未知キーを禁止する基底モデル。"""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class PeriodConfig(_Strict):
    """データ期間。lookback_days か (start, end) のいずれかを使う。"""

    lookback_days: int | None = Field(default=730, gt=0)
    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def _check(self) -> "PeriodConfig":
        if self.start is not None and self.end is not None:
            if self.start >= self.end:
                raise ValueError("period.start は period.end より前である必要があります")
            return self
        if self.start is not None or self.end is not None:
            raise ValueError("period.start と period.end は両方指定するか、両方省略してください")
        if self.lookback_days is None:
            raise ValueError("period は lookback_days か (start, end) のいずれかが必要です")
        return self


class DataConfig(_Strict):
    exchange: str = "gmo"
    symbol: str = "BTC_JPY"
    timeframes: list[TF] = Field(default_factory=lambda: [Timeframe("1min"), Timeframe("15min")])
    period: PeriodConfig = Field(default_factory=PeriodConfig)
    missing_policy: str = Field(default="drop", pattern="^(drop|fill)$")

    @model_validator(mode="after")
    def _check_timeframes(self) -> "DataConfig":
        if not self.timeframes:
            raise ValueError("data.timeframes は1つ以上必要です")
        if len(set(self.timeframes)) != len(self.timeframes):
            raise ValueError("data.timeframes に重複があります")
        return self


class GeneratorConfig(_Strict):
    """特徴量ジェネレータの指定（レジストリ名 + パラメータ）。"""

    name: str
    params: dict = Field(default_factory=dict)


class FeaturesConfig(_Strict):
    base_timeframe: TF = Timeframe("1min")
    context_timeframes: list[TF] = Field(default_factory=lambda: [Timeframe("15min")])
    generators: list[GeneratorConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "FeaturesConfig":
        if self.base_timeframe in self.context_timeframes:
            raise ValueError("features.base_timeframe は context_timeframes に含めないでください")
        return self


class VolatilityConfig(_Strict):
    indicator: str = Field(default="atr", pattern="^(atr|std)$")
    period: int = Field(default=14, gt=0)


class LabelingConfig(_Strict):
    method: str = Field(default="triple_barrier", pattern="^(triple_barrier|trend_detection)$")
    volatility: VolatilityConfig = Field(default_factory=VolatilityConfig)
    take_profit_mult: float = Field(default=2.0, gt=0)
    stop_loss_mult: float = Field(default=1.0, gt=0)
    time_barrier_bars: int = Field(default=20, gt=0)
    barrier_timeframe: TF = Timeframe("15min")
    # trend_detection 用
    lookahead_bars: int = Field(default=60, gt=0)
    trend_threshold_mult: float = Field(default=2.0, gt=0)


class TriggerConfig(_Strict):
    """イベントトリガーの設定。"""

    enabled: bool = True
    atr_short_period: int = Field(default=7, gt=0)
    atr_long_period: int = Field(default=28, gt=0)
    atr_ratio_threshold: float = Field(default=1.5, gt=0)
    volume_ma_period: int = Field(default=20, gt=0)
    volume_ratio_threshold: float = Field(default=2.0, gt=0)


class SplitConfig(_Strict):
    method: str = Field(default="walk_forward", pattern="^(walk_forward)$")
    train_period_days: int = Field(default=180, gt=0)
    test_period_days: int = Field(default=30, gt=0)
    step_days: int = Field(default=30, gt=0)


class PreprocessingConfig(_Strict):
    scaler: str = Field(default="standard", pattern="^(standard|none)$")


class ModelConfig(_Strict):
    name: str = "lightgbm"
    params: dict = Field(default_factory=dict)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    # エントリー判断のしきい値（+1/-1クラス確率がこれを超えたらエントリー）
    signal_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    # アンサンブル: 複数パラメータ設定（指定時は params の代わりにこちらを使用）
    ensemble: list[dict] | None = None


class BacktestConfig(_Strict):
    taker_fee_rate: float = Field(default=0.0009, ge=0.0)
    slippage_rate: float = Field(default=0.0005, ge=0.0)
    leverage: float = Field(default=1.0, gt=0)
    leverage_fee_daily: float = Field(default=0.0004, ge=0.0)
    max_concurrent_positions: int = Field(default=1, gt=0)
    allow_long: bool = True
    allow_short: bool = True
    initial_equity: float = Field(default=1_000_000.0, gt=0)
    position_size: float = Field(default=0.01, gt=0)  # BTC単位
    # トレーリングストップ（ATR倍率で指定。0 = 無効）
    trailing_stop_atr_mult: float = Field(default=0.0, ge=0.0)
    # エントリー禁止時間帯（UTC, 0-23のリスト。空=制限なし）
    blocked_hours_utc: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "BacktestConfig":
        if not self.allow_long and not self.allow_short:
            raise ValueError("backtest.allow_long と allow_short の両方が False です")
        return self


class GateConfig(_Strict):
    min_sharpe: float = 0.5
    max_drawdown: float = Field(default=0.25, gt=0.0, le=1.0)
    min_trades: int = Field(default=30, ge=0)


class MlflowConfig(_Strict):
    tracking_uri: str = "./mlruns"
    experiment_name: str = "default"


class Config(_Strict):
    """ルート設定。"""

    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    trigger: TriggerConfig = Field(default_factory=TriggerConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)

    @model_validator(mode="after")
    def _cross_checks(self) -> "Config":
        # ラベリングのバリア時間足は取得対象に含まれていること
        if self.labeling.barrier_timeframe not in self.data.timeframes:
            raise ValueError(
                "labeling.barrier_timeframe は data.timeframes に含まれている必要があります"
            )
        # 特徴量の base / context 時間足も取得対象に含まれていること
        for tf in [self.features.base_timeframe, *self.features.context_timeframes]:
            if tf not in self.data.timeframes:
                raise ValueError(
                    f"features の時間足 {tf.value} は data.timeframes に含まれている必要があります"
                )
        return self
