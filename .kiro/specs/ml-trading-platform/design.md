# Design Document

## Overview

ML Trading Platform（Phase 1）は、GMOコインの仮想通貨を対象に、機械学習による自動売買ロジックを開発・実験・検証するためのPythonプラットフォームである。中核となる設計思想は次の3つ。

1. **直線的で再現可能なパイプライン** — `fetch → clean → features → label → split → train → backtest → evaluate → gate` の各ステージを独立コンポーネントとし、各ステージの入出力をParquet/JSON等の中間成果物として永続化する。これにより途中ステージからの再実行・キャッシュ・デバッグが容易になる。
2. **プラグインレジストリによる拡張性** — 特徴量・MLアルゴリズム・（任意で）ラベリングや約定戦略をレジストリに登録し、設定ファイル上の名前文字列で動的に解決する。新規ロジックは「ファイル追加 + 設定の名前指定」だけで有効化でき、AIエージェントによる自律的な探索に適する。
3. **設定ファイル駆動 + CLI** — すべての実験は単一の設定ファイル（YAML）とサブコマンド型CLIで制御する。実行結果・指標はMLflowと構造化レポートに出力し、エージェントが機械的に解釈してイテレーションを回せる。

本ドキュメントは、データ取得可能範囲やレート制限など一部「要調査」項目（後述）を含む。これらはタスク初期の調査で確定させる前提で、設計上は設定値・抽象境界として吸収する。

### 設計上の重要原則（バックテストの信頼性）
- **先読み防止の一元管理**: ラベリングは「未来を見て良い」唯一の場所。特徴量とバックテストの意思決定は「その時点までの確定情報」しか参照しない。約定は常に「シグナル足の次足始値」。
- **データリーク防止**: スケーラ/正規化は学習窓のみで fit。ウォークフォワードの各フォールドで前処理を再fitする。
- **時系列整合**: マルチタイムフレーム結合は上位足の確定後の値のみを下位足へ前方結合（as-of join, 過去方向）。

## Architecture

### システム全体構成

```mermaid
flowchart TD
    CFG[設定ファイル<br/>config.yaml] --> CLI[CLI<br/>サブコマンド]
    CLI --> ORCH[Pipeline Orchestrator]

    subgraph Pipeline
        FETCH[1. DataFetcher<br/>GMO公開API] --> RAW[(raw OHLCV<br/>Parquet)]
        RAW --> CLEAN[2. DataCleaner<br/>欠損/異常処理]
        CLEAN --> CURATED[(curated OHLCV<br/>Parquet)]
        CURATED --> FEAT[3. FeaturePipeline<br/>MTF特徴量]
        FEAT --> FDS[(feature dataset<br/>Parquet)]
        CURATED --> LABEL[4. TripleBarrierLabeler]
        FDS --> LABEL
        LABEL --> LDS[(labeled dataset<br/>Parquet)]
        LDS --> SPLIT[5. WalkForwardSplitter]
        SPLIT --> TRAIN[6. Trainer<br/>plugin model]
        TRAIN --> ART[(model artifact<br/>bundle)]
        ART --> BT[7. BacktestEngine]
        CURATED --> BT
        BT --> TRADES[(trades + equity<br/>Parquet)]
        TRADES --> EVAL[8. Evaluator<br/>ML+取引指標]
        EVAL --> GATE[9. QualityGate<br/>pass/fail]
    end

    ORCH --> Pipeline
    TRAIN -.log.-> MLF[(MLflow<br/>Tracking)]
    EVAL -.log.-> MLF
    GATE -.log.-> MLF
    GATE --> REPORT[構造化レポート<br/>JSON + 終了コード]
    ART --> CONTRACT[Phase 2向け<br/>成果物バンドル]
```

### レイヤリングとパッケージ構成

```
ml-trading-platform/
├── pyproject.toml                 # uv管理。依存・エントリポイント定義
├── uv.lock
├── README.md
├── .gitignore
├── .env.example                   # 将来のAPIキー等（値は含めない）
├── configs/
│   ├── default.yaml               # 既定値（全パラメータの基準）
│   └── experiments/
│       └── btcjpy_baseline.yaml   # 実験ごとの上書き設定
├── src/
│   └── mltrading/
│       ├── __init__.py
│       ├── cli.py                 # サブコマンド型CLIエントリポイント
│       ├── config/
│       │   ├── schema.py          # Pydantic設定スキーマ + バリデーション
│       │   └── loader.py          # default + 上書きのマージ/ロード
│       ├── core/
│       │   ├── registry.py        # 汎用プラグインレジストリ
│       │   ├── types.py           # 共通型（Bar, Timeframe, Side, Label 等）
│       │   ├── logging.py         # 構造化ログ
│       │   └── seed.py            # 乱数シード一元管理
│       ├── data/
│       │   ├── gmo_client.py      # GMO公開APIクライアント（レート制限/再試行）
│       │   ├── fetcher.py         # 期間分割取得・増分更新
│       │   ├── store.py           # Parquet読み書き（パーティション規約）
│       │   └── cleaner.py         # 欠損/異常検出・処理
│       ├── features/
│       │   ├── base.py            # FeatureGenerator 抽象基底
│       │   ├── pipeline.py        # MTF結合（as-of join）+ 実行
│       │   └── builtin/           # 組込み特徴量（指標ごとにファイル）
│       │       ├── trend.py       # SMA/EMA/MACD 等
│       │       ├── momentum.py    # RSI/Stoch 等
│       │       └── volatility.py  # ATR/BBands 等
│       ├── labeling/
│       │   └── triple_barrier.py  # ボラ連動トリプルバリア
│       ├── models/
│       │   ├── base.py            # ModelAdapter 抽象基底（fit/predict_proba/save/load）
│       │   ├── preprocessing.py   # スケーラ等（fitは学習窓のみ）
│       │   └── builtin/
│       │       ├── lightgbm_model.py
│       │       └── mlp_model.py   # ニューラルネット系
│       ├── validation/
│       │   └── walk_forward.py    # ウォークフォワード分割
│       ├── backtest/
│       │   ├── engine.py          # イベント駆動バックテスト
│       │   ├── execution.py       # 約定モデル（次足始値）+ コスト
│       │   └── portfolio.py       # 建玉・ポジション管理
│       ├── evaluation/
│       │   ├── metrics_ml.py      # 精度/AUC/適合率/再現率
│       │   ├── metrics_trading.py # シャープ/最大DD/勝率/損益比
│       │   ├── report.py          # 統合レポート生成
│       │   └── gate.py            # 合否ゲート
│       ├── tracking/
│       │   └── mlflow_logger.py   # MLflow記録（条件・指標・成果物リンク）
│       ├── artifacts/
│       │   ├── bundle.py          # Phase2向け成果物バンドル（保存/メタdata）
│       │   └── inference.py       # 推論I/F（前処理内包・契約）
│       └── pipeline/
│           └── orchestrator.py    # ステージ実行・依存解決・キャッシュ
├── data/                          # 生成物（gitignore）
│   ├── raw/  curated/  features/  labeled/
├── artifacts/                     # モデルバンドル（gitignore）
├── mlruns/                        # MLflow（gitignore）
├── reports/                       # 評価/合否レポート（gitignore）
└── tests/
```

### 設計判断（なぜこの構成か）

| 論点 | 採用案 | 理由 / 代替案 |
|---|---|---|
| パイプライン形態 | ステージごとに中間Parquetを永続化する直線パイプライン | 途中再実行・キャッシュ・デバッグが容易。代替の「全てメモリ内一括」は再現性検証や部分再実行に不利 |
| 拡張機構 | 文字列キーのプラグインレジストリ + デコレータ登録 | 設定ファイルの名前指定だけで切替でき、エージェント駆動に最適。代替のif分岐は拡張のたびに本体改修が必要 |
| 設定管理 | Pydanticスキーマ + default/上書きマージ | 実行前バリデーションで不正設定を弾ける（要件10.3）。型安全 |
| バックテスト | 自作イベント駆動エンジン | 約定/コスト/建玉/トリプルバリア決済を厳密制御（要件7）。既存ライブラリは前提の上書きが難しい |
| 約定前提 | シグナル足の次足始値で約定 | 先読み防止（要件7.1）。実運用の遅延に近い保守的前提 |
| MTF結合 | as-of backward join（上位足は確定後のみ） | 先読みバイアス防止（要件3.2） |
| 前処理fit | 学習窓のみでfit、フォールド毎に再fit | データリーク防止（要件5.4, 6） |

## Components and Interfaces

### 1. 設定（config）

単一のYAMLでパイプライン全体を制御する。`default.yaml` を基準に実験用YAMLで部分上書きする。Pydanticでスキーマ検証する。

```yaml
# configs/experiments/btcjpy_baseline.yaml (抜粋イメージ)
seed: 42
data:
  exchange: gmo
  symbol: BTC_JPY            # 拡張可能
  timeframes: [1min, 15min]
  period:
    lookback_days: 730       # デフォルト2年。古い期間検証時はここを変更
    # 明示指定も可: start: 2022-01-01 / end: 2024-01-01
  missing_policy: drop        # drop | fill
features:
  base_timeframe: 1min
  context_timeframes: [15min]
  generators:                 # レジストリ名で指定（順序＝適用順）
    - name: ema
      params: { periods: [9, 21, 50] }
    - name: rsi
      params: { period: 14 }
    - name: atr
      params: { period: 14 }
labeling:
  method: triple_barrier
  volatility: { indicator: atr, period: 14 }
  take_profit_mult: 2.0
  stop_loss_mult: 1.0
  time_barrier_bars: 20       # 15分足換算
  barrier_timeframe: 15min
split:
  method: walk_forward
  train_period_days: 180
  test_period_days: 30
  step_days: 30
model:
  name: lightgbm              # レジストリ名で切替（mlp 等）
  params: { num_leaves: 63, learning_rate: 0.05, n_estimators: 400 }
  preprocessing: { scaler: standard }
backtest:
  taker_fee_rate: 0.0009      # 要調査で確定（保守的初期値）
  slippage_rate: 0.0005
  leverage: 1.0
  leverage_fee_daily: 0.0004  # 建玉手数料（要調査）
  max_concurrent_positions: 1
  allow_long: true
  allow_short: true
gate:
  min_sharpe: 0.5
  max_drawdown: 0.25          # 25%以内
  min_trades: 30              # 統計的に意味を持つ最低取引数
mlflow:
  tracking_uri: ./mlruns
  experiment_name: btcjpy_baseline
```

検証規則（要件10.3）: 未知キー禁止（`extra=forbid`）、`take_profit_mult>0`、`max_drawdown∈(0,1]`、`timeframes` は対応値のみ、など。

### 2. GMO APIクライアント / DataFetcher

GMOコイン公開APIのKLine（ローソク足）エンドポイントを用いる。**調査結果（タスク2.1で確定済み, 公式APIドキュメント https://api.coin.z.com/docs/en/ より）**:

- エンドポイント: `GET https://api.coin.z.com/public/v1/klines`、パラメータ `symbol` / `interval` / `date`（すべて必須）。
- `interval` は `1min 5min 10min 15min 30min 1hour 4hour 8hour 12hour 1day 1week 1month`。本プロジェクトは `1min` / `15min` を使用。
- `date` 形式: 1min〜1hour は `YYYYMMDD`（**1日分を1リクエストで返す**）、4hour以上は `YYYY`。したがって 1min/15min は**日次でループ取得**する必要がある。
- 取得可能な最古日: **2021-04-15**（1min/15min の `YYYYMMDD` 指定はこれ以降）。よって「直近2年」は取得可能だが、それより古い検証は2021-04-15が下限。
- データ更新タイミング: JST 6:00 に更新。
- レスポンス: `openTime`（unixミリ秒, 文字列）, `open/high/low/close/volume`（文字列）、開始時刻の昇順。
- レート制限: 公開REST APIの数値上限は公式に明記されていない（WebSocket/Privateのみ明記）。過負荷時の自動制限の記述があるため、**保守的に約1 req/s + バックオフ**で運用する。
- 手数料: `GET /public/v1/symbols` の `takerFee`/`makerFee` で取得可能。BTC_JPY はレバレッジ（証拠金）取引銘柄で、約定手数料に加え建玉のロールオーバー手数料（日次, 約0.04%/日）が発生する想定。バックテストの `leverage_fee_daily` 初期値0.0004はこれに対応。

インターフェース（抽象）:

```python
class ExchangeClient(Protocol):
    def fetch_klines(self, symbol: str, timeframe: Timeframe,
                     start: datetime, end: datetime) -> pd.DataFrame: ...
    # 戻り: columns = [open_time, open, high, low, close, volume]（UTC基準, tz-aware）

class GmoPublicClient:
    # レート制限: トークンバケットで間隔制御。429/5xxは指数バックオフ再試行。
    # 取得は提供単位（例: 日次）にチャンク分割して内部でループ。
```

DataFetcher は要求期間を提供単位にチャンク化し、`store` の既存データと突き合わせて未取得分のみ取得（増分更新, 要件1.6）。取得範囲が提供最古を超える場合は警告し、可能範囲に丸める（要件1.4）。

ストア規約: `data/raw/{exchange}/{symbol}/{timeframe}/year=YYYY/month=MM.parquet`。タイムスタンプはUTCで統一。

### 3. DataCleaner

- 連続性検証: 期待されるバー間隔（timeframeから算出）で欠損タイムスタンプを検出。
- 欠損方針: `drop`（その足を欠損として残し下流で除外）/ `fill`（前方補完 + volume=0 マーク）。
- 異常検出: `low<=0`、`high<low`、`open/close`が`[low,high]`外、出来高ゼロの連続。
- 出力: curated Parquet + 品質サマリ（JSON: 欠損数/異常数/方針）（要件2.4）。

### 4. 特徴量パイプライン（プラグイン）

```python
class FeatureGenerator(ABC):
    name: str
    @abstractmethod
    def generate(self, df: pd.DataFrame, params: dict) -> pd.DataFrame:
        """確定済みOHLCVのみ参照。新規列を返す（時刻indexは保持）。"""

# 登録
@feature_registry.register("rsi")
class RSIFeature(FeatureGenerator): ...
```

MTF結合（`pipeline.py`）: base足（1min）に対し、context足（15min）の特徴量を **as-of backward join** で結合。上位足バーは「確定時刻（バー終端）」以降にのみ参照可能とする。これにより15分足の値が確定前に1分足へ漏れない（要件3.2）。出力は feature dataset Parquet（要件3.4）。

### 5. トリプルバリア・ラベラー

```python
class TripleBarrierLabeler:
    def label(self, ohlcv: pd.DataFrame, cfg: LabelingConfig) -> pd.DataFrame:
        # 各時点 t について:
        #   vol_t = ATR(period) などのボラティリティ
        #   upper = close_t + tp_mult * vol_t
        #   lower = close_t - sl_mult * vol_t
        #   horizon = t + time_barrier_bars（barrier_timeframe基準）
        #   t+1..horizon の高値/安値が upper/lower のどちらに先に触れるか判定
        #   upper先 -> +1, lower先 -> -1, どちらも未達 -> 0
        # 戻り: label, barrier_touched, holding_bars, ret_at_exit
```

ラベリングは未来参照が正当な唯一の箇所。特徴量データセットとは時刻indexで結合し、特徴量（過去のみ）とラベル（未来評価）を明確に分離（要件4.6）。

### 6. モデルアダプタ（プラグイン）と前処理

```python
class ModelAdapter(ABC):
    name: str
    @abstractmethod
    def fit(self, X, y, params: dict, seed: int) -> None: ...
    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:  # shape (n, n_classes) for {-1,0,+1}
        ...
    @abstractmethod
    def save(self, path: Path) -> None: ...
    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "ModelAdapter": ...

@model_registry.register("lightgbm")
class LightGBMModel(ModelAdapter): ...
@model_registry.register("mlp")
class MLPModel(ModelAdapter): ...
```

`preprocessing.py` は学習窓のみで `fit`、検証/バックテストでは `transform` のみ（要件5.4）。スケーラもモデルと共にバンドル保存。3クラス {-1,0,+1} 分類とし、エントリー判断は「+1 または -1 クラスの確率がしきい値超」で行う（しきい値も設定化可能）。

### 7. ウォークフォワード分割

```python
class WalkForwardSplitter:
    def split(self, index: pd.DatetimeIndex, cfg) -> Iterator[Fold]:
        # train_period_days で学習窓、test_period_days で検証窓、step_days でスライド
        # 各 Fold: (train_idx, test_idx) で train は test より厳密に過去
```

ランダム分割は提供しない（要件6.2）。各フォールドで前処理を再fitし、モデルを再学習 → 検証区間の予測を蓄積。

### 8. バックテストエンジン（イベント駆動）

```mermaid
sequenceDiagram
    participant L as Loop(各バー t)
    participant S as Signal(予測)
    participant PF as Portfolio
    participant EX as Execution

    L->>S: t時点の予測を取得（確定情報のみ）
    alt 新規シグナル且つ保有枠あり
        S->>EX: t+1始値で約定要求（コスト/スリッページ適用）
        EX->>PF: ポジション建玉（long/short）
    else 同方向シグナル且つ既に保有
        Note over PF: 無視（ピラミッディングしない）
    end
    L->>PF: 保有ポジションのバリア到達判定（high/low）
    alt 利確/損切り/時間バリア到達
        PF->>EX: バリア価格で決済（コスト適用）
        EX->>PF: 損益確定・枠解放
    end
    PF->>L: エクイティ更新
```

- 約定: シグナル足 t の次足 t+1 の始値（要件7.1）。コスト = `taker_fee + slippage`（往復）+ レバレッジ建玉手数料（保有日数換算）。
- 建玉管理（`portfolio.py`）: `max_concurrent_positions` を尊重。空きが無ければ新規シグナルは見送り（要件7.6）。同方向の重複はピラミッディング禁止で無視（要件7.4）。
- 決済: トリプルバリア（利確/損切り/時間）に到達した足で、対応価格にて決済（要件7.5）。バリア価格はラベリングと同一ロジックで再現。
- 出力: trades（時刻/方向/価格/数量/コスト/損益）と equity curve を Parquet（要件7.7）。

### 9. 評価とゲート

- ML指標（`metrics_ml.py`）: accuracy, AUC（One-vs-Rest）, precision/recall（クラス別）。
- 取引指標（`metrics_trading.py`）: シャープレシオ（無リスク金利0、年率化はバー頻度から換算）、最大ドローダウン、勝率、損益比（平均利益/平均損失）、累積リターン、取引回数。
- レポート（`report.py`）: 上記を統合したJSON + 人間可読サマリ（`reports/<run>/report.json`）。
- ゲート（`gate.py`）: しきい値（min_sharpe, max_drawdown, min_trades 等）で pass/fail を判定。判定根拠（各指標値 vs しきい値）を含め出力。CLIは fail 時に非ゼロ終了コードを返す（要件9.4）。

### 10. MLflowトラッキング

`mlflow_logger.py` が以下を記録: params（設定ファイル展開値、特徴量リスト、モデル名、データ期間、seed）、metrics（ML/取引指標、ゲート結果）、artifacts（レポートJSON、モデルバンドルへの参照/パス）。`tracking_uri` はローカル `./mlruns`。run_id をモデルバンドルのメタデータに記録し相互追跡（要件11.5）。

### 11. Phase 2向け成果物バンドル（契約）

```
artifacts/<bundle_id>/
├── model/                  # ModelAdapter.save 出力
├── scaler/                 # 前処理パラメータ
├── feature_config.yaml     # 特徴量生成設定（再現に必要な全情報）
├── labeling_config.yaml    # バリア設定
└── metadata.json           # 下記スキーマ
```

```json
// metadata.json
{
  "bundle_id": "btcjpy_lgbm_20260601_001",
  "schema_version": "1.0",
  "symbol": "BTC_JPY",
  "timeframes": ["1min", "15min"],
  "features": ["ema_9","ema_21","rsi_14","atr_14"],
  "model": {"name": "lightgbm", "params": {}},
  "train_period": {"start": "2024-01-01", "end": "2025-12-31"},
  "created_at": "2026-06-01T00:00:00Z",
  "mlflow_run_id": "....",
  "classes": [-1, 0, 1]
}
```

推論I/F（`inference.py`）: 学習時と同一の特徴量生成・前処理を内包し、`predict(ohlcv_window) -> {side, proba}` を返す。特徴量生成・前処理モジュールはPhase 2でも import 可能な独立構成とし（要件12.4）、将来は共有パッケージとして抽出できる境界に置く。

### 12. CLI

`pyproject.toml` の `[project.scripts]` に `mltrading = "mltrading.cli:main"` を定義。`uv run mltrading <subcommand> --config <path>` 形式。

| サブコマンド | 役割 |
|---|---|
| `fetch-data` | GMOから取得・増分更新・Parquet保存 |
| `clean-data` | 欠損/異常処理・品質サマリ出力 |
| `build-features` | MTF特徴量生成 |
| `label` | トリプルバリア・ラベリング |
| `train` | ウォークフォワード学習 + MLflow記録 + バンドル保存 |
| `backtest` | バックテスト実行・trades/equity出力 |
| `evaluate` | 指標算出 + レポート + ゲート判定 |
| `run-all` | 上記を設定1つで通し実行（要件10.5） |

全コマンド共通: `--config` 必須、実行前にPydantic検証、構造化ログ出力、seed適用。

## Data Models

```python
# core/types.py
class Timeframe(str, Enum):
    M1 = "1min"; M15 = "15min"

class Side(int, Enum):
    LONG = 1; SHORT = -1

# OHLCV (DataFrame schema)
#   index: open_time (UTC, tz-aware, 昇順, 一意)
#   columns: open, high, low, close, volume (float64)

# Labeled dataset (DataFrame)
#   index: open_time
#   columns: <features...>, label(int in {-1,0,1}),
#            barrier_touched(str), holding_bars(int), ret_at_exit(float)

@dataclass
class Fold:
    train_idx: pd.DatetimeIndex
    test_idx: pd.DatetimeIndex

@dataclass
class Trade:
    entry_time: datetime; exit_time: datetime
    side: Side; entry_price: float; exit_price: float
    size: float; cost: float; pnl: float
    exit_reason: str  # take_profit | stop_loss | time_barrier

@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.Series   # index=time, value=equity
    config_snapshot: dict
```

## Error Handling

| 局面 | 方針 |
|---|---|
| 設定不正（未知キー/型/範囲外） | 実行前にPydanticで検証し、該当キーと理由を明示して即停止（要件10.3） |
| GMO APIレート超過/一時障害（429/5xx） | 指数バックオフ再試行（上限あり）。上限超で明示エラー |
| 取得範囲がAPI提供範囲外 | 警告ログ + 可能範囲に丸めて継続（要件1.4） |
| データ欠損/異常 | 設定方針（drop/fill）に従い処理し、サマリに記録（要件2） |
| 取引数が `min_trades` 未満 | ゲートを fail とし、統計的に信頼できない旨をレポートに明記 |
| 学習データにNaN/inf | 前処理で検出し、該当特徴量/行の扱いを設定（drop列/行）。リーク防止のためfillは学習窓統計のみ |
| 中間成果物の欠落（順序違反） | オーケストレータが依存ステージ未実行を検出し、必要ステージを示して停止 |

すべてのエラーは構造化ログ（JSON行: timestamp, stage, level, message, context）で出力し、エージェントが解釈できるようにする（要件10.4）。

## Testing Strategy

**ユニットテスト（pytest）— 信頼性の要となる箇所を重点的に**
- トリプルバリア: 既知の合成価格系列で +1/-1/0 と決済価格が期待通りか。
- 約定モデル: シグナル足 t に対し t+1 始値で約定し、コストが正しく差し引かれるか。先読みしていないこと。
- MTF結合: 15分足の値が確定前に1分足へ漏れないこと（境界時刻の検証）。
- ウォークフォワード: 全フォールドで train が test より過去であること。重複・リークが無いこと。
- 前処理: スケーラが学習窓のみで fit され、検証へ正しく transform 適用されること。
- 取引指標: 既知のequity/tradesに対しシャープ・最大DD・勝率・損益比が手計算と一致。
- ゲート: しきい値境界での pass/fail と終了コード。
- 設定検証: 未知キー/範囲外で適切に例外。
- レジストリ: 未登録名指定で分かりやすいエラー。組込みプラグインが登録される。

**統合テスト**
- 小さな合成データセット（数日分）で `run-all` がエラーなく完走し、レポート/バンドル/MLflow記録が生成されること（要件のPhase 1完了定義に直結）。
- バンドルを読み込み、推論I/Fが学習時と同一前処理で予測を返すこと（Phase 2契約）。

**テストデータ方針**
- GMO APIはモック/録画レスポンスでテスト（実APIに依存しない）。合成OHLCVジェネレータを用意し、決定的（seed固定）に。

**未カバー（Phase 1では対象外）**
- 実発注・実約定の検証（Phase 2）。実運用レイテンシの厳密再現。

## Correctness Properties

バックテストの信頼性が本プロジェクトの根幹であるため、実装が常に満たすべき不変条件（プロパティ）を明示する。各プロパティはテストで検証する。

### Property 1: 約定の因果律（先読み禁止）
任意のシグナル足 `t` に対する約定時刻は必ず `t+1` 以降であり、約定価格は `t+1` の始値である。`t` 時点の意思決定が `t+1` 以降の情報を参照しないこと。
- 検証: 合成データで意図的に `t+1` 以降に急変を仕込み、約定価格が `t` の情報のみで決まることを確認。
- **Validates: Requirements 7.1**

### Property 2: マルチタイムフレーム結合の時間整合
1分足の任意時刻 `τ` に結合される15分足特徴量は、`τ` 以前に**確定済み**（バー終端 ≤ τ）の15分足バーから計算されたものに限る。確定前の上位足が下位足に漏れない。
- 検証: 15分足の境界時刻（例: 09:15:00）直前直後で、結合される上位足バーが切り替わるタイミングを検証。
- **Validates: Requirements 3.2**

### Property 3: 前処理のリーク禁止
スケーラ等の前処理パラメータは各ウォークフォワード・フォールドの学習窓のみで `fit` され、検証窓・バックテスト区間には `transform` のみが適用される。検証/将来データの統計が学習に混入しない。
- 検証: フォールドごとにスケーラの統計量が学習窓のみから算出されることを確認。
- **Validates: Requirements 5.4**

### Property 4: ウォークフォワードの時間順序
すべてのフォールドにおいて `max(train_idx) < min(test_idx)` が成立する。学習区間は検証区間より厳密に過去であり、両者は重複しない。
- 検証: 全フォールドで時刻順序と非重複をアサート。
- **Validates: Requirements 6.1, 6.2, 6.4**

### Property 5: ラベルとバリア決済の一貫性
バックテストの決済価格・決済理由（take_profit/stop_loss/time_barrier）は、トリプルバリア・ラベラーと同一のバリア算出ロジックで再現される。ラベリングとバックテストの間でバリア定義が乖離しない。
- 検証: 同一系列に対しラベラーの想定決済とバックテストの決済が一致することを確認。
- **Validates: Requirements 4.1, 7.5**

### Property 6: 建玉制約の不変条件
任意時点で同時保有ポジション数は `max_concurrent_positions` を超えない。保有中の同方向シグナルはピラミッディングを発生させない（ポジション数が増えない）。
- 検証: 多数の同方向連続シグナルでポジション数が上限を超えないことを確認。
- **Validates: Requirements 7.4, 7.6**

### Property 7: 取引コストの単調性
取引コスト（手数料 + スリッページ + レバレッジ手数料）を増やすと、同一シグナル列に対する最終エクイティは単調に減少（または同値）する。コストが損益に必ず反映される。
- 検証: コスト率0と正値で最終エクイティを比較し、正値の方が小さいことを確認。
- **Validates: Requirements 7.2**

### Property 8: 再現性（決定性）
同一の設定ファイル・同一の入力データ・同一シードで実験を再実行すると、ML指標・取引指標・ゲート判定が完全に一致する。
- 検証: `run-all` を2回実行し、レポートJSONの数値が一致することを確認。
- **Validates: Requirements 5.3, 11.4**

### Property 9: 設定検証の健全性
未知キー・型不正・範囲外の値を含む設定は、いかなるステージも副作用（ファイル生成・API呼び出し）を起こす前に検出され停止する。
- 検証: 不正設定で実行し、中間成果物が生成されないこと・分かりやすいエラーが出ることを確認。
- **Validates: Requirements 10.3**

### Property 10: 成果物バンドルの自己完結性
保存された成果物バンドルは、学習時と同一の特徴量生成・前処理を内包し、バンドル単体（学習環境への依存なし）で推論を再現できる。学習時の予測と推論I/Fの予測が一致する。
- 検証: バンドルを別プロセスで読み込み、同一入力に対する予測が学習時と一致することを確認。
- **Validates: Requirements 12.1, 12.3, 12.4**
