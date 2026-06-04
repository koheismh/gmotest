# ML Trading Platform (Phase 1)

GMOコインの仮想通貨を対象とした、機械学習による自動売買ロジックを
**効率的に開発・実験・検証**するためのプラットフォーム。

実運用（自動発注・監視ダッシュボード）は Phase 2 として別プロジェクトで開発する。
本フェーズのゴールは「データ取得 → 特徴量生成 → 学習 → バックテスト → 評価」の
パイプライン全体が、再現性高く・バグなく・安定して動作する状態を作ることである。

## 特徴

- **再現性重視のバックテスト**: 取引コスト・スリッページを必ず反映し、約定は次足始値、
  先読みバイアス・データリークを防止。
- **プラグイン拡張**: 特徴量・MLアルゴリズムをファイル追加 + 設定の名前指定で差し替え可能。
- **設定駆動 + CLI**: 単一のYAMLとサブコマンドで実験を制御。AIエージェントによる自律的な
  実験イテレーションに適した構成。
- **実験管理**: MLflow にML指標・取引指標・合否判定を記録。

## 必要環境

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/)（パッケージ管理）

## クイックスタート

```bash
# 1. リポジトリのクローン
git clone https://github.com/koheismh/gmotest.git
cd gmotest

# 2. Phase 1（ML実験プラットフォーム）のセットアップ
uv sync --extra dev

# 3. 動作確認
uv run mltrading version
uv run pytest

# 4. Phase 2（自動売買システム）のセットアップ
cd trading-system
uv sync
cd ..
```

### Phase 1 を使う

```bash
# パイプライン全体を実行（データはリポジトリに同梱済み）
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml --skip-fetch

# 設定の検証のみ
uv run mltrading validate-config --config configs/experiments/btcjpy_baseline.yaml
```

### Phase 2 を使う

```bash
cd trading-system

# トレーダー起動（モック発注）
uv run trader --config config.yaml

# ダッシュボード起動（別ターミナル）
uv run streamlit run trading_system/dashboard.py -- --state ./state/trader_state.json
```

## 使い方（CLI）

```bash
# バージョン確認
uv run mltrading version

# 設定の検証（不正なら非ゼロ終了）
uv run mltrading validate-config --config configs/experiments/btcjpy_baseline.yaml

# データ取得（GMO公開API・増分更新）
uv run mltrading fetch-data --config configs/experiments/btcjpy_baseline.yaml

# クレンジング → 特徴量 → ラベリング（個別実行も可能）
uv run mltrading clean-data    --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading build-features --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading label          --config configs/experiments/btcjpy_baseline.yaml

# パイプライン全体を通し実行（取得→特徴量→学習→バックテスト→評価→合否判定）
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml

# 取得済みデータで再実行（取得をスキップ）
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml --skip-fetch
```

`run-all` は合否ゲートが pass なら終了コード0、fail なら3を返すので、CIや
AIエージェントの自律ループから機械的に判定できる。

### サブコマンド一覧

| コマンド | 役割 |
|---|---|
| `fetch-data` | GMO公開APIからローソク足を取得・増分更新（Parquet保存） |
| `clean-data` | 欠損・異常の検出と処理、品質サマリ出力 |
| `build-features` | マルチタイムフレーム特徴量生成 |
| `label` | トリプルバリア法によるラベリング |
| `run-all` | 取得→特徴量→学習→バックテスト→評価→合否判定を通し実行 |
| `validate-config` | 設定ファイルの検証 |

## 設定ファイル

`configs/default.yaml` が全パラメータの基準値。実験ごとに
`configs/experiments/*.yaml` で差分だけを上書きする（ディープマージ）。
未知のキーや範囲外の値は実行前に検証され、分かりやすいエラーで停止する。

主な設定項目: 対象通貨ペア・時間足・期間、特徴量ジェネレータ、トリプルバリアの
倍率・時間バリア、ウォークフォワードの窓幅、モデル名とハイパーパラメータ、
取引コスト（手数料・スリッページ・レバレッジ手数料）、合否しきい値。

## プラグインの追加方法

### 特徴量を追加する

1. `src/mltrading/features/builtin/` に新しいファイルを作り、`FeatureGenerator` を継承して
   `@feature_registry.register("名前")` を付ける。
2. `configs/*.yaml` の `features.generators` にその名前を追加する。

```python
from mltrading.features.base import FeatureGenerator, feature_registry

@feature_registry.register("my_feature")
class MyFeature(FeatureGenerator):
    name = "my_feature"
    def generate(self, df):
        # 確定済みOHLCVのみ参照すること（先読み禁止）
        ...
```

### MLアルゴリズムを追加する

1. `src/mltrading/models/builtin/` に `ModelAdapter` を継承したクラスを作り、
   `@model_registry.register("名前")` を付ける（fit/predict_proba/save/load を実装）。
2. `configs/*.yaml` の `model.name` をその名前に変える。

## 実験管理（MLflow）

実験条件・ML指標・取引指標・合否判定は MLflow に記録される（`mlflow.tracking_uri`、
既定 `./mlruns`）。実験を比較するには:

```bash
uv run mlflow ui --backend-store-uri ./mlruns
```

## Phase 2 への受け渡し

Phase 1 の学習結果を Phase 2 がリアルタイムで利用するための設計。

### 成果物バンドル

学習完了時に `artifacts/<bundle_id>/` に自動生成される成果物バンドルは:

- **モデル**: LightGBM など、学習時の全パラメータ
- **前処理パラメータ**: 標準化（StandardScaler）の mean/std
- **特徴量設定**: 使用したジェネレータ名とパラメータ、生成順序
- **ラベリング設定**: トリプルバリアの倍率・時間バリア本数
- **メタデータ**: シンボル・時間足・学習期間・モデル名・クラス順

バンドルは学習環境に依存せず、自己完結している。

### 推論インターフェース

Phase 2 は `mltrading.artifacts.inference.InferenceEngine` を介してバンドルを読み込み、
学習時と同一の前処理・特徴量生成で予測を得る。

```python
# Phase 2 側の利用コード
engine = InferenceEngine.from_path("artifacts/BTC_JPY_lightgbm_20260603")
features = engine.build_features(base_ohlcv, context_ohlcv)  # 特徴量再現
prediction = engine.predict_features(features)  # シグナル(-1,0,1)取得
```

これにより、バックテスト時と同一の入力→予測がリアルタイムでも保証される。

## Phase 2: 自動売買システム

Phase 1 の学習結果（バンドル）を活用したリアルタイム自動売買システム。

### データ連携フロー

```
Phase 1 (オフライン学習)                 Phase 2 (リアルタイム実行)
├── データ取得 (GMO API)                   ├── リアルタイムポーリング (GMO API)
├── 特徴量生成 (テクニカル指標)            ├── 同一特徴量生成 (バンドルの設定で)
├── ラベリング (トリプルバリア)           │
├── 学習 (LightGBM)                       ├── モデル推論 (バンドル読み込み)
├── バックテスト                          │
├── 評価・合否判定                        ├── シグナル→発注 (モック/Live)
└── 成果物バンドル出力                    └── ダッシュボード監視
```

### 保証事項

- **再現性**: Phase 1 バックテストの予測ロジックと Phase 2 リアルタイム推論が完全一致
- **一貫性**: 同じ特徴量ジェネレータ・同じ前処理・同じ閾値判断
- **拡張性**: 新しい特徴量・モデルを Phase 1 で開発 → バンドルに自動格納 → Phase 2 で即利用

### クイックスタート

```bash
cd trading-system
uv sync

# トレーダー起動（モック発注）
uv run trader --config config.yaml

# ダッシュボード（別ターミナル）
uv run streamlit run trading_system/dashboard.py -- --state ./state/trader_state.json
```

詳細は [`trading-system/README.md`](trading-system/README.md) を参照。

## ディレクトリ構成

```
src/mltrading/      # アプリ本体
  config/           # 設定スキーマ・ローダ
  core/             # 共通型・レジストリ・ログ・シード
  data/             # 取得・保存・クレンジング
  features/         # 特徴量（builtin/ に組込み）
  labeling/         # トリプルバリア
  models/           # モデルアダプタ（builtin/ に組込み）+ 前処理
  validation/       # ウォークフォワード
  backtest/         # 約定・建玉・エンジン
  evaluation/       # 指標・レポート・ゲート
  tracking/         # MLflow
  artifacts/        # 成果物バンドル・推論I/F
  pipeline/         # オーケストレータ
configs/            # default.yaml + experiments/
data/               # 生成データ（gitignore）
artifacts/          # モデルバンドル（gitignore）
mlruns/             # MLflow（gitignore）
reports/            # 評価レポート（gitignore）
tests/              # テスト
```

## 開発

```bash
# テスト実行
uv run pytest
```

## 仕様（Spec）

要件・設計・タスクは `.kiro/specs/ml-trading-platform/` に置かれている。

- `requirements.md` — EARS形式の要件
- `design.md` — アーキテクチャと正当性プロパティ
- `tasks.md` — 実装タスクと依存グラフ


## Kiro への引き継ぎ（新しいチャットを始める場合）

コンテキストが大きくなって新しいチャットに移る場合、以下のプロンプトを投げてください。
Steering と Spec から設計・方針は自動復元されるため、「今どこにいて、次に何をしたいか」だけ伝えれば十分です。

### テンプレート

```
このプロジェクトはGMOコインの仮想通貨自動売買ロジックをMLで開発する実験プラットフォーム（Phase 1）です。
Specとsteeringを読んで現状を把握してください。

現在の状況:
- （ここに最新の状況を箇条書き）

次にやること:
- （ここに次のアクションを書く）

configs/experiments/ 配下に過去の探索設定があります。
```

### 記入例

```
このプロジェクトはGMOコインの仮想通貨自動売買ロジックをMLで開発する実験プラットフォーム（Phase 1）です。
Specとsteeringを読んで現状を把握してください。

現在の状況:
- （以下の「現在の状況メモ」を貼り付ける）

次にやること:
- （ここに次のアクションを書く）

configs/experiments/ 配下に過去の探索設定があります。
```

### 現在の状況メモ（2026-06-04 時点）

以下を次回チャットの「現在の状況」にそのまま貼り付けてください。

```
- パイプライン全体は実装済み、テスト109個がgreen
- 2年分の実データ（2023-06-01〜2025-05-31、BTC_JPY、15分足/1時間足）をキャッシュ済み
- 20以上の戦略バリエーションを検証済み（configs/experiments/ に全設定あり）

■ 検証済みアプローチと結果:
  1. 1分足ベース → ノイズで勝率低い。15分足に変更して改善。
  2. 基本テクニカル指標のみ → 全特徴量追加（出来高、リターンラグ、時間帯、ADX等）でAUC 0.51→0.60に改善
  3. アンサンブル（3モデル合議）→ DD 11.3%→8.5%に改善
  4. バリア設定調整（対称/非対称、時間バリア延長、損切り拡大）→ 大きな効果なし
  5. トレーリングストップ → 損益比改善するが勝率低下、トータルでは改善せず
  6. イベント駆動型（ATR急拡大/出来高急増時のみ）→ 「動いた後」になり逆効果
  7. トレンド検出ラベリング（方向ではなく方向性の有無を予測）→ BTCは常にATR×数倍動くのでラベルが偏り、効果なし
  8. 時間帯フィルタ（ロンドン/NYオープン除外）→ DD改善するが黒字には届かず

■ 最良結果（v11: アンサンブル + 全特徴量 + 15分/1時間足）:
  勝率51.3%, 損益比0.54, DD 8.5%, 累積リターン -8.0%, AUC 0.60

■ 結論:
  テクニカル指標 + LightGBM で「方向を予測してエントリー」するアプローチでは、
  保守的なバックテスト条件下で黒字に到達できなかった。
  プラットフォームは正常に機能しており、戦略の問題。

■ 次の方向性の候補（未着手）:
  - 外部データ追加（ファンディングレート、他市場相関、オンチェーン）
  - ルールベース戦略 + MLフィルタのハイブリッド
  - Phase 2（自動発注 + ダッシュボード）に進み、少額実運用で知見を得る
  - 強化学習など根本的に異なるML手法
```

### なぜこれで動くか

- `.kiro/steering/` にプロジェクト方針・コマンド体系・規約がある（新チャットで自動参照される）
- `.kiro/specs/ml-trading-platform/` に要件・設計・タスクがある
- コード構造は `src/mltrading/` 配下で自明
- 過去の実験設定は `configs/experiments/` に YAML で残っている
