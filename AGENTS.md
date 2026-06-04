# ML Trading Platform — Agent Instructions

このファイルは OpenAI Codex が自動読み込みするシステムプロンプトです。
プロジェクト方針・コマンド体系・規約・現状をまとめています。

---

## Product Overview

ML Trading Platform — GMOコインの仮想通貨（初期対象: BTC/JPY）を対象とした、
機械学習による自動売買ロジックを開発・実験・検証するプラットフォーム。

**2フェーズ構成**:

### Phase 1: オフラインパイプライン
```
data fetch → cleaning → feature generation → labeling → training → backtest → evaluation → pass/fail gate
```
- 実験開発プラットフォーム
- バンドル（モデル + 設定）を出力

### Phase 2: リアルタイム自動売買システム (`trading-system/`)
- Phase 1 の学習結果（バンドル）を使用
- GMO APIポーリング → 推論 → 発注（モック/Live）→ ダッシュボード監視

---

## AIへの依頼とプロジェクト連携

ユーザーは以下のような依頼をします。**依頼の文脈でどちらのPhaseを指しているか判断してください**。

### Phase 1 への依頼例（実験プラットフォーム開発）

```
「新しい特徴量を追加したい」
「モデルパラメータを調整して実験して」
「labelingの設定を変えて再実行して」
「バックテストのスリッページ計算を修正して」
```

対応するコマンド:
```bash
# Phase 1 のCLI
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading build-features --config configs/experiments/explore_12.yaml
```

### Phase 2 への依頼例（リアルタイム自動売買）

```
「トレーダーを起動して」
「ダッシュボードの表示を改善して」
「発注ロジックにエントリー制限を追加して」
「状態ファイルのバックアップ機能を付けて」
```

対応するコマンド:
```bash
# Phase 2 のコマンド
cd trading-system
uv run trader --config config.yaml
uv run streamlit run trading_system/dashboard.py
```

### 相互依存に注意

- Phase 1 で **新しい特徴量・モデル・設定** を追加した場合 → Phase 2 は学習済みバンドルを自動的に使える（`InferenceEngine`がバンドルを読み込み同じロジックで推論）
- Phase 2 で **新しい発注ロジック・監視機能** を追加する場合 → Phase 1 の成果物には影響しない
- Phase 2 が参照するバンドルは `artifacts/BTC_JPY_lightgbm_20260603`（最新）または設定で指定

### Core Principles

- **再現性重視**: 取引コスト・スリッページ反映、次足始値で約定、先読みバイアス防止
- **プラグイン拡張**: ファイル追加 + 設定名指定で特徴量・モデルを追加（コア変更不要）
- **設定駆動 + CLI**: 単一YAML + サブコマンドで実験制御
- **機械判定可能**: `run-all` は gate pass → exit 0、fail → exit 3
- **実験管理**: MLflow に指標・判定を記録

---

## Tech Stack

- **Language:** Python >= 3.12
- **Package/Env manager:** uv（`pip` は使わない）
- **Build backend:** hatchling（`src/` layout, package = `src/mltrading`）
- **CLI:** Typer（entry point `mltrading = "mltrading.cli:app"`）
- **Config:** Pydantic v2
- **Data:** pandas >= 2.2, numpy, pyarrow (Parquet)
- **ML:** lightgbm, scikit-learn
- **Tracking:** mlflow
- **HTTP:** requests (GMO public API)
- **Testing:** pytest, pytest-cov

---

## Commands

```bash
# 依存インストール（dev含む）
uv sync --extra dev

# CLI実行
uv run mltrading version
uv run mltrading validate-config --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading fetch-data      --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading clean-data      --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading build-features  --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading label           --config configs/experiments/btcjpy_baseline.yaml

# パイプライン全体
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml --skip-fetch

# テスト
uv run pytest

# MLflow UI
uv run mlflow ui --backend-store-uri ./mlruns
```

### Exit Codes

- `0` — success / gate passed
- `1` — stage error (`StageError`)
- `2` — config error (`ConfigError`)
- `3` — `run-all` completed but gate **failed**

---

## Project Structure

### Phase 1: 実験プラットフォーム (`src/mltrading/`)
```
src/mltrading/        # アプリ本体
  cli.py              # Typer entry point
  config/             # Pydantic schema + loader/deep-merge
  core/               # 共通型, registry, logging, seed
  data/               # GMO client, fetcher, cleaner, Parquet store
  features/           # feature base + registry; builtin/ に組込みジェネレータ
  labeling/           # triple-barrier labeling
  models/             # model adapter base + registry; builtin/ に組込みモデル; preprocessing
  validation/         # walk-forward split
  backtest/           # execution, portfolio, engine
  evaluation/         # ML metrics, trading metrics, report, pass/fail gate
  tracking/           # MLflow logger
  artifacts/          # model bundle + inference I/F (Phase 2 handoff)
  pipeline/           # orchestrator
configs/              # default.yaml + experiments/*.yaml
tests/                # pytest (test_<module>.py)
data/ artifacts/ mlruns/ reports/   # 生成物 (gitignored)
```

### Phase 2: 自動売買システム (`trading-system/`)
```
trading-system/       # Phase 2 実運用システム
  config.yaml         # 設定ファイル（環境変数展開対応）
  pyproject.toml      # uvパッケージ（mltradingに依存）
  trading_system/
    config.py         # Pydantic設定スキーマ + YAMLローダ
    data_feed.py      # GMO APIポーリング、OHLCVバッファ管理
    signal_engine.py  # InferenceEngineラッパー → シグナル生成
    order_manager.py  # 発注I/F（MockOrderExecutor / LiveOrderExecutor）
    position.py       # ポジション管理、PnL計算
    state.py          # JSON永続化（ダッシュボード共有）
    trader.py         # メインループ（エントリーポイント）
    dashboard.py      # Streamlit リアルタイム監視UI
  state/              # トレーダー↔ダッシュボード共有状態ファイル
```

### 連携ポイント
- **成果物バンドル**: Phase 1 の `artifacts/<bundle_id>/` → Phase 2 の `config.yaml` で指定
- **推論**: Phase 1 の `mltrading.artifacts.inference.InferenceEngine` → Phase 2 の `signal_engine.py` で利用
- **型**: Phase 1 の `core/types.py` に定義された `Timeframe`, `Side`, `Label`, `OHLCV_COLUMNS` を Phase 2 がインポート

---

## Architecture Patterns

- **Pipeline orchestration:** `pipeline/orchestrator.py` が全ステージを接続。CLI はその薄いラッパー。
- **Plugin registry:** `@feature_registry.register("name")` / `@model_registry.register("name")` で自動登録。設定の文字列名で解決。
- **Shared types:** `core/types.py` に `Timeframe`, `Side`, `Label`, `ExitReason`, `Fold`, `Trade`, `BacktestResult`, OHLCV 契約。

---

## Conventions

- `from __future__ import annotations` を全モジュール先頭に。
- 型ヒントは modern style: `X | None`, `list[str]` etc.
- エラーは `ConfigError`, `StageError`, `RegistryError` を使う（bare exception 禁止）。
- ログは `mltrading.core.logging.get_logger` 経由。CLIは JSON で結果出力。
- `seed` config を設定・遵守して再現性を保つ。
- **コメント・docstring は日本語**で書く。
- OHLCV 契約: index = `open_time`, UTC tz-aware, sorted ascending, unique; columns = `open, high, low, close, volume`。
- `predict_proba` は shape `(n, 3)`, column order = `CLASSES = (-1, 0, 1)`。
- 先読み禁止: feature は確定済み OHLCV のみ参照。walk-forward の train < test。
- テストは `tests/test_<module>.py`。変更時はテストも追加・更新。
- プラグイン追加はファイル追加 + registry 登録が原則（コア変更を避ける）。

---

## Configuration

- `configs/default.yaml` — 全パラメータの基準値
- `configs/experiments/*.yaml` — 差分のみ（deep-merge で上書き）
- Pydantic で検証。未知キー・範囲外は実行前エラー。
- 新パラメータ追加時は YAML と `src/mltrading/config/schema.py` の両方を更新。

---

## Verification Steps (重要)

コード変更後は必ず以下を実行して確認すること:

1. `uv run pytest` — テストが全て green であること
2. `uv run mltrading validate-config --config configs/experiments/btcjpy_baseline.yaml` — 設定検証が通ること
3. 新しいパラメータを追加した場合は `configs/default.yaml` と `schema.py` の両方を更新

---

## Current Status (2026-06-04)

### Phase 1 状況
- パイプライン全体は実装済み、テスト109個が green
- 2年分の実データ（2023-06-01〜2025-05-31、BTC_JPY、15分足/1時間足）をキャッシュ済み
- 20以上の戦略バリエーションを検証済み（`configs/experiments/` に全設定あり）

#### 検証済みアプローチと結果
1. 1分足ベース → ノイズで勝率低い。15分足に変更して改善。
2. 基本テクニカル指標のみ → 全特徴量追加でAUC 0.51→0.60に改善
3. アンサンブル（3モデル合議）→ DD 11.3%→8.5%に改善
4. バリア設定調整 → 大きな効果なし
5. トレーリングストップ → 損益比改善するが勝率低下、トータル変わらず
6. イベント駆動型 → 「動いた後」になり逆効果
7. トレンド検出ラベリング → BTCは常にATR×数倍動くのでラベル偏り
8. 時間帯フィルタ → DD改善するが黒字には届かず

#### 最良結果 (v11: アンサンブル + 全特徴量 + 15分/1時間足)
勝率51.3%, 損益比0.54, DD 8.5%, 累積リターン -8.0%, AUC 0.60

#### 結論
テクニカル指標 + LightGBM で「方向予測→エントリー」アプローチでは、
保守的なバックテスト条件下で黒字に到達できなかった。プラットフォームは正常動作。

### Phase 2 状況（実装完了）
`trading-system/` ディレクトリに Phase 1 のバンドルを使用したリアルタイム自動売買システムが実装済み:

#### 主要コンポーネント
- **データフィード**: GMO公開APIポーリング、ウォームアップ、バッファ管理
- **シグナルエンジン**: `InferenceEngine` でバンドル読み込み、15分足確定ごとに推論
- **発注管理**: モック/Live切替可能（現状はモック、APIキー設定でLive化）
- **ポジション管理**: ポジション開閉、PnL計算、手数料考慮
- **状態管理**: JSON永続化（トレーダー↔ダッシュボード共有）
- **ダッシュボード**: Streamlit UI（シグナル履歴・ポジション・PnL推移・システム情報）

#### 設定ファイル
`trading-system/config.yaml` で動作制御:
- 使用バンドル: `../artifacts/BTC_JPY_lightgbm_20260603`
- ポーリング間隔: 60秒
- 発注モード: mock（モック）
- ダッシュボード: ポート8501

#### 起動方法
```bash
# Phase 2 トレーダー起動
cd trading-system
uv run trader --config config.yaml

# Phase 2 ダッシュボード（別ターミナル）
uv run streamlit run trading_system/dashboard.py -- --state ./state/trader_state.json
```

### 次の方向性候補（未着手）
- 外部データ追加（ファンディングレート、他市場相関、オンチェーン）
- ルールベース戦略 + MLフィルタのハイブリッド
- Phase 2 の Live モード化（GMO Private API接続）
- 強化学習など根本的に異なるML手法

---

## Specs & Design Documents

詳細な要件・設計・タスクは以下を参照:

- `.kiro/specs/ml-trading-platform/requirements.md` — EARS形式の要件
- `.kiro/specs/ml-trading-platform/design.md` — アーキテクチャと正当性プロパティ
- `.kiro/specs/ml-trading-platform/tasks.md` — 実装タスクと依存グラフ

---

## Network Access Note

このプロジェクトの `fetch-data` は GMO Coin 公開 API にアクセスする。
ネットワーク制限環境では `--skip-fetch` を使い、キャッシュ済みデータで動作可能。
