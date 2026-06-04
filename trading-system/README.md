# Phase 2: BTC/JPY 自動売買システム + 監視ダッシュボード

Phase 1（ML実験プラットフォーム）で学習したモデルバンドルを使い、
GMOコイン BTC/JPY のリアルタイム自動売買を行うシステム。

## アーキテクチャ

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  GMO API     │────▶│  DataFeed    │────▶│ SignalEngine  │
│  (Public)    │     │  (ポーリング) │     │ (推論)        │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │ シグナル
                                                  ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Dashboard   │◀────│    State     │◀────│   Trader     │
│  (Streamlit) │     │  (JSON共有)  │     │ (メインループ) │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                                                  ▼
                                          ┌──────────────┐
                                          │ OrderManager │
                                          │ (モック/Live) │
                                          └──────────────┘
```

## セットアップ

```bash
cd trading-system
uv sync
```

## 使い方

### 1. トレーダー起動（モックモード）

```bash
uv run trader --config config.yaml
```

- 15分足確定ごとにシグナルを生成
- モックモードではログに約定情報を出力
- `Ctrl+C` でグレースフルシャットダウン

### 2. ダッシュボード起動

```bash
uv run streamlit run trading_system/dashboard.py -- --state ./state/trader_state.json
```

ブラウザで http://localhost:8501 にアクセス。

### 3. Live モードに切り替える（将来）

1. `.env` に GMO API キーを設定:
   ```
   GMO_API_KEY=your_key
   GMO_API_SECRET=your_secret
   ```
2. `config.yaml` の `order.mode` を `live` に変更
3. トレーダーを再起動

## 設定ファイル

`config.yaml` で以下を制御:

| セクション | 説明 |
|-----------|------|
| `bundle` | 使用する学習済みモデルバンドルのパスと閾値 |
| `feed` | ポーリング間隔、ウォームアップ本数、時間足 |
| `order` | モード(mock/live)、ポジションサイズ、手数料率 |
| `gmo` | GMO Private API 認証情報（環境変数から取得） |
| `dashboard` | 状態ファイルパス、ポート番号 |

## コンポーネント

| モジュール | 責務 |
|-----------|------|
| `config.py` | Pydantic設定スキーマ + YAMLローダー |
| `data_feed.py` | GMO公開APIポーリング、OHLCVバッファ管理 |
| `signal_engine.py` | InferenceEngine ラッパー、シグナル生成 |
| `order_manager.py` | 発注インターフェース（Mock / Live） |
| `position.py` | ポジション管理、PnL計算 |
| `state.py` | トレーダー状態のJSON永続化 |
| `trader.py` | メインループ（データ取得→推論→発注→状態保存） |
| `dashboard.py` | Streamlit リアルタイム監視UI |
