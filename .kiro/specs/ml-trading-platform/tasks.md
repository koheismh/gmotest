# Implementation Plan

## Overview

本実装計画は、ML Trading Platform（Phase 1）を「データ取得 → クレンジング → 特徴量 → ラベリング → 学習/検証 → バックテスト → 評価/ゲート → 成果物バンドル → CLI → 統合」の順で、各層を独立してテスト可能な形で積み上げる。基盤（設定・レジストリ・型・ログ・シード）を最初に固め、その上に各パイプラインステージを構築し、最後にCLIで束ねてエンドツーエンドで検証する。テスト駆動を基本とし、特にバックステストの信頼性に関わる箇所（約定・MTF結合・前処理リーク・ウォークフォワード）はプロパティを満たすテストを先に用意する。

## Tasks

- [x] 1. プロジェクト基盤のセットアップ（uv + 構成 + 共通基盤）
- [x] 1.1 uvプロジェクトとディレクトリ構成の初期化
  - `uv init` 相当で pyproject.toml を作成し、Python バージョンと基本メタデータを設定する
  - `src/mltrading/` 配下のパッケージ骨格（config/core/data/features/labeling/models/validation/backtest/evaluation/tracking/artifacts/pipeline）と `__init__.py` を作成する
  - 主要依存（pandas, numpy, pyarrow, pydantic, pyyaml, mlflow, lightgbm, scikit-learn, click or typer, pytest）を `uv add` で追加しロックする
  - `.gitignore`（data/ artifacts/ mlruns/ reports/ .venv/ 等）と `.env.example`、README雛形を作成する
  - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5_

- [x] 1.2 共通型・レジストリ・ログ・シードの実装
  - `core/types.py` に Timeframe, Side, Label, Fold, Trade, BacktestResult などの共通型を定義する
  - `core/registry.py` に文字列キーのプラグインレジストリ（register デコレータ + get + 未登録時の明確なエラー）を実装する
  - `core/logging.py` に構造化ログ（JSON行: timestamp, stage, level, message, context）を実装する
  - `core/seed.py` に乱数シード一元設定（python random / numpy / 各MLライブラリ）を実装する
  - レジストリ・シード・ログのユニットテストを書く
  - _Requirements: 5.1, 10.4, 11.4_

- [x] 1.3 設定スキーマとローダの実装
  - `config/schema.py` に Pydantic モデル（data/features/labeling/split/model/backtest/gate/mlflow/seed）を定義し、`extra=forbid` と範囲・列挙の検証規則を実装する
  - `config/loader.py` に default.yaml と実験用YAMLのマージ・ロード・検証を実装する
  - `configs/default.yaml` と `configs/experiments/btcjpy_baseline.yaml` を作成する
  - 未知キー・型不正・範囲外で分かりやすく失敗することのユニットテストを書く
  - _Requirements: 10.2, 10.3_

- [x] 2. データ取得層（GMO公開API）
- [x] 2.1 [要調査] GMO公開APIのKLine仕様調査と所見の記録
  - KLineエンドポイントの取得粒度・チャンク単位（日次/月次）・最古取得可能期間・各時間足の提供有無・レート制限を実APIで確認する
  - 調査結果を README または design の該当箇所に追記し、default.yaml の手数料/制限の初期値を更新する
  - _Requirements: 1.1, 1.3, 1.4_

- [x] 2.2 GMO APIクライアントの実装
  - `data/gmo_client.py` に公開KLine取得（APIキー不要）、トークンバケットによるレート制限、429/5xxの指数バックオフ再試行を実装する
  - 戻り値を UTC tz-aware の OHLCV DataFrame（open_time, open, high, low, close, volume）に正規化する
  - 録画/モックレスポンスを用いたユニットテスト（実API非依存）を書く
  - _Requirements: 1.1, 1.2, 1.3_

- [x] 2.3 Parquetストアと増分フェッチャの実装
  - `data/store.py` に `data/raw/{exchange}/{symbol}/{timeframe}/year=YYYY/month=MM.parquet` の読み書き規約を実装する
  - `data/fetcher.py` に期間チャンク分割・既存データとの差分検出による増分更新・取得範囲超過時の警告と丸めを実装する
  - 1分足/15分足、複数通貨ペア指定、lookback_days と明示期間の両対応をサポートする
  - 増分更新と範囲丸めのユニットテストを書く
  - _Requirements: 1.4, 1.5, 1.6, 1.7, 1.8, 1.9_

- [x] 2.4 データクレンジングの実装
  - `data/cleaner.py` に欠損足検出（timeframe由来の期待間隔）、drop/fill 方針、異常値検出（負値, high<low, OHLC整合, 連続出来高ゼロ）を実装する
  - curated Parquet 出力と品質サマリ（JSON: 欠損数/異常数/方針）出力を実装する
  - 合成データで欠損・異常の検出と処理方針のユニットテストを書く
  - _Requirements: 2.1, 2.2, 2.3, 2.4_

- [x] 3. 特徴量生成（マルチタイムフレーム + プラグイン）
- [x] 3.1 特徴量基底とレジストリ登録機構
  - `features/base.py` に FeatureGenerator 抽象基底（name, generate(df, params) -> 新規列）を定義する
  - 特徴量レジストリへの登録機構（デコレータ）と、設定の generators 名→クラス解決を実装する
  - _Requirements: 3.1, 3.3, 3.5_

- [x] 3.2 組込みテクニカル特徴量の実装
  - `features/builtin/trend.py`（SMA/EMA/MACD）, `momentum.py`（RSI/Stoch）, `volatility.py`（ATR/Bollinger）を実装し、各々をレジストリに登録する
  - 確定済みOHLCVのみ参照すること（先読みしない）を保証する
  - 既知系列に対する指標値のユニットテストを書く
  - _Requirements: 3.1, 3.5_

- [x] 3.3 マルチタイムフレーム結合パイプライン
  - `features/pipeline.py` に base足（1min）へ context足（15min）特徴量を as-of backward join で結合する処理を実装する
  - 上位足は確定時刻（バー終端）以降のみ参照可能とし、先読みバイアスが発生しないことを保証する
  - feature dataset の Parquet 出力を実装する
  - 境界時刻で15分足の値が確定前に1分足へ漏れないことのユニットテストを書く
  - _Requirements: 3.1, 3.2, 3.4_

- [x] 4. トリプルバリア・ラベリング
  - `labeling/triple_barrier.py` に ボラティリティ（ATR等）連動の上下バリア算出、時間バリア、+1/-1/0 判定、決済価格・holding_bars・ret_at_exit 出力を実装する
  - tp_mult/sl_mult/time_barrier_bars/barrier_timeframe/ボラ指標を設定から受け取れるようにする
  - 特徴量（過去のみ）とラベル（未来評価）の時刻index結合と分離を実装する
  - 合成価格で +1/-1/0 と決済価格・到達理由が期待通りになるユニットテストを書く
  - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6_

- [x] 5. モデル層（プラグイン）と前処理
- [x] 5.1 モデルアダプタ基底と前処理
  - `models/base.py` に ModelAdapter 抽象基底（fit/predict_proba/save/load）と3クラス{-1,0,1}対応を定義する
  - `models/preprocessing.py` に スケーラ（standard等）を実装し、fitは学習窓のみ・transformで適用（データリーク防止）を保証する
  - 前処理のfit/transform分離のユニットテストを書く
  - _Requirements: 5.1, 5.4_

- [x] 5.2 組込みモデル（勾配ブースティング + ニューラルネット）
  - `models/builtin/lightgbm_model.py` と `models/builtin/mlp_model.py` を実装し、共通インターフェースでレジストリ登録する
  - ハイパーパラメータとシードを設定から受け取り、再現可能にする
  - save/load の往復で予測が一致することのユニットテストを書く
  - _Requirements: 5.1, 5.2, 5.3, 5.6_

- [x] 6. ウォークフォワード検証
  - `validation/walk_forward.py` に train_period/test_period/step による時系列分割（trainは常にtestより過去）を実装する
  - ランダム分割は提供しないこと、各フォールドで前処理を再fitする呼び出し規約を実装する
  - 全フォールドで時間順序が保たれ重複・リークがないことのユニットテストを書く
  - _Requirements: 6.1, 6.2, 6.3, 6.4_

- [x] 7. バックテストエンジン（自作）
- [x] 7.1 約定モデルとコスト
  - `backtest/execution.py` に「シグナル足の次足始値で約定」、Taker手数料 + スリッページ + レバレッジ建玉手数料（保有換算）の差引を実装する
  - 約定が先読みしていないこと・コストが正しく差し引かれることのユニットテストを書く
  - _Requirements: 7.1, 7.2, 7.8_

- [x] 7.2 ポジション/建玉管理
  - `backtest/portfolio.py` に long/short 両建て、max_concurrent_positions の尊重、空き枠なし時の見送り、同方向シグナルのピラミッディング禁止（無視）を実装する
  - 建玉数制御とピラミッディング禁止のユニットテストを書く
  - _Requirements: 7.3, 7.4, 7.6_

- [x] 7.3 イベント駆動バックテストループ
  - `backtest/engine.py` に バーごとのシグナル取得（確定情報のみ）、エントリー（7.1経由）、保有ポジションのトリプルバリア決済判定、エクイティ更新を実装する
  - trades（時刻/方向/価格/数量/コスト/損益/決済理由）と equity curve の Parquet 出力を実装する
  - 合成データでバリア決済・建玉制御・エクイティ計算が整合することのユニットテストを書く
  - _Requirements: 7.3, 7.5, 7.7_

- [x] 8. 評価とゲート
- [x] 8.1 ML指標と取引指標
  - `evaluation/metrics_ml.py`（accuracy, AUC(OvR), precision/recall）を実装する
  - `evaluation/metrics_trading.py`（シャープ, 最大DD, 勝率, 損益比, 累積リターン, 取引回数）を実装する
  - 既知のtrades/equityに対し手計算と一致することのユニットテストを書く
  - _Requirements: 8.1, 8.2_

- [x] 8.2 統合レポートと合否ゲート
  - `evaluation/report.py` に ML+取引指標を統合した JSON + 人間可読サマリ（reports/<run>/）出力を実装する
  - `evaluation/gate.py` に しきい値（min_sharpe, max_drawdown, min_trades 等）判定、判定根拠出力、fail時の非ゼロ終了コード/構造化結果を実装する
  - しきい値境界での pass/fail と終了コードのユニットテストを書く
  - _Requirements: 8.3, 9.1, 9.2, 9.3, 9.4_

- [x] 9. MLflowトラッキング
  - `tracking/mlflow_logger.py` に params（設定展開値, 特徴量リスト, モデル名, データ期間, seed）・metrics（ML/取引指標, ゲート結果）・artifacts（レポート, バンドル参照）の記録を実装する
  - tracking_uri をローカル ./mlruns とし、run_id をモデルバンドルへ記録して相互追跡可能にする
  - 同一設定・同一データでの再実行が同一結果を再現すること（seed/データ固定）を確認するテストを書く
  - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_

- [x] 10. Phase 2向け成果物バンドルと推論インターフェース
- [x] 10.1 成果物バンドルの保存とメタデータ
  - `artifacts/bundle.py` に model/scaler/feature_config/labeling_config/metadata.json を含むバンドル保存を実装する
  - metadata.json スキーマ（symbol, timeframes, features, model, train_period, created_at, mlflow_run_id, classes, schema_version）を実装する
  - バンドル保存・読込のユニットテストを書く
  - _Requirements: 12.1, 12.2_

- [x] 10.2 推論インターフェース（前処理内包）
  - `artifacts/inference.py` に バンドルを読み込み、学習時と同一の特徴量生成・前処理を内包して predict(ohlcv_window) -> {side, proba} を返す推論I/Fを実装する
  - 特徴量生成・前処理モジュールがPhase 2でも import 可能な独立構成であることを保証する
  - 学習時と推論時で前処理結果が一致することのユニットテストを書く
  - _Requirements: 12.3, 12.4_

- [x] 11. CLIとパイプラインオーケストレーション
- [x] 11.1 パイプラインオーケストレータ
  - `pipeline/orchestrator.py` に ステージ実行・依存解決・中間成果物キャッシュ・未実行依存検出時の明確な停止を実装する
  - _Requirements: 10.5_

- [x] 11.2 サブコマンド型CLI
  - `cli.py` に fetch-data/clean-data/build-features/label/train/backtest/evaluate/run-all を実装し、`pyproject.toml` の `[project.scripts]` に `mltrading` を登録する
  - 全コマンド共通で `--config` 必須・実行前Pydantic検証・構造化ログ・seed適用を実装する
  - `run-all` が設定1つでパイプライン全体を通し実行することを実装する
  - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

- [x] 12. エンドツーエンド統合テストとドキュメント
  - 小さな合成OHLCV（数日分, seed固定, 実API非依存）で `run-all` がエラーなく完走し、レポート/バンドル/MLflow記録が生成されることの統合テストを書く
  - バンドルを読み込み推論I/Fが学習時と同一前処理で予測を返すことの統合テストを書く
  - README に各CLIコマンドのサンプル実行手順、設定ファイルの書き方、プラグイン追加方法（特徴量/モデル）、MLflow UIの起動方法を記載する
  - _Requirements: 10.5, 11.3, 12.3, 13.5_

## Task Dependency Graph

```mermaid
graph TD
    T1_1[1.1 uvセットアップ/構成] --> T1_2[1.2 型/レジストリ/ログ/シード]
    T1_1 --> T1_3[1.3 設定スキーマ/ローダ]

    T1_2 --> T2_2[2.2 GMO APIクライアント]
    T2_1[2.1 GMO API仕様調査] --> T2_2
    T1_3 --> T2_2
    T2_2 --> T2_3[2.3 Parquetストア/増分フェッチャ]
    T2_3 --> T2_4[2.4 データクレンジング]

    T1_2 --> T3_1[3.1 特徴量基底/レジストリ]
    T1_3 --> T3_1
    T3_1 --> T3_2[3.2 組込みテクニカル特徴量]
    T2_4 --> T3_3[3.3 MTF結合パイプライン]
    T3_2 --> T3_3

    T2_4 --> T4[4. トリプルバリア・ラベリング]
    T3_3 --> T4
    T1_3 --> T4

    T1_2 --> T5_1[5.1 モデル基底/前処理]
    T5_1 --> T5_2[5.2 組込みモデル LGBM/MLP]
    T1_3 --> T5_2

    T4 --> T6[6. ウォークフォワード検証]
    T1_3 --> T6

    T1_3 --> T7_1[7.1 約定モデル/コスト]
    T7_1 --> T7_2[7.2 ポジション/建玉管理]
    T7_2 --> T7_3[7.3 イベント駆動BTループ]
    T4 --> T7_3
    T5_2 --> T7_3
    T6 --> T7_3

    T7_3 --> T8_1[8.1 ML/取引指標]
    T8_1 --> T8_2[8.2 統合レポート/ゲート]

    T5_2 --> T9[9. MLflowトラッキング]
    T8_2 --> T9

    T5_2 --> T10_1[10.1 成果物バンドル/メタデータ]
    T3_3 --> T10_1
    T4 --> T10_1
    T10_1 --> T10_2[10.2 推論I/F]

    T2_4 --> T11_1[11.1 オーケストレータ]
    T3_3 --> T11_1
    T4 --> T11_1
    T6 --> T11_1
    T7_3 --> T11_1
    T8_2 --> T11_1
    T9 --> T11_1
    T10_2 --> T11_1
    T11_1 --> T11_2[11.2 サブコマンドCLI]

    T11_2 --> T12[12. E2E統合テスト/ドキュメント]
    T10_2 --> T12
```

実行順序の要点:
- まず 1.1 → 1.2 / 1.3（基盤）を完成させる。以降の全タスクが依存する。
- データ系（2.x）と特徴量/ラベリング（3.x, 4）は順に積み上げる。2.1の[要調査]はクライアント実装（2.2）の前提。
- モデル（5.x）と検証（6）はデータ系と並行で着手可能。
- バックテスト（7.x）は約定→建玉→ループの順で内部依存。ループ（7.3）はラベリング・モデル・検証の成果を必要とする。
- 評価/ゲート（8.x）→ MLflow（9）→ バンドル/推論（10.x）と進み、CLI（11.x）で全ステージを統合、最後に E2E（12）で完了定義を検証する。

並列実行可能なタスクは「ウェーブ（wave）」単位でまとめている。同一ウェーブ内のタスクは互いに依存せず並行して進められる。

```json
{
  "waves": [
    {
      "wave": 1,
      "tasks": ["1.1"],
      "description": "uvプロジェクトと構成の初期化。全タスクの前提。"
    },
    {
      "wave": 2,
      "tasks": ["1.2", "1.3", "2.1"],
      "description": "共通基盤（型/レジストリ/ログ/シード、設定スキーマ）とGMO API仕様調査。"
    },
    {
      "wave": 3,
      "tasks": ["2.2", "3.1", "5.1"],
      "description": "APIクライアント、特徴量基底/レジストリ、モデル基底/前処理。"
    },
    {
      "wave": 4,
      "tasks": ["2.3", "3.2", "5.2", "7.1"],
      "description": "Parquetストア/フェッチャ、組込み特徴量、組込みモデル、約定モデル/コスト。"
    },
    {
      "wave": 5,
      "tasks": ["2.4", "7.2"],
      "description": "データクレンジング、ポジション/建玉管理。"
    },
    {
      "wave": 6,
      "tasks": ["3.3"],
      "description": "MTF結合パイプライン（クレンジング済みデータと組込み特徴量に依存）。"
    },
    {
      "wave": 7,
      "tasks": ["4"],
      "description": "トリプルバリア・ラベリング（MTF特徴量とクレンジング済みデータに依存）。"
    },
    {
      "wave": 8,
      "tasks": ["6", "10.1"],
      "description": "ウォークフォワード検証、成果物バンドル/メタデータ。"
    },
    {
      "wave": 9,
      "tasks": ["7.3", "10.2"],
      "description": "イベント駆動バックテストループ、推論I/F。"
    },
    {
      "wave": 10,
      "tasks": ["8.1"],
      "description": "ML/取引指標。"
    },
    {
      "wave": 11,
      "tasks": ["8.2"],
      "description": "統合レポート/合否ゲート。"
    },
    {
      "wave": 12,
      "tasks": ["9"],
      "description": "MLflowトラッキング。"
    },
    {
      "wave": 13,
      "tasks": ["11.1"],
      "description": "パイプラインオーケストレータ（全ステージに依存）。"
    },
    {
      "wave": 14,
      "tasks": ["11.2"],
      "description": "サブコマンド型CLI。"
    },
    {
      "wave": 15,
      "tasks": ["12"],
      "description": "E2E統合テストとドキュメント（Phase 1完了定義の検証）。"
    }
  ]
}
```

## Notes

- 各タスクは原則「実装 + ユニットテスト」をセットで完了とする（テストはタスク記述に内包）。
- 2.1 はGMO公開APIの実仕様（取得粒度・最古期間・レート制限）に依存する[要調査]タスク。結果を default.yaml の初期値（手数料率・制限）とドキュメントに反映する。
- 取引コスト（taker_fee_rate / slippage_rate / leverage_fee_daily）の初期値は保守的な仮値であり、2.1の調査と実取引仕様確認後に確定する。
- すべてのタスクは設計の Correctness Properties（P1〜P10）を侵さないことを前提とする。特に 3.3（P2）, 5.1/6（P3,P4）, 7.x（P1,P5,P6,P7）は対応プロパティのテストを必ず含める。
- Phase 2 への移行可否は、タスク12のE2E統合テストが安定して完走すること（要件のPhase 1完了定義）をもって判断する。
- 実発注・実運用レイテンシの検証は Phase 1 のスコープ外。
