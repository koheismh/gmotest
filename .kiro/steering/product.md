# Product

ML Trading Platform (Phase 1) — a platform for **developing, experimenting with, and validating** machine-learning-based automated trading logic for GMO Coin cryptocurrency (initially BTC/JPY).

## Scope

Phase 1 covers the full offline pipeline only:

```
data fetch → cleaning → feature generation → labeling → training → backtest → evaluation → pass/fail gate
```

Live trading (order execution, monitoring dashboards) is explicitly **out of scope** and deferred to Phase 2 as a separate project. The goal of this phase is a pipeline that runs reproducibly, correctly, and stably end-to-end.

## Core principles

- **Reproducibility first.** Backtests always reflect trading costs and slippage. Fills happen at the next bar's open. Look-ahead bias and data leakage are actively prevented (features read only finalized OHLCV; walk-forward train sets are strictly earlier than test sets).
- **Plugin extensibility.** New features and ML algorithms are added by dropping in a file and referencing it by name in config — no changes to core code.
- **Config-driven + CLI.** Experiments are controlled by a single YAML plus subcommands, making the platform well-suited to autonomous experiment iteration by AI agents.
- **Machine-checkable outcomes.** `run-all` returns exit code 0 when the pass/fail gate passes and 3 when it fails, so CI and agent loops can decide mechanically.
- **Experiment tracking.** ML metrics, trading metrics, and gate decisions are logged to MLflow.

## Phase 2 handoff

After training, a self-contained artifact bundle is written to `artifacts/<bundle_id>/` (model + preprocessing + feature config + labeling config + metadata). Phase 2 loads it via `mltrading.artifacts.inference.InferenceEngine` to reproduce predictions with identical feature generation and preprocessing.

## Language note

User-facing text, code comments, and docstrings are written in **Japanese**. Match this convention when editing existing modules.
