# Project Structure

## Layout

```
src/mltrading/        # application package
  cli.py              # Typer entry point; maps subcommands to the orchestrator, owns exit codes
  config/             # Pydantic schema (schema.py) + loader/deep-merge (loader.py)
  core/               # cross-cutting: types, registry, logging, seed
  data/               # GMO client, fetcher, cleaner, Parquet store
  features/           # feature base + registry; builtin/ holds concrete generators
  labeling/           # triple-barrier labeling
  models/             # model adapter base + registry; builtin/ holds concrete models; preprocessing
  validation/         # walk-forward split
  backtest/           # execution, portfolio, engine
  evaluation/         # ML metrics, trading metrics, report, pass/fail gate
  tracking/           # MLflow logger
  artifacts/          # self-contained model bundle + inference I/F (Phase 2 handoff)
  pipeline/           # orchestrator that wires all stages together
configs/              # default.yaml + experiments/*.yaml (diffs)
tests/                # pytest, mirrors module names (test_<module>.py)
data/ artifacts/ mlruns/ reports/   # generated outputs (gitignored)
.kiro/specs/ml-trading-platform/    # requirements, design, tasks
```

## Architecture patterns

- **Pipeline orchestration.** `pipeline/orchestrator.py` (`Orchestrator`, `Paths`, `StageError`) wires stages in order: fetch → clean → features → label → train → backtest → evaluate → gate. The CLI is a thin layer over it. Put cross-stage logic in the orchestrator, not the CLI.
- **Plugin registry.** Features and models self-register with a decorator on a global `Registry` and are resolved by string name from config. Duplicate names raise `RegistryError`. Build instances via `build_generator(name, params)` / `build_model(name, params)`.
  - Add a feature: subclass `FeatureGenerator` in `features/builtin/`, set `name`, decorate with `@feature_registry.register("name")`, then list it under `features.generators` in config.
  - Add a model: subclass `ModelAdapter` in `models/builtin/` implementing `fit`/`predict_proba`/`save`/`load`, decorate with `@model_registry.register("name")`, then set `model.name` in config.
- **Shared types.** Common domain types live in `core/types.py`: `Timeframe`, `Side`, `Label`, `ExitReason`, `Fold`, `Trade`, `BacktestResult`, plus the OHLCV contract (`OHLCV_COLUMNS`, `OHLCV_INDEX_NAME`). Reuse these rather than redefining.

## Conventions & invariants

- **OHLCV contract:** index is `open_time`, UTC tz-aware, sorted ascending, unique; columns are `open, high, low, close, volume`.
- **Model output:** `predict_proba` returns shape `(n, 3)` with column order fixed to `CLASSES = (-1, 0, 1)`.
- **No look-ahead:** feature generators read only finalized OHLCV; walk-forward train indices are strictly earlier than test indices (`Fold`).
- **Tests** live in `tests/` named `test_<module>.py`, run with `uv run pytest`. Add or update tests alongside code changes; the project favors correctness properties / property-based testing where applicable.
- **Plugin extensibility rule:** prefer adding a new file + registry entry over modifying core code.
