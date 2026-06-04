# Tech Stack & Commands

## Stack

- **Language:** Python >= 3.12
- **Package/Env manager:** [uv](https://docs.astral.sh/uv/) (the project is a uv-managed package; do not use bare `pip`)
- **Build backend:** hatchling (`src/` layout, package = `src/mltrading`)
- **CLI framework:** Typer (subcommand-based, entry point `mltrading = "mltrading.cli:app"`)
- **Config validation:** Pydantic v2
- **Data:** pandas >= 2.2, numpy, pyarrow (Parquet storage)
- **ML:** lightgbm, scikit-learn
- **Experiment tracking:** mlflow
- **HTTP:** requests (GMO public API client)
- **Testing:** pytest, pytest-cov

## Common commands

```bash
# Install deps (including dev tools)
uv sync --extra dev

# Run the CLI
uv run mltrading version
uv run mltrading validate-config --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading fetch-data      --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading clean-data      --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading build-features  --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading label           --config configs/experiments/btcjpy_baseline.yaml

# Full pipeline (fetch → features → train → backtest → evaluate → gate)
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml
uv run mltrading run-all --config configs/experiments/btcjpy_baseline.yaml --skip-fetch

# Tests
uv run pytest

# MLflow UI
uv run mlflow ui --backend-store-uri ./mlruns
```

## Exit codes (important for automation)

- `0` — success / gate passed
- `1` — stage error (`StageError`)
- `2` — config error (`ConfigError`)
- `3` — `run-all` completed but the pass/fail gate **failed**

Preserve these conventions when adding or changing commands.

## Configuration

- `configs/default.yaml` holds the baseline value for every parameter.
- Experiment files in `configs/experiments/*.yaml` override only the diffs; they are **deep-merged** onto the default.
- All config is validated by Pydantic before a run; unknown keys or out-of-range values stop execution with a readable error. Add new parameters to both the YAML schema and the Pydantic models in `src/mltrading/config/schema.py`.

## Conventions

- `from __future__ import annotations` at the top of modules; use modern type hints (`X | None`, `list[str]`, etc.).
- Surface failures as the project's typed errors (`ConfigError`, `StageError`, `RegistryError`) rather than bare exceptions; the CLI maps them to exit codes.
- Emit structured logs via `mltrading.core.logging.get_logger`; CLI commands print machine-readable JSON for results.
- Set/respect the `seed` config for reproducibility (`mltrading.core.seed`).
- Comments and docstrings are written in Japanese — match existing style.
