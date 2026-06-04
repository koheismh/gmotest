"""config.schema / config.loader のテスト。"""

from __future__ import annotations

from pathlib import Path

import pytest

from mltrading.config.loader import ConfigError, deep_merge, load_config
from mltrading.config.schema import Config
from mltrading.core.types import Timeframe


def test_default_config_loads() -> None:
    """同梱の default.yaml が検証を通ること。"""
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.data.symbol == "BTC_JPY"
    assert Timeframe("1min") in cfg.data.timeframes
    assert cfg.labeling.take_profit_mult == 2.0


def test_experiment_overrides_default() -> None:
    exp = Path("configs/experiments/btcjpy_baseline.yaml")
    cfg = load_config(exp)
    assert cfg.mlflow.experiment_name == "btcjpy_baseline"
    # 上書きしていない値は default のまま
    assert cfg.backtest.max_concurrent_positions == 1


def test_deep_merge() -> None:
    base = {"a": 1, "b": {"x": 1, "y": 2}}
    override = {"b": {"y": 20, "z": 30}, "c": 3}
    merged = deep_merge(base, override)
    assert merged == {"a": 1, "b": {"x": 1, "y": 20, "z": 30}, "c": 3}
    # 元の辞書は変更されない
    assert base == {"a": 1, "b": {"x": 1, "y": 2}}


def test_unknown_key_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("unknown_top_key: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(bad)
    assert "unknown_top_key" in str(exc.value)


def test_out_of_range_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("gate:\n  max_drawdown: 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(bad)
    assert "max_drawdown" in str(exc.value)


def test_invalid_type_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: not_an_int\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_barrier_timeframe_must_be_fetched(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "data:\n  timeframes: [1min]\nlabeling:\n  barrier_timeframe: 15min\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc:
        load_config(bad)
    assert "barrier_timeframe" in str(exc.value)


def test_both_directions_disabled_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "backtest:\n  allow_long: false\n  allow_short: false\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_config(bad)


def test_period_partial_dates_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("data:\n  period:\n    start: 2022-01-01\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)


def test_missing_file_raises() -> None:
    with pytest.raises(ConfigError):
        load_config("does/not/exist.yaml")
