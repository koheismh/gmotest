"""プロジェクト基盤のスモークテスト。"""

from __future__ import annotations

import importlib


def test_package_imports() -> None:
    pkg = importlib.import_module("mltrading")
    assert pkg.__version__ == "0.1.0"


def test_subpackages_import() -> None:
    for name in [
        "mltrading.config",
        "mltrading.core",
        "mltrading.data",
        "mltrading.features",
        "mltrading.features.builtin",
        "mltrading.labeling",
        "mltrading.models",
        "mltrading.models.builtin",
        "mltrading.validation",
        "mltrading.backtest",
        "mltrading.evaluation",
        "mltrading.tracking",
        "mltrading.artifacts",
        "mltrading.pipeline",
    ]:
        assert importlib.import_module(name) is not None


def test_cli_app_exists() -> None:
    from mltrading.cli import app

    assert app is not None
