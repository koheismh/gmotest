"""evaluation（metrics / gate / report）のテスト。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mltrading.evaluation.gate import GateThresholds, evaluate_gate
from mltrading.evaluation.metrics_ml import ml_metrics
from mltrading.evaluation.metrics_trading import (
    max_drawdown,
    sharpe_ratio,
    trading_metrics,
)
from mltrading.evaluation.report import EvaluationReport


# ---------------- ML metrics ----------------

def test_ml_metrics_perfect_prediction() -> None:
    y = np.array([-1, 0, 1, 1, 0, -1])
    # CLASSES=(-1,0,1) の順で確率。正解クラスに1.0。
    proba = np.zeros((6, 3))
    for i, label in enumerate(y):
        proba[i, [-1, 0, 1].index(label)] = 1.0
    m = ml_metrics(y, proba)
    assert m["accuracy"] == pytest.approx(1.0)


def test_ml_metrics_empty() -> None:
    m = ml_metrics(np.array([]), np.zeros((0, 3)))
    assert m["accuracy"] == 0.0


# ---------------- Trading metrics ----------------

def test_max_drawdown_known() -> None:
    # 100 -> 120 -> 60 -> 90: ピーク120から60まで → DD = 0.5
    equity = pd.Series([100, 120, 60, 90])
    assert max_drawdown(equity) == pytest.approx(0.5)


def test_max_drawdown_monotonic_increase_is_zero() -> None:
    equity = pd.Series([100, 110, 120, 130])
    assert max_drawdown(equity) == pytest.approx(0.0)


def test_sharpe_positive_for_steady_growth() -> None:
    equity = pd.Series(np.linspace(100, 110, 50))
    assert sharpe_ratio(equity, bar_minutes=1) > 0


def test_trading_metrics_win_rate_and_pl_ratio() -> None:
    trades = pd.DataFrame({"pnl": [10.0, -5.0, 20.0, -5.0]})
    equity = pd.Series([100, 110, 105, 125, 120])
    m = trading_metrics(trades, equity, bar_minutes=1)
    assert m["num_trades"] == 4
    assert m["win_rate"] == pytest.approx(0.5)
    # avg_win=15, avg_loss=5 → ratio=3
    assert m["profit_loss_ratio"] == pytest.approx(3.0)
    assert m["total_pnl"] == pytest.approx(20.0)


def test_trading_metrics_no_trades() -> None:
    m = trading_metrics(pd.DataFrame({"pnl": []}), pd.Series([100, 100]), bar_minutes=1)
    assert m["num_trades"] == 0
    assert m["win_rate"] == 0.0


# ---------------- Gate ----------------

def test_gate_pass() -> None:
    metrics = {"sharpe": 1.0, "max_drawdown": 0.1, "num_trades": 50}
    result = evaluate_gate(metrics, GateThresholds(min_sharpe=0.5, max_drawdown=0.25, min_trades=30))
    assert result.passed
    assert all(c.passed for c in result.checks)


def test_gate_fail_on_drawdown() -> None:
    metrics = {"sharpe": 1.0, "max_drawdown": 0.5, "num_trades": 50}
    result = evaluate_gate(metrics, GateThresholds())
    assert not result.passed
    dd_check = next(c for c in result.checks if c.name == "max_drawdown")
    assert not dd_check.passed


def test_gate_fail_on_few_trades() -> None:
    metrics = {"sharpe": 2.0, "max_drawdown": 0.05, "num_trades": 5}
    result = evaluate_gate(metrics, GateThresholds(min_trades=30))
    assert not result.passed


def test_gate_boundary_values() -> None:
    # ちょうどしきい値 → pass（>= / <=）
    metrics = {"sharpe": 0.5, "max_drawdown": 0.25, "num_trades": 30}
    result = evaluate_gate(metrics, GateThresholds(min_sharpe=0.5, max_drawdown=0.25, min_trades=30))
    assert result.passed


# ---------------- Report ----------------

def test_report_save_and_summary(tmp_path) -> None:
    metrics = {"sharpe": 1.0, "max_drawdown": 0.1, "num_trades": 50}
    gate = evaluate_gate(metrics, GateThresholds())
    report = EvaluationReport(
        ml_metrics={"accuracy": 0.6},
        trading_metrics=metrics,
        gate=gate,
    )
    path = report.save(tmp_path / "report.json")
    assert path.exists()
    summary = report.human_summary()
    assert "PASS" in summary
    assert "accuracy" in summary
