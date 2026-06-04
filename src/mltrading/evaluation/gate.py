"""自動合否ゲート（最低品質判定）。

設定のしきい値（min_sharpe, max_drawdown, min_trades）で pass/fail を判定し、
判定根拠を含む結果を返す（要件9）。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GateThresholds:
    min_sharpe: float = 0.5
    max_drawdown: float = 0.25
    min_trades: int = 30


@dataclass
class GateCheck:
    """個別チェックの結果。"""

    name: str
    passed: bool
    actual: float
    threshold: float
    comparison: str  # ">=", "<=" など


@dataclass
class GateResult:
    passed: bool
    checks: list[GateCheck] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "actual": c.actual,
                    "threshold": c.threshold,
                    "comparison": c.comparison,
                }
                for c in self.checks
            ],
        }


def evaluate_gate(metrics: dict[str, float], thresholds: GateThresholds) -> GateResult:
    """取引指標がしきい値を満たすか判定する。"""
    checks: list[GateCheck] = []

    sharpe = float(metrics.get("sharpe", 0.0))
    checks.append(
        GateCheck("sharpe", sharpe >= thresholds.min_sharpe, sharpe, thresholds.min_sharpe, ">=")
    )

    dd = float(metrics.get("max_drawdown", 1.0))
    checks.append(
        GateCheck("max_drawdown", dd <= thresholds.max_drawdown, dd, thresholds.max_drawdown, "<=")
    )

    n = float(metrics.get("num_trades", 0))
    checks.append(
        GateCheck("num_trades", n >= thresholds.min_trades, n, float(thresholds.min_trades), ">=")
    )

    passed = all(c.passed for c in checks)
    return GateResult(passed=passed, checks=checks)
