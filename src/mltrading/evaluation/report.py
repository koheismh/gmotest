"""評価レポートの生成（ML指標 + 取引指標 + 合否ゲートを統合）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from mltrading.evaluation.gate import GateResult


@dataclass
class EvaluationReport:
    """評価結果の統合レポート。"""

    ml_metrics: dict[str, float] = field(default_factory=dict)
    trading_metrics: dict[str, float] = field(default_factory=dict)
    gate: GateResult | None = None
    config_snapshot: dict = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(tz=timezone.utc).isoformat()
    )

    def to_dict(self) -> dict:
        return {
            "created_at": self.created_at,
            "ml_metrics": self.ml_metrics,
            "trading_metrics": self.trading_metrics,
            "gate": self.gate.to_dict() if self.gate else None,
            "config_snapshot": self.config_snapshot,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    def human_summary(self) -> str:
        """人間可読のサマリ文字列。"""
        lines = ["=== Evaluation Report ==="]
        lines.append("[ML]")
        for k, v in self.ml_metrics.items():
            lines.append(f"  {k}: {v:.4f}")
        lines.append("[Trading]")
        for k, v in self.trading_metrics.items():
            lines.append(f"  {k}: {v:.4f}")
        if self.gate:
            verdict = "PASS" if self.gate.passed else "FAIL"
            lines.append(f"[Gate] {verdict}")
            for c in self.gate.checks:
                mark = "ok" if c.passed else "NG"
                lines.append(
                    f"  [{mark}] {c.name}: {c.actual:.4f} {c.comparison} {c.threshold:.4f}"
                )
        return "\n".join(lines)
